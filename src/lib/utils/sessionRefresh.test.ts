import { describe, expect, it, vi } from 'vitest';
import {
	decodeJwtClaims,
	createSessionRecovery,
	interceptSession401,
	REFRESH_HALT_KEY,
	expiryBuffer,
	isTransientRefreshFailure,
	networkRetryDelay,
	parseRefreshAttempt,
	sameLogin,
	shouldRefresh
} from './sessionRefresh';

const encode = (value: unknown) =>
	Buffer.from(JSON.stringify(value)).toString('base64').replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const jwt = (payload: Record<string, unknown>) => `${encode({ alg: 'HS256' })}.${encode(payload)}.sig`;

describe('session refresh claims', () => {
	it('reads first-generation and renewed tokens', () => {
		const first = decodeJwtClaims(jwt({ id: 'u1', jti: 'a', iat: 100, exp: 200 }));
		expect(first).toEqual({ id: 'u1', jti: 'a', chain: 'a', iat: 100, exp: 200 });
		const renewed = decodeJwtClaims(jwt({ id: 'u1', jti: 'b', sid: 'a', iat: 150, exp: 300 }));
		expect(renewed?.chain).toBe('a');
		expect(sameLogin(first, renewed)).toBe(true);
	});

	it('handles base64url payloads with non-ASCII text', () => {
		const claims = decodeJwtClaims(jwt({ id: '用户~?>', jti: 'j', iat: 1, exp: 2 }));
		expect(claims?.id).toBe('用户~?>');
	});

	it('rejects malformed tokens and mismatched logins', () => {
		for (const token of [null, '', 'a.b', 'a.@@@.c', `${encode({})}.${encode([1])}.x`, 'sk-abc']) {
			expect(decodeJwtClaims(token as string)).toBeNull();
		}
		const a = decodeJwtClaims(jwt({ id: 'u1', jti: 'a', iat: 1, exp: 2 }));
		expect(sameLogin(a, decodeJwtClaims(jwt({ id: 'u2', jti: 'x', sid: 'a', iat: 1, exp: 2 })))).toBe(false);
		expect(sameLogin(a, decodeJwtClaims(jwt({ id: 'u1', jti: 'c', iat: 1, exp: 2 })))).toBe(false);
		expect(sameLogin(a, null)).toBe(false);
		expect(sameLogin(decodeJwtClaims(jwt({ jti: 'a' })), decodeJwtClaims(jwt({ jti: 'a' })))).toBe(false);
	});
});

describe('session refresh timing', () => {
	const day = decodeJwtClaims(jwt({ id: 'u', jti: 'j', iat: 0, exp: 86400 }));

	it('waits for half the lifetime and recent activity', () => {
		expect(shouldRefresh({ claims: day, now: 43199, idleSeconds: 0 })).toBe(false);
		expect(shouldRefresh({ claims: day, now: 43200, idleSeconds: 0 })).toBe(true);
		expect(shouldRefresh({ claims: day, now: 43200, idleSeconds: 300 })).toBe(true);
		expect(shouldRefresh({ claims: day, now: 43200, idleSeconds: 301 })).toBe(false);
		expect(shouldRefresh({ claims: day, now: 43200, idleSeconds: -5 })).toBe(false);
	});

	it('also recovers inside the buffer and after expiry', () => {
		expect(expiryBuffer(day)).toBe(60);
		expect(shouldRefresh({ claims: day, now: 86339, idleSeconds: 0 })).toBe(true);
		expect(shouldRefresh({ claims: day, now: 86340, idleSeconds: 0 })).toBe(true);
		expect(shouldRefresh({ claims: day, now: 259200, idleSeconds: Infinity, visit: true })).toBe(true);
	});

	it('scales the buffer so short lifetimes still have a renewal window', () => {
		const short = decodeJwtClaims(jwt({ id: 'u', jti: 'j', iat: 0, exp: 300 }));
		expect(expiryBuffer(short)).toBe(30);
		expect(shouldRefresh({ claims: short, now: 150, idleSeconds: 0 })).toBe(true);
		expect(shouldRefresh({ claims: short, now: 270, idleSeconds: 0 })).toBe(true);
		expect(expiryBuffer(decodeJwtClaims(jwt({ iat: 0, exp: 20 })))).toBe(5);
		expect(expiryBuffer(null)).toBe(60);
	});

	it('never renews incomplete tokens', () => {
		expect(shouldRefresh({ claims: decodeJwtClaims(jwt({ id: 'u', iat: 0, exp: 10 })), now: 6, idleSeconds: 0 })).toBe(false);
		expect(shouldRefresh({ claims: decodeJwtClaims(jwt({ id: 'u', jti: 'j', exp: 10 })), now: 6, idleSeconds: 0 })).toBe(false);
		expect(shouldRefresh({ claims: decodeJwtClaims(jwt({ id: 'u', jti: 'j', iat: 10, exp: 10 })), now: 10, idleSeconds: 0 })).toBe(false);
	});

	it('bounds network retries', () => {
		expect([0, 1, 2, 3, 4].map(networkRetryDelay)).toEqual([null, 5, 15, 30, null]);
	});
});

describe('session refresh attempts', () => {
	it('parses only well-formed attempt records', () => {
		expect(parseRefreshAttempt(JSON.stringify({ jti: 'j', deadline: 10 }))).toEqual({ jti: 'j', deadline: 10 });
		for (const raw of [null, '', '{', '[]', '{"jti":1,"deadline":2}', '{"jti":"j"}']) {
			expect(parseRefreshAttempt(raw)).toBeNull();
		}
	});

	it('treats only network errors and 5xx as possibly committed', () => {
		expect([null, 500, 502, 503].map(isTransientRefreshFailure)).toEqual([true, true, true, true]);
		expect([200, 401, 403, 409, 429].map(isTransientRefreshFailure)).toEqual([false, false, false, false, false]);
	});
});

describe('browser recovery coordination', () => {
	const first = jwt({ id: 'user', jti: 'one', iat: 0, exp: 86400 });
	const next = jwt({ id: 'user', jti: 'two', sid: 'one', iat: 259200, exp: 345600 });
	function browser() {
		const state = { now: 259200, online: true, allowed: true };
		const entries = new Map([['token', first]]);
		const io = {
			storage: () => ({ getItem: (key: string) => entries.get(key) ?? null,
				setItem: (key: string, value: string) => { entries.set(key, value); }, removeItem: (key: string) => { entries.delete(key); } }),
			now: () => state.now, serverNow: () => state.now, canRecover: () => state.allowed, online: () => state.online,
			lock: (action: () => Promise<void>) => action(),
			refresh: vi.fn(async (_token: string) => ({ status: 200, data: { refreshed: true, token: next }, retryAfter: null })),
			unauthorized: vi.fn(async (_token: string) => true),
			adopt: vi.fn((value: string) => { entries.set('token', value); }),
			clear: vi.fn(() => { entries.delete('token'); })
		};
		return { io, entries, state, recovery: createSessionRecovery(io) };
	}
	it.each([46800, 259200])('visits recover at %i without a user store or input; fresh startup is synchronous', async (now) => {
		const { recovery, entries, state, io } = browser();
		state.now = 100;
		expect(recovery.check(true)).toBeNull();
		state.now = now;
		expect(recovery.check(false)).toBeNull();
		await recovery.check(true);
		expect(entries.get('token')).toBe(next);
		state.now = 400000;
		expect(recovery.check(false)).toBeNull();
		await recovery.recheck(next);
		expect(io.refresh).toHaveBeenCalledTimes(1);
	});
	it('coalesces 19 protected POST 401s, returning each original response without replay', async () => {
		const { recovery, io } = browser();
		recovery.activity();
		const send = vi.fn(async () => new Response(null, { status: 401 }));
		const fetch = interceptSession401(send, new URL('https://test.invalid/'), recovery.recheck);
		const results = await Promise.all(Array.from({ length: 19 }, () => fetch('/write', { method: 'POST', headers: { Authorization: `Bearer ${first}` } })));
		expect(results.every((response) => response.status === 401)).toBe(true);
		expect(send).toHaveBeenCalledTimes(19);
		expect(io.unauthorized).toHaveBeenCalledTimes(1);
		expect(io.refresh).toHaveBeenCalledTimes(1);
		expect(io.clear).not.toHaveBeenCalled();
	});
	it('rechecks shared storage under a queued cross-tab lock', async () => {
		const { io } = browser();
		let queue = Promise.resolve();
		io.lock = (action) => (queue = queue.then(action));
		await Promise.all([createSessionRecovery(io).check(true), createSessionRecovery(io).check(true)]);
		expect(io.refresh).toHaveBeenCalledTimes(1);
	});
	it('only gates cold prefetch for a due token, then reads the final identity on becoming visible', async () => {
		const { state, io, entries, recovery } = browser();
		let visible!: () => void;
		const wait = vi.fn(() => new Promise<void>((resolve) => { visible = resolve; }));
		state.now = 10;
		expect(recovery.startup(wait)).toBeNull();
		expect(wait).not.toHaveBeenCalled();
		state.now = 259200;
		const beforeIdentity = recovery.startup(wait)!.then(() => entries.get('token'));
		expect(io.refresh).not.toHaveBeenCalled();
		visible();
		expect(await beforeIdentity).toBe(next);
	});
	it('without locks, a conflict waits for the shared token, not a sign-out or a resend', async () => {
		const { io, recovery, entries } = browser();
		io.refresh.mockResolvedValueOnce({ status: 409, data: { refreshed: false, token: '' }, retryAfter: null });
		await recovery.check(true);
		await recovery.recheck(first);
		entries.set('token', next);
		await recovery.recheck(first);
		expect(io.refresh).toHaveBeenCalledTimes(1);
		expect(io.clear).not.toHaveBeenCalled();
	});
	it('offline before sending preserves the session; an online visit recovers', async () => {
		const { io, recovery, state } = browser();
		state.online = false;
		await recovery.check(true);
		expect(io.refresh).not.toHaveBeenCalled();
		state.online = true;
		await recovery.check(true);
		expect(io.adopt).toHaveBeenCalledOnce();
	});
	it('a reload after an unanswered rotation never sends past the shared deadline', async () => {
		const { io, recovery, state } = browser();
		io.refresh.mockRejectedValueOnce(new Error('response lost'));
		await recovery.check(true);
		state.now += 121;
		await createSessionRecovery(io).check(true);
		expect(io.refresh).toHaveBeenCalledTimes(1);
		expect(io.clear).toHaveBeenCalledOnce();
	});
	it.each(['handoff', 'signout', 'new-login'])('discards an in-flight response overtaken by %s', async (change) => {
		const { io, recovery, state, entries } = browser();
		io.refresh.mockImplementationOnce(async () => {
			if (change === 'handoff') state.allowed = false;
			else if (change === 'signout') entries.set(REFRESH_HALT_KEY, 'one');
			else entries.set('token', 'a-different-login');
			return { status: 200, data: { refreshed: true, token: next }, retryAfter: null };
		});
		io.unauthorized.mockResolvedValue(false);
		await recovery.check(true);
		expect(io.adopt).not.toHaveBeenCalled();
		expect(io.clear).not.toHaveBeenCalled();
	});
});

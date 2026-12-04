// Client-side timing helpers for sliding sessions. Claims read here are never trusted for
// authorization; they only decide *when* to ask the server and whether two tokens are the same login.

export type TokenClaims = {
	id: string | null;
	jti: string | null;
	chain: string | null; // lineage id: `sid` on renewed tokens, the first token's `jti` otherwise
	iat: number | null;
	exp: number | null;
};

export const ACTIVITY_WINDOW_SECONDS = 5 * 60;
// Retries after a network error stay well inside the server's 120 s reuse grace window.
export const NETWORK_RETRY_DELAYS_SECONDS = [5, 15, 30];
// localStorage key: the jti this browser must never try to renew again (shared by all tabs).
export const REFRESH_HALT_KEY = 'session-refresh-halt';
// localStorage key: {jti, deadline} of the renewal in progress. Retries of one token stop at the
// deadline even across reloads, sleep and tabs, so they always land inside the server's 120 s
// grace window and an unanswered rotation is never mistaken for a replay.
export const REFRESH_ATTEMPT_KEY = 'session-refresh-attempt';
export const REFRESH_RETRY_WINDOW_SECONDS = 90;
export const REFRESH_LOCK_NAME = 'open-webui-session-refresh';

export type RefreshAttempt = { jti: string; deadline: number };

export const parseRefreshAttempt = (raw: string | null): RefreshAttempt | null => {
	if (!raw) {
		return null;
	}
	try {
		const value = JSON.parse(raw);
		return value && typeof value.jti === 'string' && typeof value.deadline === 'number'
			? { jti: value.jti, deadline: value.deadline }
			: null;
	} catch {
		return null;
	}
};

/** Network failures and 5xx may hide a committed rotation: retry only inside the attempt window. */
export const isTransientRefreshFailure = (status: number | null): boolean =>
	status === null || status >= 500;

const decodeBase64Url = (segment: string): string => {
	const base64 = segment.replace(/-/g, '+').replace(/_/g, '/');
	const padded = base64 + '='.repeat((4 - (base64.length % 4)) % 4);
	const binary = atob(padded);
	const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0));
	return new TextDecoder().decode(bytes);
};

const asNumber = (value: unknown): number | null =>
	typeof value === 'number' && Number.isFinite(value) ? value : null;

const asString = (value: unknown): string | null =>
	typeof value === 'string' && value.length > 0 ? value : null;

export const decodeJwtClaims = (token: string | null | undefined): TokenClaims | null => {
	if (typeof token !== 'string' || !token) {
		return null;
	}
	const parts = token.split('.');
	if (parts.length !== 3) {
		return null;
	}
	try {
		const payload = JSON.parse(decodeBase64Url(parts[1]));
		if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
			return null;
		}
		const jti = asString(payload.jti);
		return {
			id: asString(payload.id),
			jti,
			chain: asString(payload.sid) ?? jti,
			iat: asNumber(payload.iat),
			exp: asNumber(payload.exp)
		};
	} catch {
		return null;
	}
};

/** Same user and same login lineage (a renewed token of the session already shown). */
export const sameLogin = (a: TokenClaims | null, b: TokenClaims | null): boolean =>
	!!a && !!b && a.id !== null && a.id === b.id && a.chain !== null && a.chain === b.chain;

/** Seconds before `exp` at which the UI treats the session as over; scaled down for short lifetimes. */
export const expiryBuffer = (claims: TokenClaims | null): number => {
	if (!claims || claims.iat === null || claims.exp === null || claims.exp <= claims.iat) {
		return 60;
	}
	return Math.max(5, Math.min(60, Math.floor((claims.exp - claims.iat) * 0.1)));
};

export const shouldRefresh = ({
	claims,
	now,
	idleSeconds,
	visit = false,
	activityWindowSeconds = ACTIVITY_WINDOW_SECONDS
}: {
	claims: TokenClaims | null;
	now: number;
	idleSeconds: number;
	visit?: boolean;
	activityWindowSeconds?: number;
}): boolean => {
	if (!claims || claims.jti === null || claims.iat === null || claims.exp === null) {
		return false;
	}
	if (claims.exp <= claims.iat) {
		return false;
	}
	const lifetime = claims.exp - claims.iat;
	return now - claims.iat >= lifetime / 2 && (visit || (idleSeconds >= 0 && idleSeconds <= activityWindowSeconds));
};

/** Delay before retry number `failures` (1-based) after network errors, or null to give up. */
export const networkRetryDelay = (failures: number): number | null =>
	failures >= 1 && failures <= NETWORK_RETRY_DELAYS_SECONDS.length
		? NETWORK_RETRY_DELAYS_SECONDS[failures - 1]
		: null;

type RefreshResult = { status: number; data: any; retryAfter: number | null };
export function interceptSession401(send: typeof fetch, base: URL, on401: (token: string) => Promise<void>): typeof fetch {
	return async (input, init) => {
		const response = await send(input, init);
		if (response.status !== 401) return response;
		const request = input instanceof Request ? input : null;
		const url = new URL(request?.url ?? String(input), base);
		const header = new Headers(init?.headers ?? request?.headers).get('authorization');
		const token = /^Bearer ([^\s]+)$/i.exec(header ?? '')?.[1];
		if (token && url.origin === base.origin && !/\/auths\/(signout|refresh)\/?$/.test(url.pathname)) {
			await on401(token);
		}
		return response;
	};
}
type RecoveryIO = {
	storage: () => Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;
	now: () => number;
	serverNow: () => number;
	canRecover: () => boolean;
	online: () => boolean;
	lock: (action: () => Promise<void>) => Promise<void>;
	refresh: (token: string) => Promise<RefreshResult>;
	unauthorized: (token: string) => Promise<boolean>;
	adopt: (token: string, exp: number | null, serverTime: number) => void;
	clear: (token: string) => void;
};

function singleFlight() {
	const pending = new Map<string, Promise<void>>();
	return (token: string, action: () => Promise<void>) => {
		const existing = pending.get(token);
		if (existing) return existing;
		const request = Promise.resolve().then(action).finally(() => pending.delete(token));
		pending.set(token, request);
		return request;
	};
}

export function createSessionRecovery(io: RecoveryIO) {
	const rotateOnce = singleFlight();
	const recheckOnce = singleFlight();
	let activity = -Infinity;
	let visited: string | null = null;
	let retry = { jti: '', after: 0, failures: 0 };
	const stored = () => io.storage().getItem('token');
	const current = (token: string) => io.canRecover() && stored() === token;
	const halted = (jti: string) => io.storage().getItem(REFRESH_HALT_KEY) === jti;
	const halt = (jti: string) => io.storage().setItem(REFRESH_HALT_KEY, jti);
	const eligible = (token: string, visit = false) => shouldRefresh({
		claims: decodeJwtClaims(token), now: io.serverNow(), idleSeconds: io.now() - activity, visit
	});

	const rotate = (token: string) => rotateOnce(token, () => io.lock(async () => {
		const claims = decodeJwtClaims(token);
		const jti = claims?.jti;
		if (!current(token) || !jti || halted(jti) || !io.online()) return;
		const storage = io.storage();
		const attempt = parseRefreshAttempt(storage.getItem(REFRESH_ATTEMPT_KEY));
		const deadline = attempt?.jti === jti ? attempt.deadline : io.now() + REFRESH_RETRY_WINDOW_SECONDS;
		if (io.now() >= deadline) return halt(jti);
		if (retry.jti !== jti) retry = { jti, after: 0, failures: 0 };
		if (io.now() < retry.after) return;
		storage.setItem(REFRESH_ATTEMPT_KEY, JSON.stringify({ jti, deadline }));
		const result = await io.refresh(token).catch(() => null);
		if (!current(token) || halted(jti)) return;
		if (isTransientRefreshFailure(result?.status ?? null)) {
			const delay = networkRetryDelay(++retry.failures);
			retry.after = delay === null ? deadline : Math.min(deadline, io.now() + delay);
		} else if (result?.status === 409) {
			// Wait for the winner's storage update; do not send this pair again.
			retry.after = deadline;
		} else if (result?.status === 429) {
			retry.after = io.now() + (result.retryAfter ?? 60);
			if (result.data?.detail === 'session_refresh_too_soon') storage.removeItem(REFRESH_ATTEMPT_KEY);
		} else if (result?.status === 200 && result.data?.refreshed && sameLogin(claims, decodeJwtClaims(result.data.token))) {
			storage.removeItem(REFRESH_ATTEMPT_KEY);
			io.adopt(result.data.token, result.data.expires_at, result.data.server_time);
		} else {
			halt(jti);
		}
	}));

	const recheck = (token: string) => recheckOnce(token, async () => {
		if (!current(token) || !await io.unauthorized(token) || !current(token)) return;
		const jti = decodeJwtClaims(token)?.jti;
		if (jti && !halted(jti)) {
			if (!eligible(token, visited === token)) {
				// An idle page must not keep itself alive through background 401s.
				if (eligible(token, true)) return;
				// Server clock has been synchronized by the probe. A rejected fresh token isn't renewable.
			} else {
				await rotate(token);
				if (!halted(jti)) return;
			}
		}
		if (current(token)) io.clear(token);
	});

	const check = (visit: boolean): Promise<void> | null => {
		const token = stored();
		if (!token || !current(token) || !eligible(token, visit)) return null;
		if (visit) visited = token;
		return rotate(token).then(() => {
			const claims = decodeJwtClaims(token);
			if (current(token) && claims?.jti && halted(claims.jti) && io.serverNow() >= (claims.exp ?? Infinity)) {
				return recheck(token);
			}
		});
	};
	return {
		activity: () => { activity = io.now(); },
		recheck, check,
		startup(waitForVisit: () => Promise<void> | null): Promise<void> | null {
			const token = stored();
			if (!token || !current(token) || !eligible(token, true)) return null;
			const waiting = waitForVisit();
			return waiting ? waiting.then(() => current(token) ? check(true) ?? undefined : undefined) : check(true);
		}
	};
}

import { describe, expect, it } from 'vitest';
import { getServerDisconnectDelay } from './socketReconnect';

describe('getServerDisconnectDelay', () => {
	it('reconnects at once after a connection that lasted', () => {
		expect(getServerDisconnectDelay(0, false, 1)).toBe(0);
	});

	it('backs off while connections keep being closed early', () => {
		expect([1, 2, 3, 7, 50].map((count) => getServerDisconnectDelay(count, false, 0))).toEqual([
			1000, 2000, 4000, 60_000, 60_000
		]);
	});

	it('hardly retries with an expired token', () => {
		expect(getServerDisconnectDelay(0, true, 0)).toBe(60_000);
		expect(getServerDisconnectDelay(1, true, 1)).toBe(75_000);
	});
});

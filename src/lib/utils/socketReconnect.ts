export const STABLE_CONNECTION_MS = 60_000;
const MAX_DELAY_MS = 60_000;

/**
 * How long to wait before reconnecting after the server closed the connection. It closes one whose session
 * ended, so reconnecting at once with the same token can repeat that many times a second.
 *
 * `shortConnections` counts the connections in a row that did not last STABLE_CONNECTION_MS.
 */
export const getServerDisconnectDelay = (
	shortConnections: number,
	tokenExpired: boolean,
	random = Math.random()
): number => {
	if (!tokenExpired && shortConnections === 0) return 0;
	const delay = tokenExpired ? MAX_DELAY_MS : 1000 * 2 ** (shortConnections - 1);
	return Math.min(delay, MAX_DELAY_MS) * (1 + random / 4);
};

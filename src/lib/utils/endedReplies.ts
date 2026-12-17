type Reply = { id: string; role?: string; done?: boolean; meta?: { task_id?: string } | null };

/**
 * Ids of the replies that were running when a refresh started, still look so on the page, and have ended
 * according to the server. A reply that ends while its chat is loading does this: its last events arrive
 * before the page listens, and the copy being loaded is older than them.
 */
export const getEndedReplies = (
	atStart: Reply[],
	shown: Record<string, Reply>,
	saved: Record<string, Reply>,
	savedTaskIds: unknown
): string[] => {
	if (!Array.isArray(savedTaskIds) || savedTaskIds.length > 0) return [];
	return atStart
		.filter(({ id, role, done }) => {
			if (role !== 'assistant' || done !== false) return false;
			const taskId = shown[id]?.meta?.task_id;
			return (
				shown[id]?.done === false &&
				saved[id]?.done === true &&
				(!taskId || taskId === saved[id].meta?.task_id)
			);
		})
		.map(({ id }) => id);
};

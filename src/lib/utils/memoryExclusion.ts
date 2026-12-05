import { toast } from 'svelte-sonner';

import { setChatMemoryExcluded } from '$lib/apis/chats';
import { setChatMemoryExcludedLocally } from '$lib/stores/chatList';

// Fork: one request per chat at a time, wherever it was started from.
const pending = new Set<string>();

/**
 * Keeps a saved chat out of the memory system, or lets it back in, and shows the value the server
 * confirmed in every open chat and list. Returns that value, or null when nothing was changed.
 */
export const saveChatMemoryExcluded = async (
	id: string,
	excluded: boolean,
	t: (key: string) => string
): Promise<boolean | null> => {
	if (!id || pending.has(id)) return null;
	pending.add(id);
	try {
		const res = await setChatMemoryExcluded(localStorage.token, id, excluded);
		const confirmed = res?.meta?.memory_excluded === true;
		setChatMemoryExcludedLocally(res?.id ?? id, confirmed);
		toast.success(
			t(confirmed ? 'chat.memoryExcluded.enabledToast' : 'chat.memoryExcluded.restoredToast')
		);
		return confirmed;
	} catch (error) {
		console.error('Failed to change memory exclusion:', error);
		toast.error(t('chat.memoryExcluded.failedToast'));
		return null;
	} finally {
		pending.delete(id);
	}
};

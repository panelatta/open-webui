import { writable } from 'svelte/store';
import { v4 as uuidv4 } from 'uuid';

// Fork: a tab snapshot keeps the logical draft, including an id learned after unmount.
export const createQueueDraft = () => ({
	key: `draft:${uuidv4()}`,
	started: false,
	creating: false,
	id: writable('')
});

// Fork: a rebuilt view can wait on a dequeue started by its predecessor.
export const queueLocks = new Map<string, Set<(id: string) => void>>();

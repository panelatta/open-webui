import { describe, expect, it } from 'vitest';
import { getEndedReplies } from './endedReplies';

const reply = (done: boolean, task_id?: string) => ({ done, meta: task_id ? { task_id } : null });
const running = { a: reply(false, 't1') };
const finished = { a: reply(true, 't1') };

describe('getEndedReplies', () => {
	it('finds a reply that ended while its chat was loading', () => {
		expect(getEndedReplies(['a'], running, finished, [])).toEqual(['a']);
		expect(getEndedReplies(['a'], { a: reply(false) }, finished, [])).toEqual(['a']);
	});

	it('needs the server to say that the reply is done and no task is left', () => {
		expect(getEndedReplies(['a'], running, running, [])).toEqual([]);
		expect(getEndedReplies(['a'], running, {}, [])).toEqual([]);
		expect(getEndedReplies(['a'], running, finished, ['t1'])).toEqual([]);
		expect(getEndedReplies(['a'], running, finished, undefined)).toEqual([]);
	});

	it('leaves a reply that was continued or regenerated meanwhile', () => {
		expect(getEndedReplies([], running, finished, [])).toEqual([]);
		expect(getEndedReplies(['a'], { a: reply(false, 't2') }, finished, [])).toEqual([]);
	});

	it('leaves other running replies alone', () => {
		const shown = { ...running, b: reply(false, 't2') };
		const saved = { ...finished, b: reply(true, 't0') };
		expect(getEndedReplies(['a'], shown, saved, [])).toEqual(['a']);
	});
});

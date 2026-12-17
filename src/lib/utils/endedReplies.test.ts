import { describe, expect, it } from 'vitest';
import { getEndedReplies } from './endedReplies';

const reply = (id: string, done: boolean, task_id?: string) => ({
	id,
	role: 'assistant',
	done,
	meta: task_id ? { task_id } : null
});
const byId = (...replies: ReturnType<typeof reply>[]) =>
	Object.fromEntries(replies.map((item) => [item.id, item]));

describe('getEndedReplies', () => {
	const running = reply('a', false, 't1');

	it('finds a reply that ended while its chat was loading', () => {
		expect(getEndedReplies([running], byId(running), byId(reply('a', true, 't1')), [])).toEqual(['a']);
		const untracked = reply('a', false);
		expect(getEndedReplies([untracked], byId(untracked), byId(reply('a', true, 't1')), [])).toEqual([
			'a'
		]);
	});

	it('needs the server to say that the reply is done and no task is left', () => {
		expect(getEndedReplies([running], byId(running), byId(reply('a', false, 't1')), [])).toEqual([]);
		expect(getEndedReplies([running], byId(running), byId(reply('a', true, 't1')), ['t1'])).toEqual([]);
		expect(getEndedReplies([running], byId(running), byId(reply('a', true, 't1')), undefined)).toEqual(
			[]
		);
		expect(getEndedReplies([running], byId(running), {}, [])).toEqual([]);
	});

	it('leaves a reply that was continued or regenerated meanwhile', () => {
		const finished = reply('a', true, 't1');
		expect(getEndedReplies([finished], byId(running), byId(finished), [])).toEqual([]);
		expect(getEndedReplies([running], byId(reply('a', false, 't2')), byId(finished), [])).toEqual([]);
	});

	it('leaves user messages alone', () => {
		const message = { ...running, role: 'user' };
		expect(getEndedReplies([message], byId(message), byId(reply('a', true, 't1')), [])).toEqual([]);
	});
});

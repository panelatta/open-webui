import { describe, expect, it } from 'vitest';
import {
	buildOutputDisplayItems,
	getOutputImageFileIds,
	getOutputText,
	type OutputItem
} from './structuredOutput';

const text = (id: string, value: string): OutputItem => ({
	type: 'message',
	id,
	status: 'completed',
	content: [{ type: 'output_text', text: value }]
});
const thinking = (id: string): OutputItem => ({ type: 'reasoning', id, status: 'completed', summary: [] });
const search = (id: string): OutputItem => ({ type: 'web_search_call', id, status: 'completed' });
const picture = (id: string): OutputItem => ({
	type: 'image_generation_call',
	id,
	status: 'completed',
	file: { id: `file-${id}`, url: `/api/v1/files/file-${id}/content` }
});
const drawing: OutputItem = { type: 'image_generation_call', id: 'new', status: 'in_progress' };
const shape = (output: OutputItem[], running = false) =>
	buildOutputDisplayItems(output, running).map((item) =>
		item.type === 'images'
			? item.images.map((image) => image.src ?? 'drawing')
			: item.type === 'message'
				? item.text
				: item.type === 'detail_group'
					? `${item.type}:${item.tokens.length}`
					: item.type
	);
const src = (id: string) => `/api/v1/files/file-${id}/content`;

describe('pictures in a reply', () => {
	it('shows a picture after the text that introduces it, not with the tool calls', () => {
		expect(shape([search('a'), search('b'), text('t', 'Found it.'), picture('p')])).toEqual([
			'detail_group:2',
			'Found it.',
			[src('p')]
		]);
	});

	it('keeps the thinking around several pictures in one block', () => {
		const output = [
			thinking('1'),
			picture('a'),
			thinking('2'),
			picture('b'),
			picture('c'),
			thinking('3'),
			text('t', 'Fixed.')
		];
		expect(shape(output)).toEqual(['detail_group:3', [src('a'), src('b'), src('c')], 'Fixed.']);
	});

	it('keeps pictures on their side of everything else that is shown', () => {
		expect(shape([picture('a'), text('t', 'Then'), picture('b')])).toEqual([
			[src('a')],
			'Then',
			[src('b')]
		]);
		const visualization = {
			type: 'function_call',
			id: 'v',
			call_id: 'v',
			name: 'render_visualization',
			tool_type: 'builtin',
			tool_id: 'builtin:render_visualization',
			status: 'completed'
		};
		expect(shape([picture('a'), visualization, text('t', 'Done')])).toEqual([
			[src('a')],
			'visualization',
			'Done'
		]);
	});

	it('still shows pictures stored inline', () => {
		const inline = { type: 'image_generation_call', id: 'i', status: 'completed', result: 'AAAA' };
		expect(shape([inline])).toEqual([['data:image/png;base64,AAAA']]);
	});

	it('says that a picture is being drawn only while the reply runs', () => {
		expect(shape([text('t', 'Wait'), drawing], true)).toEqual(['Wait', ['drawing']]);
		expect(shape([text('t', 'Wait'), drawing])).toEqual(['Wait']);
		expect(shape([{ ...drawing, status: 'failed' }], true)).toEqual([]);
	});

	it('names the files that the output shows', () => {
		expect([...getOutputImageFileIds([picture('a'), drawing, text('t', 'x')])]).toEqual(['file-a']);
		expect(getOutputImageFileIds(null).size).toBe(0);
	});

	it('gives each picture its request, in the order drawn, and an id of its own', () => {
		const output = [
			{ ...picture('a'), revised_prompt: ' Remove a leg ' },
			thinking('1'),
			{ ...picture('b'), id: 'a', revised_prompt: 'Add a leg' },
			{ ...picture('c'), revised_prompt: null }
		];
		const items = buildOutputDisplayItems(output);
		const images = items.flatMap((item) => (item.type === 'images' ? item.images : []));
		expect(images.map((image) => image.prompt)).toEqual(['Remove a leg', 'Add a leg', '']);
		const ids = (...names: string[]) =>
			buildOutputDisplayItems(names.map(picture)).flatMap((item) =>
				item.type === 'images' ? item.images.map((image) => image.id) : []
			);
		expect(new Set(ids('a', 'a-2', 'a', 'a')).size).toBe(4);
	});
});

describe('citation markers', () => {
	const marker = '\ue200cite\ue202turn4view0\ue202turn5search1\ue201';

	it('hides markers without an address', () => {
		expect(getOutputText([text('t', `One.${marker} Two.${marker}`)])).toBe('One. Two.');
	});

	it('hides a marker that is still arriving', () => {
		for (let length = 1; length <= marker.length; length++)
			expect(getOutputText([text('t', `One.${marker.slice(0, length)}`)])).toBe('One.');
	});

	it('keeps other private-use characters', () => {
		expect(getOutputText([text('t', 'icon \ue200 and \ue201x')])).toBe('icon \ue200 and \ue201x');
	});
});

<script lang="ts">
	import { getContext, tick } from 'svelte';

	/** What the model asked the drawing tool for. Often long, so it starts cut off after a few lines. */
	export let text = '';

	const i18n = getContext<typeof import('$lib/i18n').default>('i18n');

	let element: HTMLDivElement | null = null;
	let width = 0;
	let expanded = false;
	let clamped = false;

	// Open text has nothing cut off, so it keeps the answer from when it was closed.
	const measure = async () => {
		await tick();
		if (element && !expanded) {
			clamped = element.scrollHeight > element.clientHeight + 1;
		}
	};
	$: {
		void text;
		void width;
		measure();
	}
</script>

<div
	class="mb-1.5 border-s-2 border-base-100 dark:border-base-800 ps-3 text-sm text-base-500 dark:text-base-400"
>
	<div class="text-xs font-medium">{$i18n.t('Image prompt')}</div>
	<div
		bind:this={element}
		bind:clientWidth={width}
		dir="auto"
		class="whitespace-pre-wrap [overflow-wrap:anywhere] {expanded ? '' : 'line-clamp-3'}"
	>
		{text}
	</div>
	{#if clamped}
		<button
			type="button"
			class="text-xs underline hover:text-base-700 dark:hover:text-base-200 transition"
			aria-expanded={expanded}
			on:click={() => {
				expanded = !expanded;
				measure();
			}}
		>
			{expanded ? $i18n.t('Show less') : $i18n.t('Show more')}
		</button>
	{/if}
</div>

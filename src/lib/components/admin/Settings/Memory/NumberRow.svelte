<script lang="ts">
	import AdminSettingRow from '../AdminSettingRow.svelte';

	export let label = '';
	export let description = '';
	export let value: number | null | undefined;
	export let min: number | undefined = undefined;
	export let max: number | undefined = undefined;
	export let unit = '';
	export let required = true;
	export let placeholder = '';
</script>

<AdminSettingRow {label} {description} let:labelId>
	<div class="flex items-center gap-1.5">
		<input
			id={`${labelId}-control`}
			type="number"
			step="1"
			{min}
			{max}
			{required}
			{placeholder}
			bind:value
			class="h-7 w-20 rounded-lg border border-base-100/50 bg-base-50/40 px-2 text-right text-xs tabular-nums text-base-700 outline-hidden transition-colors placeholder:text-base-400 focus:border-blue-400 dark:border-base-0/[0.04] dark:bg-base-0/[0.03] dark:text-base-300 dark:placeholder:text-base-600 dark:focus:border-blue-500"
		/>
		{#if unit}
			<span class="w-7 shrink-0 text-[0.6875rem] text-base-400 dark:text-base-600">{unit}</span>
		{/if}
	</div>
</AdminSettingRow>

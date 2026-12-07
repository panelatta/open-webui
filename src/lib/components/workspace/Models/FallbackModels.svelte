<script lang="ts">
	import { getContext } from 'svelte';
	import { baseModels } from '$lib/stores';
	import ModelSettingsSection from './ModelSettingsSection.svelte';
	import TypeaheadSelector from './TypeaheadSelector.svelte';
	import ChevronUp from '$lib/components/icons/ChevronUp.svelte';
	import ChevronDown from '$lib/components/icons/ChevronDown.svelte';
	import XMark from '$lib/components/icons/XMark.svelte';

	const i18n: any = getContext('i18n');

	// Ordered model IDs to try when this model cannot answer.
	export let modelIds: string[] = [];
	export let selfId = '';
	export let disabled = false;
	// 'policy': the list for replies the provider's safety check stopped.
	export let kind: 'unavailable' | 'policy' = 'unavailable';

	const MAX_FALLBACK_MODELS = 8;

	$: candidates = ($baseModels ?? []).filter(
		(model) =>
			model.id !== selfId &&
			!('owner_id' in model && model.owner_id) &&
			!String(model.id).startsWith('agent:')
	);
	$: items = candidates.map((model) => ({
		id: model.id,
		name: model.name,
		meta: model.info?.meta
	}));

	const findModel = (id: string) => ($baseModels ?? []).find((model) => model.id === id);
	const nameOf = (id: string) => findModel(id)?.name || id;
	const isWorkspaceModel = (id: string) => Boolean(findModel(id)?.info?.base_model_id);

	$: summary =
		modelIds.length > 0 ? modelIds.map((id) => nameOf(id)).join(' → ') : $i18n.t('None');

	const move = (index: number, offset: number) => {
		const target = index + offset;
		if (target < 0 || target >= modelIds.length) return;
		const next = [...modelIds];
		[next[index], next[target]] = [next[target], next[index]];
		modelIds = next;
	};
</script>

<ModelSettingsSection
	label={kind === 'policy' ? $i18n.t('Safety-check fallback models') : $i18n.t('Fallback models')}
	description={kind === 'policy'
		? $i18n.t(
				'Tried in order when the provider’s safety check refuses this model’s request or stops its reply. The reply starts over on the chosen model, and nothing the stopped model wrote is passed on. Choose a model from another provider: one from the same provider would be stopped the same way. The fallback models above are not used for this.'
			)
		: $i18n.t(
				'Tried in order when this model is unavailable: missing from the model list, or the provider reports it overloaded before answering. A workspace model is used as it is; a bare model keeps this model’s prompt, tools and memory and only replaces its base model.'
			)}
	{summary}
>
	{#if modelIds.length > 0}
		<ol class="mb-1 flex flex-col gap-0.5">
			{#each modelIds as id, index (id)}
				<li
					class="grid grid-cols-[1.25rem_minmax(0,1fr)_auto] items-center gap-2 rounded-md px-1 py-1 text-xs hover:bg-base-50 dark:hover:bg-base-850"
				>
					<span class="text-right text-base-500 tabular-nums">{index + 1}</span>
					<span class="flex min-w-0 items-baseline gap-1.5">
						<span
							class="truncate {findModel(id) ? 'text-base-900 dark:text-base-100' : 'text-base-500'}"
							title={id}>{nameOf(id)}</span
						>
						<span class="shrink-0 text-[0.6875rem] text-base-500 dark:text-base-400">
							{#if !findModel(id)}
								{$i18n.t('Not in the model list')}
							{:else if isWorkspaceModel(id)}
								{$i18n.t('Workspace model: used as is')}
							{:else}
								{$i18n.t('Bare model: replaces the base only')}
							{/if}
						</span>
					</span>
					<span class="flex items-center gap-0.5 text-base-500 dark:text-base-400">
						<button
							type="button"
							class="rounded p-0.5 hover:text-base-900 disabled:opacity-30 dark:hover:text-base-100"
							aria-label={$i18n.t('Move up')}
							title={$i18n.t('Move up')}
							disabled={disabled || index === 0}
							on:click={() => move(index, -1)}
						>
							<ChevronUp className="size-3" strokeWidth="2" />
						</button>
						<button
							type="button"
							class="rounded p-0.5 hover:text-base-900 disabled:opacity-30 dark:hover:text-base-100"
							aria-label={$i18n.t('Move down')}
							title={$i18n.t('Move down')}
							disabled={disabled || index === modelIds.length - 1}
							on:click={() => move(index, 1)}
						>
							<ChevronDown className="size-3" strokeWidth="2" />
						</button>
						<button
							type="button"
							class="rounded p-0.5 hover:text-base-900 disabled:opacity-30 dark:hover:text-base-100"
							aria-label={$i18n.t('Remove')}
							title={$i18n.t('Remove')}
							{disabled}
							on:click={() => (modelIds = modelIds.filter((value) => value !== id))}
						>
							<XMark className="size-3" />
						</button>
					</span>
				</li>
			{/each}
		</ol>
	{/if}

	<TypeaheadSelector
		id={kind === 'policy' ? 'model-policy-fallbacks' : 'model-fallbacks'}
		triggerLabel={kind === 'policy'
			? $i18n.t('Add safety-check fallback model')
			: $i18n.t('Add fallback model')}
		{items}
		selectedIds={modelIds}
		disabled={disabled || modelIds.length >= MAX_FALLBACK_MODELS}
		placeholder={$i18n.t('Search Models')}
		emptyLabel={$i18n.t('No models found')}
		variant="dropdown"
		on:select={(e) => {
			const id = e.detail.id;
			if (modelIds.includes(id)) {
				modelIds = modelIds.filter((value) => value !== id);
			} else if (modelIds.length < MAX_FALLBACK_MODELS) {
				modelIds = [...modelIds, id];
			}
		}}
		on:enableall={(e) => {
			modelIds = [...new Set([...modelIds, ...e.detail.map((model) => model.id)])].slice(
				0,
				MAX_FALLBACK_MODELS
			);
		}}
		on:clear={() => (modelIds = [])}
	/>
</ModelSettingsSection>

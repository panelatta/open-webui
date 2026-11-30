<script lang="ts">
	import { getContext } from 'svelte';

	import Switch from '$lib/components/common/Switch.svelte';
	import ModelSettingsSection from './ModelSettingsSection.svelte';
	import {
		defaultLayer,
		extractorEnabled,
		layerNames,
		memoryConfigError,
		type MemoryConfig
	} from './memorySystem';

	export let value: MemoryConfig | undefined = undefined;
	export let disabled = false;

	const i18n = getContext<any>('i18n');
	const inputClass =
		'h-7 w-full rounded-lg border border-base-100/50 bg-base-50/40 px-2 text-xs text-base-700 outline-hidden transition-colors placeholder:text-base-400 focus:border-blue-400 disabled:opacity-50 dark:border-base-0/[0.04] dark:bg-base-0/[0.03] dark:text-base-300 dark:placeholder:text-base-600 dark:focus:border-blue-500';
	const labelClass = 'text-xs text-base-600 dark:text-base-400';
	const helpClass = 'mt-0.5 text-[0.6875rem] text-base-400 dark:text-base-600';
	const groupClass = 'mb-1.5 mt-4 text-[0.6875rem] text-base-400 dark:text-base-600';
	const camel = (name: string) => name.replace(/_([a-z])/g, (_, letter) => letter.toUpperCase());
	// What the model is given to read; `bio` is the one writing layer and sits with the extractor.
	const readLayers = ['profile', 'global_profile', 'recent', 'relevant', 'history_search'].filter((layer) =>
		layerNames.includes(layer)
	);

	$: t = (key: string) => $i18n.t(`settings.admin.models.memorySystem.${key}`);
	$: extractor = extractorEnabled(value?.extractor);
	$: options = value?.extractor && typeof value.extractor === 'object' ? value.extractor : {};
	$: scopeInvalid = memoryConfigError({ scope: value?.scope }) !== undefined;
	$: summary = [value?.scope || t('global'), extractor ? t('summaryExtractor') : '']
		.filter(Boolean)
		.join(' · ');
	$: layerState = (layer: string) => value?.layers?.[layer] ?? defaultLayer(layer, extractor);

	const setOption = (key: string, setting: string | number) => {
		value = { ...value, extractor: { ...options, enabled: true, [key]: setting } };
	};
	const setLayer = (layer: string, on: boolean) => {
		value = { ...value, layers: { ...value?.layers, [layer]: on } };
	};
	const toggleExtractor = (on: boolean) => {
		// `bio` follows the extractor unless it was set by hand.
		const layers = { ...value?.layers };
		if (layers.bio === defaultLayer('bio', extractor)) delete layers.bio;
		value = { ...value, extractor: { ...options, enabled: on }, layers };
	};
</script>

<ModelSettingsSection label={t('title')} description={t('description')} {summary}>
	<div class="max-w-md">
		<label class={labelClass} for="model-memory-scope">{t('scope.label')}</label>
		<input
			id="model-memory-scope"
			type="text"
			class="mt-1 {inputClass} {scopeInvalid ? '!border-red-400 dark:!border-red-500/70' : ''}"
			{disabled}
			autocomplete="off"
			spellcheck="false"
			placeholder={t('scope.placeholder')}
			aria-invalid={scopeInvalid}
			value={value?.scope ?? ''}
			on:input={(event) => (value = { ...value, scope: event.currentTarget.value.trim() })}
		/>
		<p class="{helpClass} {scopeInvalid ? '!text-red-500 dark:!text-red-400' : ''}">
			{scopeInvalid ? t('scope.invalid') : t('scope.description')}
		</p>

		<div class={groupClass}>{t('groups.write')}</div>
		<div class="flex flex-col gap-2.5">
			<div>
				<div class="flex items-center justify-between gap-4">
					<label class={labelClass} for="model-memory-extractor">{t('extractor.label')}</label>
					<Switch
						id="model-memory-extractor"
						ariaLabel={t('extractor.label')}
						{disabled}
						state={extractor}
						on:change={(event) => toggleExtractor(event.detail)}
					/>
				</div>
				<p class={helpClass}>{t('extractor.description')}</p>
			</div>

			{#if extractor}
				<div
					class="grid grid-cols-[minmax(0,1fr)_5.5rem] gap-2 border-s border-base-100/70 ps-3 dark:border-base-0/[0.06]"
				>
					<div>
						<label class={labelClass} for="model-memory-scene">{t('scene.label')}</label>
						<input
							id="model-memory-scene"
							type="text"
							class="mt-1 {inputClass}"
							{disabled}
							placeholder={t('scene.placeholder')}
							value={options.scene ?? ''}
							on:input={(event) => setOption('scene', event.currentTarget.value)}
						/>
					</div>
					<div>
						<label class={labelClass} for="model-memory-max">{t('maxPerTurn.label')}</label>
						<input
							id="model-memory-max"
							type="number"
							class="mt-1 {inputClass} text-right tabular-nums"
							{disabled}
							min="1"
							max="10"
							step="1"
							required
							value={options.max_per_turn ?? 3}
							on:input={(event) => setOption('max_per_turn', event.currentTarget.valueAsNumber)}
						/>
					</div>
					<div class="col-span-2">
						<label class={labelClass} for="model-memory-model">{t('model.label')}</label>
						<input
							id="model-memory-model"
							type="text"
							class="mt-1 {inputClass}"
							{disabled}
							autocomplete="off"
							spellcheck="false"
							placeholder={t('model.placeholder')}
							value={options.model ?? ''}
							on:input={(event) => setOption('model', event.currentTarget.value)}
						/>
					</div>
				</div>
			{/if}

			<div class="flex items-center justify-between gap-4">
				<label class={labelClass} for="model-memory-bio">{t('layers.bio.label')}</label>
				<Switch
					id="model-memory-bio"
					ariaLabel={t('layers.bio.label')}
					{disabled}
					state={layerState('bio')}
					on:change={(event) => setLayer('bio', event.detail)}
				/>
			</div>
		</div>

		<div class={groupClass}>{t('groups.read')}</div>
		<div class="flex flex-col gap-2.5">
			{#each readLayers as layer}
				{#if layer !== 'global_profile' || value?.scope}
					{@const label = t(`layers.${camel(layer)}.label`)}
					<div class="flex items-center justify-between gap-4">
						<label class={labelClass} for={'model-memory-' + layer}>{label}</label>
						<Switch
							id={'model-memory-' + layer}
							ariaLabel={label}
							{disabled}
							state={layerState(layer)}
							on:change={(event) => setLayer(layer, event.detail)}
						/>
					</div>
				{/if}
			{/each}
		</div>
	</div>
</ModelSettingsSection>

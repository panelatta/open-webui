<script lang="ts">
	import { getContext } from 'svelte';
	import Switch from '$lib/components/common/Switch.svelte';
	import ModelSettingsSection from './ModelSettingsSection.svelte';
	import { defaultLayer, extractorEnabled, layerNames, type MemoryConfig } from './memorySystem';

	export let value: MemoryConfig | undefined = undefined;
	export let disabled = false;
	const i18n = getContext<any>('i18n');
	const prefix = 'settings.admin.models.memorySystem';
	const inputClass = 'mt-1 w-full rounded-lg bg-base-50 px-2 py-1 dark:bg-base-850';
	$: enabled = extractorEnabled(value?.extractor);
	$: options = value?.extractor && typeof value.extractor === 'object' ? value.extractor : {};

	const setOption = (key: string, setting: string | number) => {
		value = { ...value, extractor: { ...options, [key]: setting } };
	};
	const toggleExtractor = (on: boolean) => {
		const layers = { ...value?.layers };
		if (layers.bio === defaultLayer('bio', enabled)) delete layers.bio;
		value = { ...value, extractor: { ...options, enabled: on }, layers };
	};
</script>

<ModelSettingsSection label={$i18n.t(`${prefix}.title`)} summary={value?.scope || $i18n.t(`${prefix}.global`)}>
	<div class="space-y-2 text-xs">
		<label class="block">
			{$i18n.t(`${prefix}.scope.label`)}
			<input type="text" class={inputClass} {disabled} value={value?.scope ?? ''}
				on:input={(event) => (value = { ...value, scope: event.currentTarget.value })} />
			<span class="text-base-500">{$i18n.t(`${prefix}.scope.description`)}</span>
		</label>
		<div class="flex items-center justify-between">
			<label for="model-memory-extractor">{$i18n.t(`${prefix}.extractor.label`)}</label>
			<Switch id="model-memory-extractor" ariaLabel={$i18n.t(`${prefix}.extractor.label`)} {disabled}
				state={enabled} on:change={(event) => toggleExtractor(event.detail)} />
		</div>
		{#if enabled}
			{#each ['scene', 'model'] as key}
				<label class="block">
					{$i18n.t(`${prefix}.${key}.label`)}
					<input type="text" class={inputClass} {disabled} value={options[key] ?? ''}
						on:input={(event) => setOption(key, event.currentTarget.value)} />
				</label>
			{/each}
			<label class="block">
				{$i18n.t(`${prefix}.maxPerTurn.label`)}
				<input type="number" class={inputClass} {disabled} min="1" max="10" step="1" required
					value={options.max_per_turn ?? 3} on:input={(event) => setOption('max_per_turn', event.currentTarget.valueAsNumber)} />
			</label>
		{/if}
		{#each layerNames as layer}
			{#if layer !== 'global_profile' || value?.scope}
				{@const layerKey = layer.replace(/_([a-z])/g, (_, letter) => letter.toUpperCase())}
				{@const label = $i18n.t(`${prefix}.layers.${layerKey}.label`)}
				<div class="flex items-center justify-between">
					<label for={'model-memory-' + layer}>{label}</label>
					<Switch id={'model-memory-' + layer} ariaLabel={label} {disabled}
						state={value?.layers?.[layer] ?? defaultLayer(layer, enabled)}
						on:change={(event) => (value = { ...value, layers: { ...value?.layers, [layer]: event.detail } })} />
				</div>
			{/if}
		{/each}
	</div>
</ModelSettingsSection>

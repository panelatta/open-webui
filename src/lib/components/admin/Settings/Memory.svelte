<script lang="ts">
	import { getContext, onMount } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { memorySystemConfig } from '$lib/apis/memories';
	import Switch from '$lib/components/common/Switch.svelte';
	import AdminSettingField from './AdminSettingField.svelte';
	import AdminSettingRow from './AdminSettingRow.svelte';
	import AdminSettingSaveButton from './AdminSettingSaveButton.svelte';
	import AdminSettingSection from './AdminSettingSection.svelte';
	import Dreaming from './Memory/Dreaming.svelte';

	export let saveHandler: Function;
	const i18n = getContext<any>('i18n');
	const groups = {
		general: ['enabled', 'user_char_limit'],
		profile: ['profile_enabled', 'profile_char_limit'],
		recent: [
			'recent_enabled', 'recent_max_chats', 'recent_days', 'recent_char_limit', 'recent_message_chars'
		],
		relevant: ['context_char_limit'],
		history: ['history_search_enabled'],
		guidance: ['bio_guidance']
	};
	const limits: Record<string, [number, number]> = {
		user_char_limit: [250, 100000],
		profile_char_limit: [1000, 50000],
		recent_max_chats: [1, 100],
		recent_days: [1, 90],
		recent_char_limit: [500, 30000],
		recent_message_chars: [50, 2000],
		context_char_limit: [250, 20000]
	};
	const inputClass = 'rounded-lg bg-base-50 px-2 py-1 text-xs dark:bg-base-850';
	let settings: Record<string, any> | null = null;
	let savedConfig: Record<string, any> | null = null;
	let saving = false;
	const fieldKey = (field: string) =>
		'settings.admin.memory.' + field.replace(/_([a-z])/g, (_, letter) => letter.toUpperCase());
	$: labels = Object.fromEntries(Object.keys(settings ?? {}).map((field) => [
		field, $i18n.t(/^(dream|schedule)_/.test(field) ? `settings.admin.memory.dreaming.${field}` : `${fieldKey(field)}.label`)
	]));

	onMount(async () => {
		try {
			settings = await memorySystemConfig(localStorage.token);
			savedConfig = structuredClone(settings);
		} catch (error) {
			toast.error(String(error));
		}
	});

	const save = async () => {
		if (!settings || saving) return;
		saving = true;
		try {
			settings = await memorySystemConfig(localStorage.token, settings);
			savedConfig = structuredClone(settings);
			await saveHandler();
		} catch (error) {
			toast.error(String(error));
		} finally {
			saving = false;
		}
	};
</script>

<form class="flex h-full flex-col text-sm" on:submit|preventDefault={save}>
	<h2 class="mb-4 text-sm font-medium">{$i18n.t('settings.admin.memory.title')}</h2>
	{#if settings}
		<div class="min-h-0 flex-1 overflow-y-auto scrollbar-hover pr-1.5">
			{#each Object.entries(groups) as [group, fields], index}
				<AdminSettingSection title={$i18n.t(`settings.admin.memory.sections.${group}.title`)} first={index === 0}>
					{#each fields as field}
						{@const description = $i18n.t(`${fieldKey(field)}.description`)}
						{#if limits[field] || field === 'bio_guidance'}
							<AdminSettingField label={labels[field]} {description} forId={'memory-' + field}>
								{#if limits[field]}
									<input id={'memory-' + field} type="number" required min={limits[field][0]} max={limits[field][1]}
										bind:value={settings[field]} class="w-24 {inputClass}" />
								{:else}
									<textarea id={'memory-' + field} rows="3" maxlength="2000" bind:value={settings[field]} class="w-full {inputClass}"></textarea>
								{/if}
							</AdminSettingField>
						{:else}
							<AdminSettingRow label={labels[field]} {description} let:labelId>
								<Switch bind:state={settings[field]} ariaLabelledbyId={labelId} />
							</AdminSettingRow>
						{/if}
					{/each}
				</AdminSettingSection>
			{/each}
			<Dreaming bind:settings />
		</div>
		<div class="flex justify-end pt-6">
			<AdminSettingSaveButton {settings} {savedConfig} {labels} disabled={saving} />
		</div>
	{/if}
</form>

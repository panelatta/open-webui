<script lang="ts">
	import { getContext, onMount } from 'svelte';
	import { toast } from 'svelte-sonner';

	import { memorySystemConfig } from '$lib/apis/memories';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import Switch from '$lib/components/common/Switch.svelte';
	import AdminSettingRow from './AdminSettingRow.svelte';
	import AdminSettingSaveButton from './AdminSettingSaveButton.svelte';
	import AdminSettingSection from './AdminSettingSection.svelte';
	import Dreaming from './Memory/Dreaming.svelte';
	import NumberRow from './Memory/NumberRow.svelte';

	export let saveHandler: Function;

	const i18n = getContext<any>('i18n');
	const GUIDANCE_LIMIT = 2000;

	// Field name -> translation key of its label, also used by the save button to list changes.
	const labelKeys: Record<string, string> = {
		enabled: 'enabled.label',
		user_char_limit: 'userCharLimit.label',
		bio_guidance: 'bioGuidance.label',
		profile_enabled: 'profileEnabled.label',
		profile_char_limit: 'profileCharLimit.label',
		recent_enabled: 'recentEnabled.label',
		recent_days: 'recentDays.label',
		recent_max_chats: 'recentMaxChats.label',
		recent_message_chars: 'recentMessageChars.label',
		recent_char_limit: 'recentCharLimit.label',
		context_char_limit: 'contextCharLimit.label',
		history_search_enabled: 'historySearchEnabled.label',
		dream_digest_model: 'dreaming.models.digest.label',
		dream_model: 'dreaming.models.fold.label',
		dream_fallback_model: 'dreaming.models.fallback.label',
		dream_profile_chars: 'dreaming.models.profileChars.label',
		dream_no_sensitive: 'dreaming.models.noSensitive.label',
		schedule_enable: 'dreaming.schedule.enable.label',
		schedule_time: 'dreaming.schedule.time.label',
		schedule_timezone: 'dreaming.schedule.timezone.label',
		schedule_scopes: 'dreaming.schedule.scopes.label',
		schedule_consolidate: 'dreaming.schedule.consolidate.label',
		schedule_auto_apply: 'dreaming.schedule.autoApply.label',
		schedule_user_id: 'dreaming.schedule.user.label',
		schedule_all_users: 'dreaming.schedule.allUsers.label',
		schedule_user_max_calls: 'dreaming.schedule.userMaxCalls.label'
	};

	let view: 'context' | 'dreaming' = 'context';
	let settings: Record<string, any> | null = null;
	let savedConfig: Record<string, any> | null = null;
	let loading = true;
	let saving = false;

	$: t = (key: string, options?: Record<string, any>) =>
		$i18n.t(`settings.admin.memory.${key}`, options);
	$: labels = Object.fromEntries(Object.entries(labelKeys).map(([field, key]) => [field, t(key)]));
	$: chars = t('units.chars');

	onMount(async () => {
		try {
			settings = await memorySystemConfig(localStorage.token);
			savedConfig = structuredClone(settings);
		} catch (error) {
			toast.error(`${error}`);
		} finally {
			loading = false;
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
			toast.error(`${error}`);
		} finally {
			saving = false;
		}
	};
</script>

<form class="flex h-full flex-col justify-between text-sm" on:submit|preventDefault={save}>
	<div class="mb-4 flex items-center justify-between gap-4">
		<h2 class="text-sm font-medium text-base-900 dark:text-base-0">{t('title')}</h2>

		<div
			class="flex rounded-lg bg-base-50 p-0.5 text-xs dark:bg-base-0/[0.04]"
			role="tablist"
			aria-label={t('title')}
		>
			{#each ['context', 'dreaming'] as name}
				<button
					type="button"
					role="tab"
					aria-selected={view === name}
					class="h-6 rounded-md px-2.5 transition-colors {view === name
						? 'bg-base-0 text-base-900 shadow-xs dark:bg-base-0/[0.08] dark:text-base-0'
						: 'text-base-500 hover:text-base-800 dark:text-base-400 dark:hover:text-base-200'}"
					on:click={() => (view = name)}
				>
					{t(`tabs.${name}`)}
				</button>
			{/each}
		</div>
	</div>

	<div class="min-h-0 flex-1 overflow-y-auto scrollbar-hover pr-1.5">
		{#if loading}
			<div class="flex justify-center py-8"><Spinner className="size-6" /></div>
		{:else if settings}
			<div class={view === 'context' ? '' : 'hidden'}>
				<AdminSettingSection title={t('sections.general.title')} first>
					<AdminSettingRow
						label={t('enabled.label')}
						description={t('enabled.description')}
						let:labelId
					>
						<Switch bind:state={settings.enabled} ariaLabelledbyId={labelId} />
					</AdminSettingRow>
					<NumberRow
						label={t('userCharLimit.label')}
						description={t('userCharLimit.description')}
						bind:value={settings.user_char_limit}
						min={250}
						max={100000}
						unit={chars}
					/>
				</AdminSettingSection>

				<AdminSettingSection title={t('sections.guidance.title')}>
					<div>
						<label class="text-xs text-base-600 dark:text-base-400" for="memory-guidance">
							{t('bioGuidance.label')}
						</label>
						<textarea
							id="memory-guidance"
							rows="5"
							maxlength={GUIDANCE_LIMIT}
							bind:value={settings.bio_guidance}
							aria-describedby="memory-guidance-help"
							class="mt-1 block w-full resize-y rounded-lg border border-base-100/50 bg-base-50/40 px-2.5 py-2 text-xs leading-relaxed text-base-700 outline-hidden transition-colors focus:border-blue-400 dark:border-base-0/[0.04] dark:bg-base-0/[0.03] dark:text-base-300 dark:focus:border-blue-500"
						></textarea>
						<div
							class="mt-1 flex justify-between gap-4 text-[0.6875rem] text-base-400 dark:text-base-600"
						>
							<p id="memory-guidance-help">{t('bioGuidance.description')}</p>
							<span class="shrink-0 tabular-nums">
								{(settings.bio_guidance ?? '').length} / {GUIDANCE_LIMIT}
							</span>
						</div>
					</div>
				</AdminSettingSection>

				<AdminSettingSection title={t('sections.profile.title')}>
					<AdminSettingRow
						label={t('profileEnabled.label')}
						description={t('profileEnabled.description')}
						let:labelId
					>
						<Switch bind:state={settings.profile_enabled} ariaLabelledbyId={labelId} />
					</AdminSettingRow>
					{#if settings.profile_enabled}
						<NumberRow
							label={t('profileCharLimit.label')}
							description={t('profileCharLimit.description')}
							bind:value={settings.profile_char_limit}
							min={1000}
							max={50000}
							unit={chars}
						/>
					{/if}
				</AdminSettingSection>

				<AdminSettingSection title={t('sections.recent.title')}>
					<AdminSettingRow
						label={t('recentEnabled.label')}
						description={t('recentEnabled.description')}
						let:labelId
					>
						<Switch bind:state={settings.recent_enabled} ariaLabelledbyId={labelId} />
					</AdminSettingRow>
					{#if settings.recent_enabled}
						<NumberRow
							label={t('recentDays.label')}
							description={t('recentDays.description')}
							bind:value={settings.recent_days}
							min={1}
							max={90}
							unit={t('units.days')}
						/>
						<NumberRow
							label={t('recentMaxChats.label')}
							description={t('recentMaxChats.description')}
							bind:value={settings.recent_max_chats}
							min={1}
							max={100}
							unit={t('units.chats')}
						/>
						<NumberRow
							label={t('recentMessageChars.label')}
							description={t('recentMessageChars.description')}
							bind:value={settings.recent_message_chars}
							min={50}
							max={2000}
							unit={chars}
						/>
						<NumberRow
							label={t('recentCharLimit.label')}
							description={t('recentCharLimit.description')}
							bind:value={settings.recent_char_limit}
							min={500}
							max={30000}
							unit={chars}
						/>
					{/if}
				</AdminSettingSection>

				<AdminSettingSection title={t('sections.relevant.title')}>
					<NumberRow
						label={t('contextCharLimit.label')}
						description={t('contextCharLimit.description')}
						bind:value={settings.context_char_limit}
						min={250}
						max={20000}
						unit={chars}
					/>
				</AdminSettingSection>

				<AdminSettingSection title={t('sections.history.title')}>
					<AdminSettingRow
						label={t('historySearchEnabled.label')}
						description={t('historySearchEnabled.description')}
						let:labelId
					>
						<Switch bind:state={settings.history_search_enabled} ariaLabelledbyId={labelId} />
					</AdminSettingRow>
				</AdminSettingSection>
			</div>

			{#if view === 'dreaming'}
				<Dreaming bind:settings />
			{/if}
		{/if}
	</div>

	{#if settings}
		<div class="flex justify-end pt-6 text-sm font-normal">
			<AdminSettingSaveButton {settings} {savedConfig} {labels} disabled={saving} />
		</div>
	{/if}
</form>

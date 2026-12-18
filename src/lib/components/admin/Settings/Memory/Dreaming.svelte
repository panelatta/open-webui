<script lang="ts">
	import { getContext, onMount } from 'svelte';
	import { toast } from 'svelte-sonner';

	import { dreamRequest } from '$lib/apis/memories';
	import ConfirmDialog from '$lib/components/common/ConfirmDialog.svelte';
	import Modal from '$lib/components/common/Modal.svelte';
	import SettingsSelect from '$lib/components/common/SettingsSelect.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import Switch from '$lib/components/common/Switch.svelte';
	import ChevronRight from '$lib/components/icons/ChevronRight.svelte';
	import XMark from '$lib/components/icons/XMark.svelte';
	import AdminSettingRow from '../AdminSettingRow.svelte';
	import AdminSettingSection from '../AdminSettingSection.svelte';
	import NumberRow from './NumberRow.svelte';

	export let settings: Record<string, any>;

	const i18n = getContext<any>('i18n');
	const inputClass =
		'h-7 rounded-lg border border-base-100/50 bg-base-50/40 px-2 text-xs text-base-700 outline-hidden transition-colors placeholder:text-base-400 focus:border-blue-400 dark:border-base-0/[0.04] dark:bg-base-0/[0.03] dark:text-base-300 dark:placeholder:text-base-600 dark:focus:border-blue-500';
	const primaryButton =
		'flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-lg bg-base-900 px-2.5 text-xs font-normal text-base-0 transition hover:bg-base-1000 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-base-100 dark:text-base-900 dark:hover:bg-base-0';
	const quietButton =
		'flex h-7 shrink-0 items-center justify-center rounded-lg border border-base-100/70 px-2.5 text-xs text-base-600 transition hover:bg-base-50 hover:text-base-900 disabled:cursor-not-allowed disabled:opacity-40 dark:border-base-0/[0.06] dark:text-base-400 dark:hover:bg-base-0/[0.04] dark:hover:text-base-0';
	const card = 'rounded-xl border border-base-100/70 dark:border-base-0/[0.06]';
	const muted = 'text-[0.6875rem] text-base-400 dark:text-base-600';
	const planFields = [
		['conversations_in_scope', 'plan.conversations'],
		['already_digested', 'plan.digested'],
		['pending_digest', 'plan.pending'],
		['estimated_digest_calls', 'plan.calls']
	];

	const request = (path: string, method = 'GET', body?: object) =>
		dreamRequest(localStorage.token, path, method, body);

	let status: any = null;
	let proposals: any[] = [];
	let archives: any[] = [];
	let scope = 'global';
	let task = 'profile';
	let days: number | null | undefined;
	let active = false;
	let busy = false;
	let polling = false;
	let error = '';
	let review: any = null;
	let showReview = false;
	let confirm = false;
	let pending: { action: string; name: string } | null = null;
	let plannedDays: number | null | undefined;
	let listedFor: string | undefined;

	$: t = (key: string, options?: Record<string, any>) =>
		$i18n.t(`settings.admin.memory.dreaming.${key}`, options);
	$: validDays = days == null || (Number.isInteger(days) && days >= 1);
	$: plan = task === 'profile' && plannedDays === days ? status?.plans?.[scope] : null;
	$: if (active && validDays && days !== plannedDays) refresh(days);
	$: running = status?.running;
	// The global scope first, private scopes after it by name.
	$: scopes = ['global', ...(status?.scopes ?? []).filter((name: string) => name !== 'global')];
	$: scheduleScopes = [...new Set([...scopes, ...(settings.schedule_scopes ?? [])])];
	$: scopeName = (name: string) => (name === 'global' ? t('scopeGlobal') : name);
	$: kindName = (item: any) =>
		t(`kind.${item.kind === 'profile' ? 'profile' : item.memory_type === 'user' ? 'user' : 'context'}`);
	$: commandName = (command: string) =>
		t(`command.${['profile', 'consolidate', 'apply', 'rollback'].includes(command) ? command : 'profile'}`);
	$: summaryOf = (item: any) =>
		item.kind === 'profile'
			? t('summaryProfile', {
					sections: item.summary?.sections ?? 0,
					facts: item.summary?.facts ?? 0,
					chats: item.summary?.chats ?? 0
				})
			: t('summaryConsolidate', {
					before: item.summary?.memories_before ?? 0,
					after: item.summary?.memories_after ?? 0
				});

	$: date = (value: number) =>
		new Date(value * 1000).toLocaleString($i18n.language || undefined, {
			dateStyle: 'medium',
			timeStyle: 'short'
		});

	async function refresh(filter = days, force = false) {
		if (polling || !active) return;
		polling = true;
		try {
			const next = await request(`status${filter ? `?since_days=${filter}` : ''}`);
			if (!active) return;
			status = next;
			plannedDays = filter;
			if (!next.scopes?.includes(scope)) scope = 'global';
			const listKey = `${next.last?.id ?? ''}:${!!next.running}`;
			if (force || listedFor !== listKey) {
				[proposals, archives] = await Promise.all([request('proposals'), request('archives')]);
				listedFor = listKey;
			}
			error = '';
		} catch (err) {
			error = `${err}`;
		} finally {
			polling = false;
		}
	}

	onMount(() => {
		active = true;
		refresh();
		const timer = setInterval(() => {
			if (validDays) refresh();
		}, 3000);
		return () => {
			active = false;
			clearInterval(timer);
		};
	});

	async function act(path: string, method = 'POST', body?: object) {
		if (busy) return;
		busy = true;
		try {
			await request(path, method, body);
			showReview = false;
			listedFor = undefined;
			await refresh(days, true);
		} catch (err) {
			toast.error(`${err}`);
		} finally {
			busy = false;
		}
	}

	async function inspect(name: string) {
		try {
			review = await request(`proposals/${encodeURIComponent(name)}`);
			showReview = true;
		} catch (err) {
			toast.error(`${err}`);
		}
	}

	function ask(action: string, name: string) {
		pending = { action, name };
		confirm = true;
	}

	function confirmed() {
		if (!pending) return;
		const { action, name } = pending;
		const path = encodeURIComponent(name);
		if (action === 'discard') act(`proposals/${path}`, 'DELETE');
		else act(`${action === 'apply' ? 'proposals' : 'archives'}/${path}/${action}`);
	}

	function run() {
		act('run', 'POST', {
			scope,
			command: task === 'profile' ? 'profile' : 'consolidate',
			...(task === 'profile' ? {} : { memory_type: task }),
			...(days ? { since_days: days } : {})
		});
	}

	function toggleScheduleScope(name: string) {
		const selected: string[] = settings.schedule_scopes ?? [];
		if (!selected.includes(name)) settings.schedule_scopes = [...selected, name];
		else if (selected.length > 1) settings.schedule_scopes = selected.filter((entry) => entry !== name);
	}
</script>

<p class="mb-4 text-xs leading-relaxed text-base-500 dark:text-base-400">{t('intro')}</p>

<AdminSettingSection title={t('sections.run')} first>
	{#if running?.external}
		<div class="{card} px-3 py-2.5 text-xs text-base-600 dark:text-base-400">{t('external')}</div>
	{:else if running}
		<div class="{card} p-3">
			<div class="flex items-center justify-between gap-3">
				<div class="flex min-w-0 items-center gap-2 text-xs text-base-800 dark:text-base-200">
					<Spinner className="size-3.5 shrink-0" />
					<span class="truncate">{commandName(running.command)} · {scopeName(running.scope)}</span>
					<span class="shrink-0 {muted}">{t('startedAt', { time: date(running.started_at) })}</span>
				</div>
				<button type="button" class={quietButton} disabled={busy} on:click={() => act('stop')}>
					{t('stop')}
				</button>
			</div>
			{#if running.lines?.length}
				<pre
					class="mt-2.5 max-h-40 overflow-auto whitespace-pre-wrap rounded-lg bg-base-50/70 px-2.5 py-2 font-mono text-[0.6875rem] leading-relaxed text-base-500 dark:bg-base-0/[0.03] dark:text-base-400">{running.lines.join(
						'\n'
					)}</pre>
			{/if}
		</div>
	{:else}
		<div class="flex flex-wrap items-end gap-x-3 gap-y-2">
			<div>
				<div class="mb-1 {muted}">{t('scope')}</div>
				<SettingsSelect bind:value={scope} ariaLabel={t('scope')}>
					{#each scopes as name}<option value={name}>{scopeName(name)}</option>{/each}
				</SettingsSelect>
			</div>
			<div>
				<div class="mb-1 {muted}">{t('task')}</div>
				<SettingsSelect bind:value={task} ariaLabel={t('task')}>
					{#each ['profile', 'context', 'user'] as name}
						<option value={name}>{t(`task.${name}`)}</option>
					{/each}
				</SettingsSelect>
			</div>
			<div>
				<div class="mb-1 {muted}">{t('days.label')}</div>
				<div class="flex items-center gap-1.5">
					<input
						type="number"
						min="1"
						step="1"
						bind:value={days}
						placeholder={t('days.placeholder')}
						aria-label={t('days.label')}
						class="{inputClass} w-16 text-right tabular-nums"
					/>
					<span class={muted}>{t('days.unit')}</span>
				</div>
			</div>
			<button
				type="button"
				class="{primaryButton} ms-auto"
				disabled={!status || busy || !validDays || !!error}
				on:click={run}
			>
				{t('run')}
			</button>
		</div>

		{#if !status && !error}
			<div class="flex justify-center py-3"><Spinner className="size-4" /></div>
		{:else if plan}
			<dl class="grid grid-cols-2 gap-2 sm:grid-cols-4">
				{#each planFields as [field, key]}
					<div class="rounded-xl bg-base-50/70 px-3 py-2 dark:bg-base-0/[0.03]">
						<dd class="text-sm tabular-nums text-base-900 dark:text-base-100">
							{(plan[field] ?? 0).toLocaleString()}
						</dd>
						<dt class={muted}>{t(key)}</dt>
					</div>
				{/each}
			</dl>
		{/if}
	{/if}

	{#if error}
		<p role="alert" class="text-xs text-red-500 dark:text-red-400">{error}</p>
	{/if}

	{#if status?.last && !running}
		{@const failed = !!status.last.exit_code}
		<details class="group/last text-xs">
			<summary
				class="flex cursor-pointer list-none items-center gap-2 text-base-500 dark:text-base-400 [&::-webkit-details-marker]:hidden"
			>
				<span class="size-1.5 shrink-0 rounded-full {failed ? 'bg-red-500' : 'bg-emerald-500'}"></span>
				<span class="truncate">
					{t(failed ? 'last.failed' : 'last.ok')} · {commandName(status.last.command)} · {scopeName(
						status.last.scope
					)} · {date(status.last.finished_at)}
				</span>
				<span class="shrink-0 {muted} group-open/last:hidden">{t('showLog')}</span>
			</summary>
			<pre
				class="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded-lg bg-base-50/70 px-2.5 py-2 font-mono text-[0.6875rem] leading-relaxed text-base-500 dark:bg-base-0/[0.03] dark:text-base-400">{(
					status.last.lines ?? []
				).join('\n')}</pre>
		</details>
	{/if}
</AdminSettingSection>

<AdminSettingSection title={t('sections.proposals')}>
	{#each proposals as item (item.name)}
		<button
			type="button"
			class="{card} flex w-full items-center justify-between gap-3 px-3 py-2 text-left transition hover:bg-base-50/70 dark:hover:bg-base-0/[0.03]"
			on:click={() => inspect(item.name)}
		>
			<div class="min-w-0">
				<div class="flex items-center gap-2 text-xs text-base-800 dark:text-base-200">
					<span class="truncate">{kindName(item)} · {scopeName(item.scope)}</span>
					{#if item.stale}
						<span
							class="shrink-0 rounded-full bg-base-100 px-1.5 py-px text-[0.625rem] text-base-500 dark:bg-base-0/[0.06] dark:text-base-400"
						>
							{t('stale')}
						</span>
					{/if}
				</div>
				<div class="mt-0.5 truncate {muted}">{date(item.created_at)} · {summaryOf(item)}</div>
			</div>
			<ChevronRight className="size-3 shrink-0 text-base-400" />
		</button>
	{:else}
		{#if status}<p class={muted}>{t('proposalsEmpty')}</p>{/if}
	{/each}
</AdminSettingSection>

<AdminSettingSection title={t('sections.archives')}>
	{#each archives as item (item.name)}
		<div class="{card} flex items-center justify-between gap-3 px-3 py-2">
			<div class="min-w-0">
				<div class="truncate text-xs text-base-800 dark:text-base-200">
					{kindName(item)} · {scopeName(item.scope)}
				</div>
				<div class="mt-0.5 truncate {muted}">
					{date(item.archived_at)} · {item.rows ? t('archiveRows', { count: item.rows }) : t('archiveNone')}
				</div>
			</div>
			<button
				type="button"
				class={quietButton}
				disabled={busy || !!running}
				on:click={() => ask('rollback', item.name)}
			>
				{t('rollback')}
			</button>
		</div>
	{:else}
		{#if status}<p class={muted}>{t('archivesEmpty')}</p>{/if}
	{/each}
</AdminSettingSection>

<AdminSettingSection title={t('sections.schedule')}>
	<AdminSettingRow
		label={t('schedule.enable.label')}
		description={t('schedule.enable.description')}
		let:labelId
	>
		<Switch bind:state={settings.schedule_enable} ariaLabelledbyId={labelId} />
	</AdminSettingRow>

	{#if settings.schedule_enable}
		<AdminSettingRow label={t('schedule.time.label')} let:labelId>
			<div class="flex items-center gap-1.5">
				<input
					id={`${labelId}-control`}
					type="time"
					required
					bind:value={settings.schedule_time}
					class="{inputClass} tabular-nums"
				/>
				<input
					type="text"
					required
					autocomplete="off"
					spellcheck="false"
					aria-label={t('schedule.timezone.label')}
					bind:value={settings.schedule_timezone}
					class="{inputClass} w-36"
				/>
			</div>
		</AdminSettingRow>

		<AdminSettingRow label={t('schedule.scopes.label')}>
			<div class="flex flex-wrap justify-end gap-1.5">
				{#each scheduleScopes as name}
					{@const selected = (settings.schedule_scopes ?? []).includes(name)}
					<button
						type="button"
						aria-pressed={selected}
						class="h-6 rounded-full border px-2.5 text-xs transition-colors {selected
							? 'border-base-900 bg-base-900 text-base-0 dark:border-base-100 dark:bg-base-100 dark:text-base-900'
							: 'border-base-100/70 text-base-500 hover:text-base-900 dark:border-base-0/[0.06] dark:text-base-400 dark:hover:text-base-0'}"
						on:click={() => toggleScheduleScope(name)}
					>
						{scopeName(name)}
					</button>
				{/each}
			</div>
		</AdminSettingRow>

		<AdminSettingRow
			label={t('schedule.consolidate.label')}
			description={t('schedule.consolidate.description')}
			let:labelId
		>
			<Switch bind:state={settings.schedule_consolidate} ariaLabelledbyId={labelId} />
		</AdminSettingRow>

		<AdminSettingRow
			label={t('schedule.autoApply.label')}
			description={t('schedule.autoApply.description')}
			let:labelId
		>
			<Switch bind:state={settings.schedule_auto_apply} ariaLabelledbyId={labelId} />
		</AdminSettingRow>

		<AdminSettingRow
			label={t('schedule.user.label')}
			description={t('schedule.user.description')}
			let:labelId
		>
			<input
				id={`${labelId}-control`}
				type="text"
				autocomplete="off"
				spellcheck="false"
				bind:value={settings.schedule_user_id}
				class="{inputClass} w-56"
			/>
		</AdminSettingRow>

		<!-- Fork: the daily run can also keep the profile of every other account that has memory on. -->
		<AdminSettingRow
			label={t('schedule.allUsers.label')}
			description={t('schedule.allUsers.description')}
			let:labelId
		>
			<Switch bind:state={settings.schedule_all_users} ariaLabelledbyId={labelId} />
		</AdminSettingRow>

		{#if settings.schedule_all_users}
			<NumberRow
				label={t('schedule.userMaxCalls.label')}
				description={t('schedule.userMaxCalls.description')}
				bind:value={settings.schedule_user_max_calls}
				min={1}
				max={50}
			/>
		{/if}

		{#if status?.next_scheduled_at}
			<p class={muted}>{t('schedule.next', { time: date(status.next_scheduled_at) })}</p>
		{/if}

		{#if settings.schedule_all_users && status?.schedule_accounts}
			{@const accounts = status.schedule_accounts}
			<p class={muted}>
				{t('schedule.accounts', {
					date: accounts.date,
					ok: accounts.ok,
					failed: accounts.accounts - accounts.ok,
					chats: accounts.chats,
					calls: accounts.calls
				})}
			</p>
		{/if}
	{/if}
</AdminSettingSection>

<AdminSettingSection title={t('sections.models')}>
	{#each [['dream_digest_model', 'digest', true], ['dream_model', 'fold', true], ['dream_fallback_model', 'fallback', false]] as [field, key, required]}
		<AdminSettingRow
			label={t(`models.${key}.label`)}
			description={t(`models.${key}.description`)}
			let:labelId
		>
			<input
				id={`${labelId}-control`}
				type="text"
				autocomplete="off"
				spellcheck="false"
				{required}
				bind:value={settings[field]}
				class="{inputClass} w-56"
			/>
		</AdminSettingRow>
	{/each}
	<NumberRow
		label={t('models.profileChars.label')}
		description={t('models.profileChars.description')}
		bind:value={settings.dream_profile_chars}
		min={2000}
		max={30000}
		unit={$i18n.t('settings.admin.memory.units.chars')}
	/>
	<AdminSettingRow
		label={t('models.noSensitive.label')}
		description={t('models.noSensitive.description')}
		let:labelId
	>
		<Switch bind:state={settings.dream_no_sensitive} ariaLabelledbyId={labelId} />
	</AdminSettingRow>
</AdminSettingSection>

<Modal bind:show={showReview} size="lg" ariaLabel={t('review')}>
	{#if review}
		<div class="flex max-h-[82vh] flex-col text-sm dark:text-base-200">
			<div class="flex items-start justify-between gap-4 px-5 pb-3 pt-4">
				<div class="min-w-0">
					<div class="flex items-center gap-2">
						<h3 class="truncate text-sm font-medium text-base-900 dark:text-base-0">
							{kindName(review)} · {scopeName(review.scope)}
						</h3>
						{#if review.stale}
							<span
								class="shrink-0 rounded-full bg-base-100 px-1.5 py-px text-[0.625rem] text-base-500 dark:bg-base-0/[0.06] dark:text-base-400"
							>
								{t('stale')}
							</span>
						{/if}
					</div>
					<p class="mt-0.5 truncate {muted}">
						{date(review.created_at)} · {summaryOf(review)} · {[review.digest_model, review.model]
							.filter((name, index, all) => name && all.indexOf(name) === index)
							.join(' → ')}
					</p>
				</div>
				<button
					type="button"
					aria-label={t('close')}
					class="rounded-lg py-1 text-base-500 transition hover:text-base-700 dark:text-base-400 dark:hover:text-base-200"
					on:click={() => (showReview = false)}
				>
					<XMark className="size-4" />
				</button>
			</div>

			<div class="min-h-0 flex-1 space-y-2.5 overflow-y-auto px-5 pb-1 scrollbar-hover">
				{#if review.stale}
					<p class="rounded-xl bg-base-50/70 px-3 py-2 text-xs text-base-500 dark:bg-base-0/[0.03] dark:text-base-400">
						{t('staleHint')}
					</p>
				{/if}

				{#each review.sections ?? [] as section}
					<section class="{card} px-3.5 py-3">
						<div class="mb-1.5 flex items-baseline justify-between gap-3">
							<h4 class="text-xs font-medium text-base-900 dark:text-base-100">{section.title}</h4>
							<span class="shrink-0 tabular-nums {muted}">
								{t('chars', { count: (section.content ?? '').length })}
							</span>
						</div>
						<p class="whitespace-pre-wrap text-xs leading-relaxed text-base-600 dark:text-base-400">
							{section.content}
						</p>
					</section>
				{/each}

				{#each review.groups ?? [] as group}
					<section class="{card} px-3.5 py-3">
						<div class="mb-1.5 {muted}">{t('original')}</div>
						<div class="space-y-1.5">
							{#each group.sources as source}
								<p
									class="whitespace-pre-wrap border-s-2 border-base-100 ps-2.5 text-xs leading-relaxed text-base-500 dark:border-base-0/[0.08] dark:text-base-400"
								>
									{source.content ?? t('missing')}
								</p>
							{/each}
						</div>
						<div class="mb-1.5 mt-3 {muted}">
							{t(group.sources.length > 1 ? 'proposed' : 'rewritten')}
						</div>
						<p
							class="whitespace-pre-wrap border-s-2 border-base-900 ps-2.5 text-xs leading-relaxed text-base-900 dark:border-base-100 dark:text-base-100"
						>
							{group.content}
						</p>
					</section>
				{/each}
			</div>

			<div class="flex items-center justify-end gap-2 px-5 py-3.5">
				<button
					type="button"
					class={quietButton}
					disabled={busy || !!running}
					on:click={() => ask('discard', review.name)}
				>
					{t('discard')}
				</button>
				<button
					type="button"
					class={primaryButton}
					disabled={busy || !!running || review.stale}
					on:click={() => ask('apply', review.name)}
				>
					{t('apply')}
				</button>
			</div>
		</div>
	{/if}
</Modal>

<ConfirmDialog
	bind:show={confirm}
	title={pending ? t(pending.action) : ''}
	message={pending ? t(`${pending.action}Confirm`) : ''}
	onConfirm={confirmed}
/>

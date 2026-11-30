<script lang="ts">
	import { getContext, onMount } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { dreamRequest } from '$lib/apis/memories';
	import Modal from '$lib/components/common/Modal.svelte';
	import ConfirmDialog from '$lib/components/common/ConfirmDialog.svelte';
	import AccessButton from '$lib/components/common/AccessButton.svelte';
	import Spinner from '$lib/components/common/Spinner.svelte';
	import Switch from '$lib/components/common/Switch.svelte';
	import AdminSettingRow from '../AdminSettingRow.svelte';
	import AdminSettingSection from '../AdminSettingSection.svelte';

	export let settings: Record<string, any>;
	const i18n = getContext<any>('i18n');
	$: t = (key: string) => $i18n.t(`settings.admin.memory.dreaming.${key}`);
	const inputClass = 'rounded-lg bg-base-50 px-2 py-1 text-xs dark:bg-base-850';
	const button = 'rounded-lg bg-base-100 px-2 py-1 text-xs disabled:opacity-50 dark:bg-base-800';
	const request = (path: string, method = 'GET', body?: object) => dreamRequest(localStorage.token, path, method, body);
	let status: any = null;
	let proposals: any[] = [], archives: any[] = [];
	let scope = 'global', command = 'profile', days: number | undefined;
	let active = false, busy = false, polling = false, error = '';
	let review: any = null, showReview = false, confirm = false;
	let pending: { action: string; name: string } | null = null;
	let plannedDays: number | undefined;
	let listedFor: string | undefined;
	$: validDays = days == null || (Number.isInteger(days) && days >= 1);
	$: plan = plannedDays === days && status?.plans?.[scope];
	$: if (active && validDays && days !== plannedDays) refresh(days);

	async function refresh(filter = days, force = false) {
		if (polling || !active) return;
		polling = true;
		try {
			const next = await request(`status${filter ? `?since_days=${filter}` : ''}`);
			if (!active) return;
			status = next;
			plannedDays = filter;
			const listKey = `${next.last?.id ?? ''}:${!!next.running}`;
			if (force || listedFor !== listKey) {
				[proposals, archives] = await Promise.all([request('proposals'), request('archives')]);
				listedFor = listKey;
			}
			error = '';
		} catch (err) {
			error = String(err);
		} finally {
			polling = false;
		}
	}
	onMount(() => {
		active = true;
		refresh();
		const timer = setInterval(() => { if (validDays) refresh(); }, 3000);
		return () => { active = false; clearInterval(timer); };
	});

	async function act(path: string, method = 'POST', body?: object) {
		if (busy) return;
		busy = true;
		try {
			await request(path, method, body);
			showReview = false;
			listedFor = undefined;
			await refresh(days, true);
		} catch (err) { toast.error(String(err)); }
		finally { busy = false; }
	}
	async function inspect(name: string) {
		try {
			review = await request(`proposals/${encodeURIComponent(name)}`);
			showReview = true;
		} catch (err) { toast.error(String(err)); }
	}
	function ask(action: string, name: string) {
		pending = {action, name};
		confirm = true;
	}
	function confirmed() {
		if (!pending) return;
		const { action, name } = pending;
		const path = encodeURIComponent(name);
		if (action === 'discard') act(`proposals/${path}`, 'DELETE');
		else act(`${action === 'apply' ? 'proposals' : 'archives'}/${path}/${action}`);
	}
	const date = (value: number) => new Date(value * 1000).toLocaleString();
</script>

<h3 class="mt-6 text-sm font-medium">{t('title')}</h3>
<AdminSettingSection title={t('models')}>
	{#each ['dream_model', 'dream_digest_model', 'dream_fallback_model'] as field}
		<label>{t(field)} <input class={inputClass} required={field !== 'dream_fallback_model'} bind:value={settings[field]} /></label>
	{/each}
	<label>{t('dream_profile_chars')} <input class={inputClass} type="number" min="2000" max="30000" required bind:value={settings.dream_profile_chars} /></label>
	<AdminSettingRow label={t('dream_no_sensitive')} let:labelId>
		<Switch bind:state={settings.dream_no_sensitive} ariaLabelledbyId={labelId} />
	</AdminSettingRow>
</AdminSettingSection>
<AdminSettingSection title={t('schedule')}>
	{#each ['schedule_enable', 'schedule_consolidate', 'schedule_auto_apply'] as field}
		<AdminSettingRow label={t(field)} let:labelId><Switch bind:state={settings[field]} ariaLabelledbyId={labelId} /></AdminSettingRow>
	{/each}
	<label>{t('schedule_time')} <input class={inputClass} type="time" required bind:value={settings.schedule_time} /></label>
	{#each ['schedule_timezone', 'schedule_user_id'] as field}
		<label>{t(field)} <input class={inputClass} required={field === 'schedule_timezone'} bind:value={settings[field]} /></label>
	{/each}
	<label>{t('schedule_scopes')}
		<select multiple required class={inputClass} bind:value={settings.schedule_scopes}>
			{#each [...new Set([...(status?.scopes ?? []), ...settings.schedule_scopes])] as name}<option value={name}>{name}</option>{/each}
		</select>
	</label>
	{#if status?.next_scheduled_at}<div>{t('next')}: {date(status.next_scheduled_at)}</div>{/if}
</AdminSettingSection>
<AdminSettingSection title={t('runNow')}>
	<label>{t('scope')} <select class={inputClass} bind:value={scope}>
		{#each status?.scopes ?? ['global'] as name}<option value={name}>{name}</option>{/each}
	</select></label>
	<label>{t('command')} <select class={inputClass} bind:value={command}>
		{#each ['profile', 'context', 'user'] as kind}<option value={kind}>{t(kind)}</option>{/each}
	</select></label>
	<label>{t('days')} <input class={inputClass} type="number" min="1" bind:value={days} /></label>
	{#if error}<p role="alert">{error}</p>{/if}
	{#if !status && !error}<Spinner className="size-4" />{/if}
	{#if plan}
		<dl class="grid grid-cols-2 gap-1 text-xs">
			{#each ['conversations_in_scope', 'already_digested', 'pending_digest', 'estimated_digest_calls'] as field}
				<dt>{t(field)}</dt><dd>{plan[field]}</dd>
			{/each}
		</dl>
	{/if}
	{#if status?.running}
		{#if status.running.external}<p>{t('external')}</p>
		{:else}
			<p>{t('running')}: {t(status.running.command)} · {status.running.scope} · {date(status.running.started_at)}</p>
			<pre class="max-h-48 overflow-auto whitespace-pre-wrap text-xs">{status.running.lines.join('\n')}</pre>
			<button type="button" class={button} disabled={busy} on:click={() => act('stop')}>{t('stop')}</button>
		{/if}
	{:else}
		<button type="button" class={button} disabled={!plan || busy || !validDays || !!error}
			on:click={() => act('run', 'POST', {scope, since_days: days, command: command === 'profile' ? command : 'consolidate',
				...(command === 'profile' ? {} : {memory_type: command})})}>{t('runNow')}</button>
	{/if}
	{#if status?.last}
		<p>{t('last')}: {t(status.last.command)} · {status.last.scope} · {date(status.last.finished_at)} · {t('exit')}: {status.last.exit_code}</p>
		{#if status.last.exit_code}<pre class="max-h-48 overflow-auto whitespace-pre-wrap text-xs">{status.last.lines.join('\n')}</pre>{/if}
	{/if}
</AdminSettingSection>
<AdminSettingSection title={t('proposals')}>
	{#each proposals as item}
		<div>{item.name} {item.stale ? t('stale') : ''}
			<button type="button" class={button} on:click={() => inspect(item.name)}>{t('review')}</button>
		</div>
	{:else}{#if status}<p>{t('empty')}</p>{/if}{/each}
</AdminSettingSection>
<AdminSettingSection title={t('archives')}>
	{#each archives as item}
		<div>{item.name} · {t('rows')}: {item.rows}
			<AccessButton disabled={busy || !!status?.running} label={t('rollback')} on:click={() => ask('rollback', item.name)} />
		</div>
	{:else}{#if status}<p>{t('empty')}</p>{/if}{/each}
</AdminSettingSection>
<Modal bind:show={showReview} ariaLabel={t('review')}>
	{#if review}
		<div class="max-h-[75vh] space-y-3 overflow-y-auto p-4 text-sm">
			<h3>{review.name}</h3>
			<p>{review.model} {review.digest_model ?? ''} · {date(review.created_at)}</p>
			{#if review.stale}<p>{t('stale')}</p>{/if}
			{#each Object.entries(review.summary) as [key, count]}<span>{t(key)}: {count} </span>{/each}
			{#each review.sections ?? [] as section}<section><h4 class="font-medium">{section.title}</h4><p class="whitespace-pre-wrap">{section.content}</p></section>{/each}
			{#each review.groups ?? [] as group}
				<section><h4>{t('original')}</h4>
					{#each group.sources as source}<p class="whitespace-pre-wrap">{source.content ?? t('missing')}</p>{/each}
					<h4>{t('proposed')}</h4><p class="whitespace-pre-wrap">{group.content}</p>
				</section>
			{/each}
			<AccessButton disabled={busy || !!status?.running || review.stale} label={t('apply')} on:click={() => ask('apply', review.name)} />
			<button type="button" class={button} disabled={busy || !!status?.running} on:click={() => ask('discard', review.name)}>{t('discard')}</button>
			<button type="button" class={button} on:click={() => showReview = false}>{t('close')}</button>
		</div>
	{/if}
</Modal>
<ConfirmDialog bind:show={confirm} title={pending ? t(pending.action) : ''}
	message={pending ? t(`${pending.action}Confirm`) : ''} onConfirm={confirmed} />

<script lang="ts">
	import UserSettingRow from '../UserSettingRow.svelte';
	import UserSettingSection from '../UserSettingSection.svelte';
	import { onMount, getContext } from 'svelte';
	import { mfaRequest } from '$lib/apis/auths/mfa';
	import type { MfaManagementFlow } from '$lib/components/auth/MfaManagement.svelte';
	const i18n: any = getContext('i18n');
	const showMfaManagement = getContext<(flow: MfaManagementFlow) => void>('showMfaManagement');
	// `optional`: this account may turn its own authenticator on or off (fork).
	let status: {
		enabled: boolean;
		required: boolean;
		available?: boolean;
		optional?: boolean;
		recovery_codes_remaining: number;
	} | null = null;
	let code = '';
	let recovery = false;
	let busy = false;
	let error = '';
	let reauthenticate = false;
	let show = false;
	const actionButtonClass =
		'text-xs text-base-500 transition-colors hover:text-base-700 disabled:opacity-40 dark:text-base-500 dark:hover:text-base-200';
	onMount(async () => {
		try {
			status = await mfaRequest('status', undefined, localStorage.token);
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		}
	});
	const signIn = () => {
		localStorage.removeItem('token');
		window.location.href = '/auth?state=logout&form=signin';
	};
	const fail = (e: unknown) => {
		reauthenticate = e instanceof Error && e.message === 'reauthentication_required';
		error = reauthenticate
			? $i18n.t('Sign in again before changing your authenticator settings.')
			: e instanceof Error
				? e.message
				: String(e);
	};
	// Setting one up by choice: the same enrollment screens as at sign-in, then sign in again.
	const setUp = async () => {
		if (busy) return;
		busy = true;
		error = '';
		try {
			showMfaManagement({ challenge: await mfaRequest('enable', {}, localStorage.token) });
		} catch (e) {
			fail(e);
		} finally {
			busy = false;
		}
	};
	const turnOff = async () => {
		if (busy || !code) return;
		busy = true;
		error = '';
		try {
			await mfaRequest('disable', { code, recovery }, localStorage.token);
			code = '';
			signIn();
		} catch (e) {
			fail(e);
		} finally {
			busy = false;
		}
	};
	const manage = async (replace: boolean) => {
		if (busy) return;
		if (!replace) {
			showMfaManagement({ code, recovery, token: localStorage.token });
			code = '';
			return;
		}
		busy = true;
		error = '';
		try {
			const response = await mfaRequest('replace', { code, recovery }, localStorage.token);
			code = '';
			showMfaManagement({ challenge: response });
		} catch (e) {
			fail(e);
		} finally {
			busy = false;
		}
	};
</script>

{#if status?.required || status?.optional || error}
	<UserSettingSection title={$i18n.t('Multi-factor authentication')}>
		<div class="space-y-2.5 text-xs">
			{#if status}
				<UserSettingRow let:labelId>
					<span slot="label"
						>{status.enabled
							? $i18n.t('Authenticator configured')
							: $i18n.t('Authenticator not configured')}</span
					>
					{#if (status.required || status.optional) && status.enabled}<button
							id={`${labelId}-control`}
							type="button"
							class={actionButtonClass}
							on:click={() => {
								show = !show;
							}}>{show ? $i18n.t('Hide') : $i18n.t('Manage')}</button
						>{:else if status.optional && !status.enabled}<button
							id={`${labelId}-control`}
							type="button"
							class={actionButtonClass}
							disabled={busy}
							on:click={setUp}>{$i18n.t('Set up')}</button
						>{/if}
				</UserSettingRow>
				<p class="text-[0.6875rem] text-base-400 dark:text-base-600">
					{status.enabled
						? $i18n.t('{{COUNT}} recovery codes remaining', {
								COUNT: status.recovery_codes_remaining
							})
						: status.optional
							? $i18n.t(
									'Optional. Once it is set up, signing in with your password also asks for a code.'
								)
							: $i18n.t('Managed by your administrator.')}
				</p>
				{#if show && (status.required || status.optional) && status.enabled}
					<div class="w-full sm:max-w-md space-y-2.5 py-1">
						<p class="text-[0.6875rem] leading-4 text-base-400 dark:text-base-500">
							{$i18n.t('Verify with a fresh code. Changes sign out all devices.')}
						</p>
						<label class="block text-base-600 dark:text-base-400"
							>{recovery ? $i18n.t('Recovery code') : $i18n.t('Authenticator code')}<input
								class="mt-1 h-7 w-full rounded-lg border border-base-100/50 bg-base-50/40 px-2 text-xs text-base-700 outline-hidden transition-colors focus:border-blue-400 dark:border-base-0/[0.04] dark:bg-base-0/[0.03] dark:text-base-300 dark:focus:border-blue-500"
								autocomplete="one-time-code"
								bind:value={code}
								maxlength={recovery ? 128 : 6}
								inputmode={recovery ? 'text' : 'numeric'}
							/></label
						>
						<label class="flex items-center gap-2 text-[0.6875rem] text-base-500"
							><input
								class="size-3 rounded-sm"
								type="checkbox"
								bind:checked={recovery}
								on:change={() => {
									code = '';
								}}
							/>{$i18n.t('Use a recovery code')}</label
						>
						<div class="flex flex-wrap gap-4">
							<button
								type="button"
								class={actionButtonClass}
								disabled={busy || !code}
								on:click={() => manage(true)}>{$i18n.t('Replace authenticator')}</button
							><button
								type="button"
								class={actionButtonClass}
								disabled={busy || !code}
								on:click={() => manage(false)}>{$i18n.t('Generate recovery codes')}</button
							>{#if status.optional}<button
									type="button"
									class={actionButtonClass}
									disabled={busy || !code}
									on:click={turnOff}>{$i18n.t('Turn off authenticator')}</button
								>{/if}
						</div>
					</div>
				{/if}
			{/if}
			{#if error}<p role="alert" class="text-[0.6875rem] text-red-500">{error}</p>{/if}
			{#if reauthenticate}<button type="button" class={actionButtonClass} on:click={signIn}
					>{$i18n.t('Sign in again')}</button
				>{/if}
		</div>
	</UserSettingSection>
{/if}

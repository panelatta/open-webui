<script lang="ts">
	import type { Writable } from 'svelte/store';
	import type { i18n as i18nType } from 'i18next';
	import { getContext, onMount } from 'svelte';
	import { models, config, user } from '$lib/stores';

	import { toast } from 'svelte-sonner';
	import { goto } from '$app/navigation';
	import {
		createCollaborativeCopy,
		deleteSharedChatById,
		getChatById,
		getChatByShareId,
		shareChatById,
		getChatAccessGrants,
		updateChatAccessGrants
	} from '$lib/apis/chats';
	import { copyToClipboard } from '$lib/utils';

	import Modal from '../common/Modal.svelte';
	import Link from '../icons/Link.svelte';
	import XMark from '$lib/components/icons/XMark.svelte';
	import AccessControl from '$lib/components/workspace/common/AccessControl.svelte';

	export let chatId;

	let chat: any = null;
	let shareUrl = null;
	let shareMode: 'continue' | null = null;
	let accessGrants: any[] = [];
	const i18n = getContext<Writable<i18nType>>('i18n');

	// Fork: others reply in a copy of the conversation (made from what the page shows, without memory),
	// never in the conversation itself. A copy is marked in its meta.
	$: collaborative = chat?.meta?.collaborative === true;
	$: needsCopy = shareMode === 'continue' && !collaborative;
	let creatingCopy = false;
	// While a copy is being prepared, the list of people is a draft for the copy. What this chat is
	// shared with is kept aside and comes back, unsaved, when the mode is switched back.
	let ownGrants: any[] | null = null;

	const changeShareMode = async () => {
		if (chat?.meta?.collaborative === true) return saveAccessGrants();
		if (shareMode === 'continue') {
			ownGrants = accessGrants;
			accessGrants = [...accessGrants];
		} else if (ownGrants) {
			accessGrants = ownGrants;
			ownGrants = null;
		}
	};

	const createCopy = async () => {
		if (creatingCopy) return;
		creatingCopy = true;
		try {
			const copy = await createCollaborativeCopy(
				localStorage.token,
				chatId,
				accessGrants,
				$i18n.t('{{TITLE}} (shared copy)', { TITLE: chat?.title ?? '' })
			);
			toast.success($i18n.t('Shared copy created. Replies happen there.'));
			show = false;
			await goto(`/c/${copy.id}`);
		} catch (e) {
			toast.error(`${e}`);
		} finally {
			creatingCopy = false;
		}
	};

	const shareLocalChat = async () => {
		const _chat = chat;

		const sharedChat = await shareChatById(localStorage.token, chatId, shareMode);
		shareUrl = `${window.location.origin}/s/${sharedChat.share_id}`;
		console.log(shareUrl);
		chat = await getChatById(localStorage.token, chatId);

		return shareUrl;
	};

	const shareChat = async () => {
		const _chat = chat.chat;
		console.log('share', _chat);

		// LICENSE covers this Open WebUI Community wordmark.
		// Do not alter, remove, obscure, or replace it except as LICENSE permits:
		// https://docs.openwebui.com/license.
		toast.success($i18n.t('Redirecting you to Open WebUI Community'));
		const url = 'https://openwebui.com';
		// const url = 'http://localhost:5173';

		const tab = await window.open(`${url}/chats/upload`, '_blank');
		window.addEventListener(
			'message',
			(event) => {
				if (event.origin !== url) return;
				if (event.data === 'loaded') {
					tab.postMessage(
						JSON.stringify({
							chat: _chat,
							models: ($models ?? []).filter((m) => _chat.models.includes(m.id))
						}),
						'*'
					);
				}
			},
			false
		);
	};

	const loadAccessGrants = async () => {
		if (!chatId) return;
		try {
			accessGrants = (await getChatAccessGrants(localStorage.token, chatId)) ?? [];
			shareMode = chat?.share_id
				? ((await getChatByShareId(localStorage.token, chat.share_id))?.chat?.share_mode ?? null)
				: null;
		} catch (e) {
			console.error('Failed to load access grants', e);
			accessGrants = [];
		}
	};

	const saveAccessGrants = async () => {
		// Nothing is shared from this conversation while a copy is being prepared. Read from the values
		// themselves: this runs in the change event of the mode, before reactive statements have caught up.
		if (shareMode === 'continue' && chat?.meta?.collaborative !== true) return;
		try {
			if (!chat.share_id) {
				await shareLocalChat();
			}
			await updateChatAccessGrants(localStorage.token, chatId, accessGrants, shareMode);
			toast.success($i18n.t('Access updated'));
		} catch (e) {
			toast.error(`${e}`);
			await loadAccessGrants();
		}
	};

	export let show = false;

	const isDifferentChat = (_chat) => {
		if (!chat) {
			return true;
		}
		if (!_chat) {
			return false;
		}
		return chat.id !== _chat.id || chat.share_id !== _chat.share_id;
	};

	$: if (show) {
		(async () => {
			if (chatId) {
				const _chat = await getChatById(localStorage.token, chatId);
				if (isDifferentChat(_chat)) {
					chat = _chat;
				}
				await loadAccessGrants();
			} else {
				chat = null;
				accessGrants = [];
			}
			ownGrants = null;
		})();
	}
</script>

<Modal ariaLabel={$i18n.t('Share Chat')} bind:show size="md">
	<div>
		<div class=" flex justify-between dark:text-base-300 px-4 pt-3 pb-1">
			<div class=" text-sm font-medium self-center">{$i18n.t('Share Chat')}</div>
			<button
				class="self-center rounded-lg py-1 text-base-500 transition hover:text-base-700 dark:text-base-400 dark:hover:text-base-200 px-0"
				aria-label={$i18n.t('Close')}
				on:click={() => {
					show = false;
				}}
			>
				<XMark className={'size-4'} />
			</button>
		</div>

		{#if chat}
			<div class="px-5 pt-1 pb-5 w-full flex flex-col">
				<div class="text-xs dark:text-base-300">
					{#if chat.share_id}
						<a href="/s/{chat.share_id}" target="_blank"
							>{$i18n.t('You have shared this chat')}
							<span class=" underline">{$i18n.t('before')}</span>.</a
						>
						{$i18n.t('Click here to')}
						<button
							class="underline"
							on:click={async () => {
								const res = await deleteSharedChatById(localStorage.token, chatId);

								if (res) {
									chat = await getChatById(localStorage.token, chatId);
									await loadAccessGrants();
								}
							}}
							>{$i18n.t('delete this link')}
						</button>
						{$i18n.t('and create a new shared link.')}
					{:else}
						{$i18n.t('Your link is private until you choose who can view it.')}
					{/if}
				</div>

				<div class="mt-3">
					{#if needsCopy}
						<p class="mb-3 text-xs text-base-500">
							{$i18n.t(
								'Others reply in a copy of this chat, not in the chat itself. The copy holds what is visible here, and nobody’s memory is used in it. Choose who can reply, then create the copy; how this chat is shared does not change.'
							)}
						</p>
					{:else if shareMode === 'continue'}
						<p class="mb-3 text-xs text-base-500">
							{$i18n.t('People who can reply may get access to this chat’s machine and files.')}
							{$i18n.t('Nobody’s memory is used in this chat.')}
						</p>
					{/if}
					<AccessControl
						bind:accessGrants
						accessRoles={['read']}
						sharePublic={$user?.permissions?.sharing?.public_chats || $user?.role === 'admin'}
						shareOpen={$user?.permissions?.sharing?.open_chats || $user?.role === 'admin'}
						shareUsers={($user?.permissions?.access_grants?.allow_users ?? true) ||
							$user?.role === 'admin'}
						allowGroups={($user?.permissions?.access_grants?.allow_groups ?? true) ||
							$user?.role === 'admin'}
						onChange={saveAccessGrants}
					>
						{#if $config?.features?.enable_chat_collaboration || shareMode === 'continue'}
							<label class="flex w-full items-center justify-between mt-3 mb-1 text-xs">
								<span>{$i18n.t('Sharing mode')}</span>
								<select
									class="bg-transparent text-xs outline-none pr-5"
									bind:value={shareMode}
									on:change={changeShareMode}
								>
									<option value={null}>{$i18n.t('Clone only')}</option>
									<option value="continue">{$i18n.t('Allow replies')}</option>
								</select>
							</label>
						{/if}
					</AccessControl>
				</div>

				<div class="flex justify-end gap-1 mt-3">
					{#if needsCopy}
						<button
							class="flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-lg bg-base-900 px-2.5 text-xs font-normal text-base-0 transition hover:bg-base-1000 disabled:opacity-60 dark:bg-base-100 dark:text-base-900 dark:hover:bg-base-0"
							type="button"
							disabled={creatingCopy || accessGrants.length === 0}
							on:click={createCopy}
						>
							{$i18n.t('Create shared copy')}
						</button>
					{:else}
					{#if $config?.features.enable_community_sharing}
						<button
							class="flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-lg px-2.5 text-xs font-normal transition disabled:opacity-60 bg-base-100 hover:bg-base-200 text-base-800 dark:bg-base-850 dark:text-base-0 dark:hover:bg-base-800"
							type="button"
							on:click={() => {
								shareChat();
							}}
						>
							<!-- LICENSE covers this Open WebUI Community wordmark.
							Do not alter, remove, obscure, or replace it except as LICENSE permits:
							https://docs.openwebui.com/license. -->
							{$i18n.t('Share to Open WebUI Community')}
						</button>
					{/if}

					<button
						class="flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-lg bg-base-900 px-2.5 text-xs font-normal text-base-0 transition hover:bg-base-1000 disabled:opacity-60 dark:bg-base-100 dark:text-base-900 dark:hover:bg-base-0"
						type="button"
						id="copy-and-share-chat-button"
						on:click={async () => {
							const isSafari = /^((?!chrome|android).)*safari/i.test(navigator.userAgent);

							if (isSafari) {
								console.log('isSafari');

								const getUrlPromise = async () => {
									const url = await shareLocalChat();
									return new Blob([url], { type: 'text/plain' });
								};

								navigator.clipboard
									.write([
										new ClipboardItem({
											'text/plain': getUrlPromise()
										})
									])
									.then(() => {
										console.log('Async: Copying to clipboard was successful!');
										return true;
									})
									.catch((error) => {
										console.error('Async: Could not copy text: ', error);
										return false;
									});
							} else {
								copyToClipboard(await shareLocalChat());
							}

							toast.success($i18n.t('Copied shared chat URL to clipboard!'));
						}}
					>
						<Link />

						{#if chat.share_id}
							{$i18n.t('Update and Copy Link')}
						{:else}
							{$i18n.t('Copy Link')}
						{/if}
					</button>
					{/if}
				</div>
			</div>
		{/if}
	</div>
</Modal>

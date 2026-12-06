<script lang="ts">
	import { WEBUI_BASE_URL } from '$lib/constants';
	import { safeImageUrl } from '$lib/utils/safeImageUrl';

	import { settings } from '$lib/stores';
	import ImagePreview from './ImagePreview.svelte';
	import XMark from '$lib/components/icons/XMark.svelte';
	import Photo from '$lib/components/icons/Photo.svelte';
	import ArrowUpRight from '$lib/components/icons/ArrowUpRight.svelte';
	import { getContext } from 'svelte';

	export let src = '';
	export let alt = '';
	export let allowExternal = false;

	export let className = ` w-full ${($settings?.highContrastMode ?? false) ? '' : 'outline-hidden focus:outline-hidden'}`;

	export let imageClassName = 'rounded-lg';

	/** Set on images inside chat messages: when the user turned on
	 * "Show Chat Images as Thumbnails", draw a small thumbnail and open the
	 * full image only on click (the preview below). */
	export let thumbnail = false;

	export let dismissible = false;
	export let onDismiss = () => {};

	/** Called when the image fails to load, e.g. its file has since been deleted. */
	export let onError: () => void = () => {};

	/** Set on markdown images: when the image cannot be loaded, say what it
	 * showed (its alt text) and, for an image on another site, link to it.
	 * Such a site may refuse to serve the image inside this page (hotlink
	 * protection, a bot check) and still show it in a tab of its own. */
	export let describeUnavailable = false;

	const i18n = getContext('i18n');

	let _src = '';
	$: _src = safeImageUrl(src.startsWith('/') ? `${WEBUI_BASE_URL}${src}` : src, allowExternal);

	let showImagePreview = false;

	let failed = false;
	let attemptedSrc = '';
	$: showThumbnail = thumbnail && ($settings?.chatImageThumbnails ?? false);
	$: displayClassName = showThumbnail
		? 'size-24 rounded-lg object-cover cursor-zoom-in border border-base-100 dark:border-base-800'
		: imageClassName;
	// A failed image has nothing to show at thumbnail size, so its placeholder
	// keeps to the caller's own size rather than the thumbnail box.
	$: compactUnavailable = /(?:^|\s)(?:size-|w-|h-)/.test(imageClassName);
	$: unavailableDescription = describeUnavailable ? (alt ?? '').trim() : '';
	$: unavailableLabel = unavailableDescription
		? $i18n.t('Image unavailable: {{description}}', { description: unavailableDescription })
		: $i18n.t('Image unavailable');
	$: unavailableHref = describeUnavailable && isOtherSite(_src) ? _src : '';

	const isOtherSite = (url: string) => {
		if (typeof window === 'undefined' || !/^https?:\/\//i.test(url)) return false;
		try {
			return new URL(url).origin !== window.location.origin;
		} catch {
			return false;
		}
	};

	$: if (_src !== attemptedSrc) {
		attemptedSrc = _src;
		failed = false;
	}

	const handleError = () => {
		failed = true;
		showImagePreview = false;
		onError();
	};
</script>

{#if !failed}
	<ImagePreview bind:show={showImagePreview} src={_src} {alt} />
{/if}

<div class=" relative group w-fit flex items-center">
	{#if failed}
		<svelte:element
			this={unavailableHref ? 'a' : 'div'}
			href={unavailableHref || undefined}
			target={unavailableHref ? '_blank' : undefined}
			rel={unavailableHref ? 'noopener noreferrer nofollow' : undefined}
			title={unavailableLabel}
			class="{imageClassName} inline-flex max-w-full {compactUnavailable
				? ''
				: 'min-h-[1.6875rem] min-w-8 gap-1.5 px-2 py-1'} items-center justify-center overflow-hidden border border-base-100/50 bg-base-50/40 text-base-500 dark:border-base-0/[0.04] dark:bg-base-0/[0.03] dark:text-base-400 {unavailableHref
				? 'not-prose transition hover:border-base-200 hover:text-base-700 dark:hover:border-base-0/10 dark:hover:text-base-200'
				: ''}"
			data-cy="image-unavailable"
		>
			<Photo className="size-3.5 shrink-0" strokeWidth="1.5" />
			<span class:hidden={compactUnavailable} class="line-clamp-2 text-xs [overflow-wrap:anywhere]">
				{unavailableLabel}
			</span>
			{#if unavailableHref && !compactUnavailable}
				<ArrowUpRight className="size-3 shrink-0" strokeWidth="2" />
			{/if}
		</svelte:element>
	{:else}
		<button
			class={className}
			on:click={() => {
				showImagePreview = true;
			}}
			aria-label={$i18n.t('Show image preview')}
			type="button"
		>
			<img
				src={_src}
				{alt}
				class={displayClassName}
				draggable="false"
				data-cy="image"
				on:error={handleError}
			/>
		</button>
	{/if}

	{#if dismissible}
		<div class=" absolute -top-1 -right-1">
			<button
				aria-label={$i18n.t('Remove image')}
				class=" bg-base-0 text-base-1000 border border-base-0 rounded-full hover-reveal transition"
				type="button"
				on:click={() => {
					onDismiss();
				}}
			>
				<XMark className={'size-4'} />
			</button>
		</div>
	{/if}
</div>

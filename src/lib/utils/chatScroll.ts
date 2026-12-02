// On phones the main chat scrolls the page itself instead of #messages-container.
// Mobile browsers only collapse their own toolbars (iOS Safari's address bar and tab bar)
// when the page scrolls, so an inner scroller keeps them on screen the whole time.
// Chat.svelte sets this class on <html> while that mode is on.
export const DOC_SCROLL_CLASS = 'chat-doc-scroll';

export const isDocScroll = (): boolean =>
	typeof document !== 'undefined' && document.documentElement.classList.contains(DOC_SCROLL_CLASS);

/**
 * The element that scrolls the messages in the container with this id: the container
 * itself, or the page when the main chat scrolls the page.
 */
export const getChatScroller = (id: string = 'messages-container'): HTMLElement | null => {
	const element = document.getElementById(id);
	if (element?.dataset.docScroll !== undefined && isDocScroll()) {
		return (document.scrollingElement as HTMLElement | null) ?? document.documentElement;
	}
	return element;
};

/**
 * The visible height of a scroller. For the page this is the window height, which grows
 * when the browser collapses its toolbars; the root element's clientHeight does not.
 */
export const getScrollerViewportHeight = (element: Element): number =>
	element === document.scrollingElement || element === document.documentElement
		? Math.max(element.clientHeight, window.innerHeight)
		: element.clientHeight;

export const isScrolledToBottom = (element: Element, tolerance = 5): boolean =>
	element.scrollHeight - element.scrollTop <= getScrollerViewportHeight(element) + tolerance;

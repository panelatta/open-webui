"""Turn the model's internal citation markers into the links the Responses API normally returns.

The API writes a citation as ``([host](url))`` with a ``url_citation`` annotation over it. A message sent
before a hosted tool runs (phase ``commentary``) can keep the marker instead, for example
U+E200 ``cite`` U+E202 ``turn4view0`` U+E201, with the annotation over the marker.
"""

import re
from urllib.parse import quote, urlsplit

MARKER = re.compile('cite(?:[^\\s-]*)*')


def _link(url) -> str:
    if not isinstance(url, str):
        return ''
    try:
        parts = urlsplit(url)
        host = (parts.hostname or '').removeprefix('www.')
    except ValueError:
        return ''
    if parts.scheme not in ('http', 'https') or not re.fullmatch(r'[\w.:-]+', host):
        return ''
    # Only what would end or break a Markdown link; existing escapes stay as they are.
    url = re.sub(r'[\s()<>\\"]', lambda match: quote(match[0]), url)
    return f'([{host}]({url}))'


def _link_part(part: dict) -> dict:
    text, annotations = part['text'], part.get('annotations') or []
    links: dict[tuple, list[str]] = {}
    for annotation in annotations:
        if isinstance(annotation, dict) and annotation.get('type') == 'url_citation':
            citation = annotation.get('url_citation') or annotation
            span = (citation.get('start_index'), citation.get('end_index'))
            link = _link(citation.get('url'))
            if link and link not in links.setdefault(span, []):
                links[span].append(link)

    pieces, replaced, end = [], [], 0
    for match in MARKER.finditer(text):
        link = ''.join(links.get(match.span(), []))
        pieces += [text[end : match.start()], link]
        end = match.end()
        replaced.append((*match.span(), len(link)))

    def moved(index):
        if not isinstance(index, int):
            return index
        shift = 0
        for start, stop, length in replaced:
            if index >= stop:
                shift += length - (stop - start)
            elif index > start:
                return start + shift
        return index + shift

    def move(annotation):
        if not isinstance(annotation, dict):
            return annotation
        annotation = {
            **annotation,
            **{key: moved(annotation[key]) for key in ('start_index', 'end_index') if key in annotation},
        }
        if isinstance(annotation.get('url_citation'), dict):
            annotation['url_citation'] = move(annotation['url_citation'])
        return annotation

    moved_annotations = {'annotations': [move(annotation) for annotation in annotations]} if annotations else {}
    return {**part, 'text': ''.join(pieces) + text[end:], **moved_annotations}


def link_citation_markers(output: list) -> list:
    """``output`` with every citation marker replaced by its links, or removed when its address is unknown.

    Nothing is changed in place, and items without a marker are returned as they are."""

    def has_marker(part):
        return isinstance(part, dict) and isinstance(part.get('text'), str) and bool(MARKER.search(part['text']))

    def link_item(item):
        content = item.get('content') if isinstance(item, dict) and item.get('type') == 'message' else None
        if not isinstance(content, list) or not any(has_marker(part) for part in content):
            return item
        return {**item, 'content': [_link_part(part) if has_marker(part) else part for part in content]}

    return [link_item(item) for item in output]

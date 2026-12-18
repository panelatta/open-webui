"""What of a conversation may leave its owner's hands (fork).

A stored conversation holds much more than what its owner sees on the page. The memory context of
every turn (saved memories, the profile, a digest of other conversations) sits in the reply's
``output`` as a hidden tool result, tool calls carry what they read from the owner's notes, files
and past conversations, and messages keep upstream response ids, route addresses and status records.
A link share used to copy all of that into its snapshot and serve it to whoever opened the link.

``shareable_chat`` builds what a share holds instead. It is a projection, not a filter: every value
is rebuilt from fields named here, so anything unknown, new or nested is left out by default.
Kept: the text of the messages, reasoning summaries, web searches and their cited pages, generated
pictures, and attachments by reference. Left out: every function call and its result (memory,
past conversations, notes, files, code execution, tasks, tools of any kind), hidden items, status
records, usage, summaries of earlier context, error bodies, parameters and variables.

The owner's own stored conversation is never changed: memory recall depends on finding its earlier
results there.

A conversation that several accounts write in (a collaborative copy) has no private context by
construction; what its other participants are sent, by HTTP and as live events, is the same projection
with the calls of the few tools such a conversation may use (``keep_calls``) left in.
"""

from __future__ import annotations

import re

ERROR_TEXT = 'This reply ended with an error.'
REMOVED_CONTEXT = '(Not included in the shared conversation.)'

_WEB = ('http://', 'https://')
_SCALAR = (str, int, float, bool)

# Blocks that serialize_output writes into the plain text of a reply for tool calls and code runs.
# Their arguments and results are HTML-escaped inside the tag, so the block ends at the first close.
_PRIVATE_DETAILS_RE = re.compile(r'<details\s+type="(?:tool_calls|code_interpreter)"[^>]*>.*?</details>\s*', re.S)
_REASONING_DETAILS_RE = re.compile(r'<details\s+type="reasoning"[^>]*>.*?</details>\s*', re.S)
_MEMORY_CONTEXT_RES = (
    re.compile(r'<memory_context\b.*?</memory_context>', re.S),
    re.compile(r'&lt;memory_context\b.*?&lt;/memory_context&gt;', re.S),
    re.compile(r'&amp;lt;memory_context\b.*?&amp;lt;/memory_context&amp;gt;', re.S),
)


def _is_web(value) -> bool:
    return isinstance(value, str) and value.startswith(_WEB)


def _scalars(source, keys) -> dict:
    """The named keys of `source` that hold a plain value."""
    if not isinstance(source, dict):
        return {}
    return {key: source[key] for key in keys if isinstance(source.get(key), _SCALAR)}


def _strings(value) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def shareable_text(text) -> str:
    """Reply text without the tool blocks and memory contexts that can be embedded in it."""
    if not isinstance(text, str):
        return ''
    text = _PRIVATE_DETAILS_RE.sub('', text)
    for pattern in _MEMORY_CONTEXT_RES:
        text = pattern.sub(REMOVED_CONTEXT, text)
    return text


def _annotation(annotation) -> dict | None:
    if not isinstance(annotation, dict) or annotation.get('type') != 'url_citation' or not _is_web(annotation.get('url')):
        return None
    return _scalars(annotation, ('type', 'url', 'title', 'start_index', 'end_index'))


def _text_parts(parts, kinds: tuple[str, ...] | None) -> list[dict]:
    """Text parts rebuilt. `kinds` None takes a part of any type that has text, as the page does for a reply."""
    result = []
    for part in parts if isinstance(parts, list) else []:
        if not isinstance(part, dict) or not isinstance(part.get('type'), str) or not isinstance(part.get('text'), str):
            continue
        if kinds is not None and part['type'] not in kinds:
            continue
        item = {'type': part['type'], 'text': shareable_text(part['text'])}
        if part['type'] == 'output_text':
            item['annotations'] = [a for a in map(_annotation, part.get('annotations') or []) if a]
        result.append(item)
    return result


def _output_item(item, kept_calls: frozenset = frozenset()) -> dict | None:
    """One item of a reply's structured output, rebuilt; None for everything that stays private.

    `kept_calls` holds the call ids of this reply whose tool may be shown (see `_kept_call_ids`).
    """
    if not isinstance(item, dict) or item.get('hidden'):
        return None
    kind = item.get('type')
    if kind == 'function_call' and item.get('call_id') in kept_calls:
        return _scalars(item, ('type', 'id', 'call_id', 'name', 'arguments', 'status'))
    if kind == 'function_call_output' and item.get('call_id') in kept_calls:
        return {
            **_scalars(item, ('type', 'id', 'call_id', 'status')),
            'output': _text_parts(item.get('output'), ('input_text', 'output_text', 'text')),
        }
    if kind == 'message':
        content = _text_parts(item.get('content'), None)
        if not content:
            return None
        return {**_scalars(item, ('type', 'id', 'role', 'status', 'phase')), 'content': content}
    if kind == 'reasoning':
        return {
            **_scalars(item, ('type', 'id', 'status', 'started_at', 'ended_at', 'duration')),
            'summary': _text_parts(item.get('summary'), ('summary_text',)),
            'content': _text_parts(item.get('content'), ('reasoning_text',)),
        }
    if kind == 'web_search_call':
        source = item.get('action') if isinstance(item.get('action'), dict) else {}
        action = _scalars(source, ('type', 'query', 'pattern'))
        if _is_web(source.get('url')):
            action['url'] = source['url']
        if isinstance(source.get('queries'), list):
            action['queries'] = _strings(source['queries'])
        if isinstance(source.get('sources'), list):
            action['sources'] = [
                {'type': 'url', 'url': entry['url']}
                for entry in source['sources']
                if isinstance(entry, dict) and _is_web(entry.get('url'))
            ]
        return {**_scalars(item, ('type', 'id', 'status')), 'action': action}
    if kind == 'image_generation_call':
        result = _scalars(
            item, ('type', 'id', 'status', 'output_format', 'size', 'quality', 'background', 'revised_prompt', 'action', 'result')
        )
        file = _scalars(item.get('file'), ('id', 'url', 'content_type', 'size', 'original_size'))
        if file:
            result['file'] = file
        return result
    # Function calls and their results, and every type not named above.
    return None


def _kept_call_ids(output, keep_calls: frozenset) -> frozenset:
    """Call ids in a reply's output whose every call is a visible call of a tool named in `keep_calls`.

    An id used by any other call as well is left out: a result is shown only when it is certain which
    tool it came from.
    """
    if not keep_calls or not isinstance(output, list):
        return frozenset()
    kept, refused = set(), set()
    for item in output:
        if not isinstance(item, dict) or item.get('type') != 'function_call':
            continue
        call_id = item.get('call_id')
        if isinstance(call_id, str) and call_id and not item.get('hidden') and item.get('name') in keep_calls:
            kept.add(call_id)
        else:
            refused.add(call_id)
    return frozenset(kept - refused)


def _file(file) -> dict | None:
    """An attachment by reference. The stored file record (extracted text, owner, metadata) stays behind."""
    if not isinstance(file, dict):
        return None
    result = _scalars(file, ('type', 'id', 'url', 'name', 'size', 'content_type', 'status'))
    return result if result.get('url') or result.get('id') else None


def _source(source) -> dict | None:
    """A cited web page. Documents that come from anything but a web address are left out one by one."""
    if not isinstance(source, dict):
        return None
    origin = source.get('source') if isinstance(source.get('source'), dict) else {}
    if origin.get('url') is not None and not _is_web(origin.get('url')):
        return None
    documents = source.get('document') if isinstance(source.get('document'), list) else []
    metadata = source.get('metadata') if isinstance(source.get('metadata'), list) else []
    # The numbers a reply cites its documents by run across the whole conversation and are saved per
    # document; they stay with the documents that are kept (0 where none was saved: the page numbers it itself).
    numbers = source.get('citation_ids') if isinstance(source.get('citation_ids'), list) else None
    kept_documents, kept_metadata, kept_numbers = [], [], []
    for index, meta in enumerate(metadata):
        if not isinstance(meta, dict) or not (_is_web(meta.get('source')) or _is_web(meta.get('url'))):
            continue
        document = documents[index] if index < len(documents) else ''
        kept_documents.append(document if isinstance(document, str) else '')
        kept_metadata.append(_scalars(meta, ('source', 'url', 'name', 'title')))
        number = numbers[index] if numbers is not None and index < len(numbers) else 0
        kept_numbers.append(number if type(number) is int and number > 0 else 0)
    if not kept_metadata:
        return None
    result = {'source': _scalars(origin, ('name', 'url', 'id', 'type')), 'document': kept_documents, 'metadata': kept_metadata}
    if numbers is not None:
        result['citation_ids'] = kept_numbers
    return result


def _content(content):
    if isinstance(content, str):
        return shareable_text(content)
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get('type') == 'text' and isinstance(part.get('text'), str):
                parts.append({'type': 'text', 'text': shareable_text(part['text'])})
            elif part.get('type') == 'image_url' and isinstance(part.get('image_url'), dict):
                url = part['image_url'].get('url')
                if isinstance(url, str):
                    parts.append({'type': 'image_url', 'image_url': {'url': url}})
        return parts
    return ''


def shareable_message(message, keep_calls: frozenset = frozenset()) -> dict | None:
    if not isinstance(message, dict):
        return None
    result = _scalars(message, ('id', 'role', 'model', 'modelName', 'modelIdx', 'timestamp', 'done', 'user_id'))
    parent = message.get('parentId')
    result['parentId'] = parent if isinstance(parent, str) else None
    result['childrenIds'] = _strings(message.get('childrenIds'))
    result['content'] = _content(message.get('content'))
    if isinstance(message.get('models'), list):
        result['models'] = _strings(message['models'])
    author = _scalars(message.get('user'), ('id', 'name'))
    if author:
        result['user'] = author
    files = [file for file in map(_file, message.get('files') or []) if file] if isinstance(message.get('files'), list) else []
    if files:
        result['files'] = files
    sources = (
        [source for source in map(_source, message.get('sources') or []) if source]
        if isinstance(message.get('sources'), list)
        else []
    )
    if sources:
        result['sources'] = sources
    kept_calls = _kept_call_ids(message.get('output'), keep_calls)
    output = (
        [item for item in (_output_item(entry, kept_calls) for entry in message['output']) if item]
        if isinstance(message.get('output'), list)
        else []
    )
    if output:
        # The page renders a reply from its structured output whenever there is any, and then shows no plain
        # text. If what is kept has no text item (the reply's text sat in an item that stays private, or only
        # in the plain text), the cleaned plain text stands in, without the reasoning block it may repeat.
        shows_text = any(
            item.get('type') == 'message' and any(part['text'].strip() for part in item['content']) for item in output
        )
        if not shows_text and isinstance(result['content'], str):
            text = _REASONING_DETAILS_RE.sub('', result['content']).strip()
            if text:
                output.append({
                    'type': 'message', 'role': 'assistant', 'status': 'completed',
                    'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
                })
        result['output'] = output
    if message.get('error'):
        result['error'] = {'content': ERROR_TEXT}
    return result


def shareable_chat(chat, keep_calls: frozenset = frozenset()) -> dict:
    """The part of a conversation's stored ``chat`` object that a share may hold. Returns a new object.

    `keep_calls`: names of tools whose calls and results stay in (none for a link share).
    """
    chat = chat if isinstance(chat, dict) else {}
    result = {**_scalars(chat, ('title', 'timestamp')), 'models': _strings(chat.get('models'))}
    # A conversation kept only as a flat list (the oldest format) gets no empty history made up for it:
    # the page builds the history from the list when there is none.
    if isinstance(chat.get('history'), dict):
        history = chat['history']
        stored = history.get('messages') if isinstance(history.get('messages'), dict) else {}
        messages = {}
        for message_id, message in stored.items():
            projected = shareable_message(message, keep_calls)
            if projected is not None and isinstance(message_id, str):
                messages[message_id] = projected
        current = history.get('currentId')
        result['history'] = {'currentId': current if isinstance(current, str) else None, 'messages': messages}
    if isinstance(chat.get('messages'), list):
        result['messages'] = [m for m in (shareable_message(entry, keep_calls) for entry in chat['messages']) if m is not None]
    elif 'history' not in result:
        # Neither form: an empty list, which the page can build an (empty) history from.
        result['messages'] = []
    if 'share_mode' in chat:
        result['share_mode'] = chat['share_mode'] if chat['share_mode'] == 'continue' else None
    return result


# What of a stored reply's output may be sent on to another participant's model, besides the calls named in
# `keep_calls`: the reply's own text and reasoning, searches of the open web, generated pictures, and the
# checkpoint a context compaction leaves (its summary is made from this same safe view).
_REPLAY_ITEM_TYPES = frozenset(
    {'message', 'reasoning', 'web_search_call', 'image_generation_call', 'open_webui:context_compaction'}
)


def replay_safe_message(message, keep_calls: frozenset = frozenset()):
    """A stored message as it may be sent to the model of whoever takes the next turn in a conversation
    that is not theirs alone. Unlike the projection for readers this keeps the stored items whole (the
    provider needs them as they were), and only leaves out what must not travel: hidden items, every
    output item whose type is not named above, the calls and results of every tool not named in
    `keep_calls`, and tool blocks and memory contexts in the text.
    """
    if not isinstance(message, dict):
        return message
    safe = dict(message)
    content = message.get('content')
    if isinstance(content, str):
        safe['content'] = shareable_text(content)
    elif isinstance(content, list):
        safe['content'] = [
            {**part, 'text': shareable_text(part['text'])}
            if isinstance(part, dict) and isinstance(part.get('text'), str)
            else part
            for part in content
        ]
    if isinstance(message.get('output'), list):
        kept_calls = _kept_call_ids(message['output'], keep_calls)
        safe['output'] = [
            item
            for item in message['output']
            if isinstance(item, dict)
            and not item.get('hidden')
            and (
                item.get('call_id') in kept_calls
                if item.get('type') in ('function_call', 'function_call_output')
                else item.get('type') in _REPLAY_ITEM_TYPES
            )
        ]
    return safe


# Live events that say nothing but that something happened.
_PLAIN_EVENTS = frozenset({'chat:active', 'chat:tasks:cancel'})


def shareable_event(event, keep_calls: frozenset = frozenset()) -> dict | None:
    """A live event of a reply as the other participants of a conversation may receive it.

    The same rule as for stored messages: named event types, rebuilt field by field. None for an
    event that is not passed on (status lines, embeds, anything unknown).
    """
    if not isinstance(event, dict):
        return None
    kind, data = event.get('type'), event.get('data')
    if kind in _PLAIN_EVENTS:
        return {'type': kind, 'data': _scalars(data, ('active', 'message_id', 'id'))}
    if kind == 'chat:completion' and isinstance(data, dict):
        payload = _scalars(data, ('done', 'finish_reason', 'selected_model_id'))
        if isinstance(data.get('content'), str):
            payload['content'] = shareable_text(data['content'])
        if isinstance(data.get('output'), list):
            kept_calls = _kept_call_ids(data['output'], keep_calls)
            output = [item for item in (_output_item(entry, kept_calls) for entry in data['output']) if item]
            # An empty list would still replace the text on the page; nothing kept means nothing sent.
            if output:
                payload['output'] = output
        if isinstance(data.get('sources'), list):
            payload['sources'] = [source for source in map(_source, data['sources']) if source]
        if data.get('error'):
            payload['error'] = {'content': ERROR_TEXT}
        return {'type': kind, 'data': payload}
    if kind in ('source', 'citation'):
        source = _source(data)
        return {'type': kind, 'data': source} if source else None
    if kind == 'files' and isinstance(data, dict):
        files = [file for file in map(_file, data.get('files') or []) if file] if isinstance(data.get('files'), list) else []
        return {'type': kind, 'data': {'files': files}}
    if kind == 'chat:messages' and isinstance(data, dict) and isinstance(data.get('messages'), dict):
        # The messages of a new turn, for pages that have the conversation open.
        messages = {
            key: projected
            for key, value in data['messages'].items()
            if isinstance(key, str) and (projected := shareable_message(value, keep_calls)) is not None
        }
        return {'type': kind, 'data': {**_scalars(data, ('currentId',)), 'messages': messages}}
    if kind == 'chat:message:error':
        return {'type': kind, 'data': {'error': {'content': ERROR_TEXT}}}
    if kind == 'chat:message:follow_ups' and isinstance(data, dict):
        return {'type': kind, 'data': {'follow_ups': _strings(data.get('follow_ups'))}}
    return None

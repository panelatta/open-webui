"""Builds the memory context a model receives for a turn.

Replaces the stock rendering in ``utils.memory.recall_memories`` when
``memories.personal_context.enable`` is on (the default). Sections, in order:

1. Model Set Context         saved memories, oldest first, each with the date it was saved
2. User Knowledge Memories   the profile distilled offline from past conversations
3. Relevant Context          context memories recalled by vector search for this turn
4. Recent Conversation Content   the user's own messages from recent conversations

Every section is filtered by the model's memory scope.

The context is delivered through the stock channels: appended to the latest user message,
or, with native tool calling, saved once as a hidden ``recall_memories`` tool result. In the
second case later turns receive only saved or recalled lines that were not sent before, so
the profile and the recent-conversation snapshot stay frozen for the whole conversation and
the prompt prefix remains cacheable.

A context built for a private scope carries that scope in its opening tag. Before a
conversation is replayed to a model, ``redact_foreign_memory_context`` blanks the saved
contexts of scopes that model may not read, so switching models inside one conversation
does not hand one scope's memories to another.
"""

from __future__ import annotations

import logging
import re

from open_webui.models.config import Config
from open_webui.models.memories import Memories
from open_webui.utils.memory_system.history import (
    current_folder_id,
    current_memory_exclusion,
    format_ts,
    mark_chat_scope,
    private_chat_scopes,
    private_model_scopes,
    recent_conversations,
    render_recent_conversations,
    user_timezone,
)
from open_webui.utils.memory_system.scope import (
    GLOBAL_SCOPE,
    is_profile_memory,
    memory_label,
    memory_scope,
    model_extractor_config,
    model_layer_enabled,
    model_scope,
    split_memory_path,
    visible_scopes,
)
from open_webui.utils.memory_system.settings import (
    ENABLE_KEY,
    FOLDER_PRIORITY_KEY,
    GUIDANCE_CHAR_LIMIT,
    USER_GUIDANCE_KEY,
)

log = logging.getLogger(__name__)

MEMORY_CONTEXT_OPEN = '<memory_context>'
MEMORY_CONTEXT_CLOSE = '</memory_context>'
MEMORY_CONTEXT_RE = re.compile(r'<memory_context(?:\s+scope="([^"]*)")?\s*>.*?</memory_context>', re.S)
REDACTED_CONTEXT = '(Memory context of another assistant. It is not available in this conversation.)'
RECALL_TOOL_NAME = 'recall_memories'
# Enough to cover a personal memory store, so that rows outside the scope cannot crowd out the rest.
MAX_VECTOR_RESULTS = 200

DEFAULTS = {
    'memories.user_char_limit': 2000,
    'memories.context_char_limit': 2000,
    'memories.personal_context.profile.enable': True,
    'memories.personal_context.profile.char_limit': 12000,
    'memories.personal_context.recent.enable': True,
    'memories.personal_context.recent.max_chats': 30,
    'memories.personal_context.recent.days': 14,
    'memories.personal_context.recent.char_limit': 6000,
    'memories.personal_context.recent.message_chars': 280,
    'memories.personal_context.history_search.enable': True,
    FOLDER_PRIORITY_KEY: True,
    # Free text from the user: what the model should save with `bio` without being asked each time.
    'memories.personal_context.bio.guidance': '',
}

GUIDANCE_HEADING = '# Memory Guidance'
# Fork: the instance guidance is what an account without guidance of its own receives. What follows a line
# with this marker is delivered only when the person talking is an admin, so an operator's own wishes (their
# characters, their projects) do not go into other people's conversations. Same convention as
# '<!-- per-request -->' in prompts. An operator's wishes now belong in their own settings; the marker stays
# so that an instance text which still carries one keeps its private part private.
ADMIN_ONLY_MARKER = '<!-- admin-only -->'
EXCLUDED_GUIDANCE = '本对话不计入记忆。只有用户明确要求记住时，才调用 `bio`。'
RESTORED_GUIDANCE = '本对话已恢复计入记忆，按普通对话的规则使用 `bio`。'
SAVED_HEADING = '# Model Set Context'
PROFILE_HEADING = '# User Knowledge Memories'
RELEVANT_HEADING = '# Relevant Context'
RECENT_HEADING = '# Recent Conversation Content'

INTRO = (
    'Background about the user that persists across conversations. Use it when it helps, without '
    'announcing it. What the user says in this conversation always takes precedence over it.'
)
GUIDANCE_INTRO = (
    'What the user wants kept in saved memories without having to ask each time. When something below comes up, '
    'call `bio` in the same turn. If a saved memory already covers it, replace that memory instead of adding another.'
)
SAVED_INTRO = 'Saved memories, oldest first. The date is when each one was saved.'
PROFILE_INTRO = (
    'Profile distilled from past conversations. Entries may be dated or out of date; prefer newer information.'
)
RELEVANT_INTRO = 'Stored context that may relate to the current message.'
RECENT_INTRO = (
    "The user's recent conversations, newest first: time, title, then the user's own messages "
    'separated by ||||. Use them for continuity; do not assume they are about the current topic.'
)

_DATE_PREFIX_RE = re.compile(r'^\[\d{4}-\d{2}-\d{2}\]')
# Profile sections are stored as "NN-title" so that their paths sort in reading order.
_SECTION_ORDER_RE = re.compile(r'^\d+[-_. ]+')


async def personal_context_enabled() -> bool:
    value = await Config.get(ENABLE_KEY, True)
    return True if value is None else bool(value)


async def folder_priority_enabled() -> bool:
    value = await Config.get(FOLDER_PRIORITY_KEY, True)
    return True if value is None else bool(value)


async def personal_context_config() -> dict:
    stored = await Config.get_many(*DEFAULTS)
    config = {}
    for key, default in DEFAULTS.items():
        value = (stored or {}).get(key)
        if value is None:
            value = default
        if isinstance(default, bool):
            config[key] = bool(value)
        elif isinstance(default, str):
            config[key] = str(value or '').strip()[:GUIDANCE_CHAR_LIMIT]
        else:
            try:
                config[key] = max(1, int(value))
            except (TypeError, ValueError):
                config[key] = default
    return config


def personal_guidance(user) -> str:
    """The guidance this user wrote in their own settings, as stored; empty when there is none.

    The settings are free-form JSON, held as a model or as a plain dict depending on where the user
    object was made: anything that is not a non-blank string counts as none.
    """
    settings = getattr(user, 'settings', None)
    ui = settings.get('ui') if isinstance(settings, dict) else getattr(settings, 'ui', None)
    value = ui.get(USER_GUIDANCE_KEY) if isinstance(ui, dict) else None
    if not isinstance(value, str) or not value.strip():
        return ''
    return value[:GUIDANCE_CHAR_LIMIT]


def guidance_for(user, guidance) -> str:
    """The memory guidance as this user's model receives it; ``guidance`` is the instance text.

    Fork: a user who wrote their own guidance gets that and nothing of the instance text. It is read
    from the user the context is built for, so it reaches that user's conversations only.

    Otherwise the instance text applies: an admin gets it with the marker line taken out and nothing
    else changed; everyone else gets what stands before the marker, which may be nothing.
    """
    own = personal_guidance(user)
    if own:
        return own
    if not isinstance(guidance, str) or ADMIN_ONLY_MARKER not in guidance:
        return guidance if isinstance(guidance, str) else ''
    head, _, tail = guidance.partition(ADMIN_ONLY_MARKER)
    if getattr(user, 'role', None) == 'admin':
        return head + (tail[1:] if tail.startswith('\n') else tail)
    return head.rstrip()


def saved_memory_line(memory, tz) -> str:
    label = memory_label(memory)
    if _DATE_PREFIX_RE.match(label):
        return f'- {label}'
    date = format_ts(getattr(memory, 'created_at', 0), tz)
    return f'- [{date}] {label}' if date else f'- {label}'


def select_saved_memories(memories: list, scope: str) -> list:
    """``type=user`` memories the model may read, oldest first."""
    scopes = visible_scopes(scope)
    rows = [
        memory
        for memory in memories or []
        if memory.type == 'user' and not is_profile_memory(memory) and memory_scope(memory) in scopes
    ]
    return sorted(rows, key=lambda memory: (memory.created_at or 0, memory.id or ''))


def select_profile_sections(memories: list, scope: str, *, include_global: bool = False) -> list:
    """Profile sections of the model's own scope, in their stored order."""
    scopes = {scope, GLOBAL_SCOPE} if include_global else {scope}
    rows = [memory for memory in memories or [] if is_profile_memory(memory) and memory_scope(memory) in scopes]

    def order(memory):
        meta = memory.meta if isinstance(memory.meta, dict) else {}
        try:
            position = int(meta.get('order'))
        except (TypeError, ValueError):
            position = 10_000
        return (memory_scope(memory) != GLOBAL_SCOPE, position, memory.path or '', memory.id or '')

    return sorted(rows, key=order)


def select_context_memories(memories: list, scope: str) -> dict:
    """``type=context`` memories the model may read, by id."""
    scopes = visible_scopes(scope)
    return {
        memory.id: memory
        for memory in memories or []
        if memory.type != 'user' and not is_profile_memory(memory) and memory_scope(memory) in scopes
    }


def keep_newest_lines(lines: list[str], char_limit: int) -> list[str]:
    """Drop the oldest lines until the rest fits; the newest memories matter most."""
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        if kept and used + len(line) + 1 > char_limit:
            break
        kept.append(line[:char_limit])
        used += len(line) + 1
    kept.reverse()
    return kept


def render_profile(sections: list, char_limit: int) -> str:
    blocks = []
    for memory in sections:
        title = _SECTION_ORDER_RE.sub('', split_memory_path(memory.path)[2])
        content = (memory.content or '').strip()
        if not content:
            continue
        blocks.append(f'[{title}]\n{content}' if title else content)
    return '\n\n'.join(blocks)[:char_limit].rstrip()


def unsent(lines: list[str], sent: str) -> list[str]:
    """Lines that are not, as whole lines, in the text already sent."""
    seen = set(sent.split('\n'))
    return [line for line in lines if line not in seen]


def context_open_tag(scope: str) -> str:
    # Every context names its scope, so that replay never has to guess whose memories it holds.
    return f'<memory_context scope="{scope}">'


async def _recall_context_lines(
    request, messages, user, candidates: dict, event_emitter, limit: int = 8, total: int = 0
) -> list[str]:
    """Vector recall over the context memories this model may read."""
    if not candidates:
        # Nothing to recall: skip the embedding call altogether.
        return []

    from open_webui.utils.memory import (
        DEFAULT_MEMORY_QUERY_CHAR_LIMIT,
        DEFAULT_MEMORY_QUERY_MESSAGE_LIMIT,
        _emit_memory_search_status,
        build_memory_query,
    )

    query_config = await Config.get_many('memories.query_message_limit', 'memories.query_char_limit')
    query = build_memory_query(
        messages,
        message_limit=query_config.get('memories.query_message_limit', DEFAULT_MEMORY_QUERY_MESSAGE_LIMIT),
        char_limit=query_config.get('memories.query_char_limit', DEFAULT_MEMORY_QUERY_CHAR_LIMIT),
    )
    if not query:
        return []

    await _emit_memory_search_status(event_emitter, 'Searching memories', done=False)
    try:
        from open_webui.routers.memories import QueryMemoryForm, query_memory

        # The index holds every scope. Ask for all of it and drop what this model may not read,
        # otherwise closer rows of another scope could push the readable ones out of the result.
        k = min(max(total, limit), MAX_VECTOR_RESULTS)
        results = await query_memory(request, QueryMemoryForm(content=query, k=k), user)
    except Exception as e:
        log.debug(e)
        await _emit_memory_search_status(event_emitter, 'Memory retrieval unavailable', done=True, error=True)
        return []
    await _emit_memory_search_status(event_emitter, 'Memory retrieval complete', done=True)

    ids = (getattr(results, 'ids', None) or [[]])[0] or []
    lines = []
    for memory_id in ids:
        memory = candidates.get(memory_id)
        if memory is None:
            continue
        lines.append(f'- {memory_label(memory)}')
        if len(lines) >= limit:
            break
    return lines


def _request_metadata(request) -> dict:
    metadata = getattr(getattr(request, 'state', None), 'metadata', None)
    return metadata if isinstance(metadata, dict) else {}


def _current_chat_id(request) -> str | None:
    return _request_metadata(request).get('chat_id')


async def build_personal_context(
    request,
    messages: list[dict],
    user,
    model: dict | None = None,
    sent: str = '',
    event_emitter=None,
) -> str:
    """Memory context for the latest turn.

    ``sent`` is the text of earlier memory context already in this conversation. When it is
    non-empty only saved and recalled lines that are not in it are returned.
    """
    scope = model_scope(model)
    config = await personal_context_config()
    tz = user_timezone(user)
    memories = await Memories.get_memories_by_user_id(user.id) or []
    # A full snapshot is due unless one is still in the conversation: after compaction, or after the
    # snapshot of another scope was blanked, only later additions may be left.
    first_delivery = INTRO not in sent
    open_tag = context_open_tag(scope)

    saved_lines = keep_newest_lines(
        [saved_memory_line(memory, tz) for memory in select_saved_memories(memories, scope)],
        config['memories.user_char_limit'],
    )

    relevant_lines = []
    if model_layer_enabled(model, 'relevant'):
        relevant_lines = await _recall_context_lines(
            request, messages, user, select_context_memories(memories, scope), event_emitter, total=len(memories)
        )
        relevant_lines = keep_newest_lines(relevant_lines[::-1], config['memories.context_char_limit'])[::-1]

    parts = []
    chat_id = _current_chat_id(request)
    if model_layer_enabled(model, 'bio', model_extractor_config(model) is None):
        excluded = await current_memory_exclusion(chat_id) is not False
        # Fork: only the last delivered policy matters after repeated switches.
        _, heading, last_policy = sent.rpartition(f'\n{GUIDANCE_HEADING}\n')
        was_excluded = bool(heading) and last_policy.startswith(EXCLUDED_GUIDANCE)
        if first_delivery or excluded != was_excluded:
            guidance = guidance_for(user, config['memories.personal_context.bio.guidance'])
            if excluded:
                parts.append(f'{GUIDANCE_HEADING}\n{EXCLUDED_GUIDANCE}')
            elif guidance:
                parts.append(f'{GUIDANCE_HEADING}\n{GUIDANCE_INTRO}\n{guidance}')
            elif was_excluded:
                parts.append(f'{GUIDANCE_HEADING}\n{RESTORED_GUIDANCE}')

    if not first_delivery:
        new_saved = unsent(saved_lines, sent)
        if new_saved:
            parts.append(f'{SAVED_HEADING} (new or changed)\n' + '\n'.join(new_saved))
        new_relevant = unsent(relevant_lines, sent)
        if new_relevant:
            parts.append(f'{RELEVANT_HEADING}\n{RELEVANT_INTRO}\n' + '\n'.join(new_relevant))
        if not parts:
            return ''
        return f'{open_tag}\n' + '\n\n'.join(parts) + f'\n{MEMORY_CONTEXT_CLOSE}'

    if scope != GLOBAL_SCOPE:
        # Remember that this conversation belongs to the scope, independently of the model's later fate.
        await mark_chat_scope(chat_id, user.id, scope)

    if saved_lines:
        parts.append(f'{SAVED_HEADING}\n{SAVED_INTRO}\n' + '\n'.join(saved_lines))

    if config['memories.personal_context.profile.enable'] and model_layer_enabled(model, 'profile'):
        profile = render_profile(
            select_profile_sections(
                memories,
                scope,
                include_global=scope != GLOBAL_SCOPE and model_layer_enabled(model, 'global_profile', False),
            ),
            config['memories.personal_context.profile.char_limit'],
        )
        if profile:
            parts.append(f'{PROFILE_HEADING}\n{PROFILE_INTRO}\n{profile}')

    if relevant_lines:
        parts.append(f'{RELEVANT_HEADING}\n{RELEVANT_INTRO}\n' + '\n'.join(relevant_lines))

    if config['memories.personal_context.recent.enable'] and model_layer_enabled(model, 'recent'):
        try:
            chat_scopes = await private_chat_scopes(user.id, await private_model_scopes(request))
            folder_id = None
            if config[FOLDER_PRIORITY_KEY]:
                folder_id = await current_folder_id(chat_id, user.id, _request_metadata(request))
            conversations = await recent_conversations(
                user.id,
                scope=scope,
                chat_scopes=chat_scopes,
                exclude_chat_id=chat_id,
                max_chats=config['memories.personal_context.recent.max_chats'],
                days=config['memories.personal_context.recent.days'],
                folder_id=folder_id,
            )
            recent_lines = render_recent_conversations(
                conversations,
                tz,
                char_limit=config['memories.personal_context.recent.char_limit'],
                message_chars=config['memories.personal_context.recent.message_chars'],
            )
        except Exception as e:
            # Recent content is a convenience; never fail the turn over it.
            log.warning('Recent conversation content unavailable: %s', e)
            recent_lines = []
        if recent_lines:
            parts.append(f'{RECENT_HEADING}\n{RECENT_INTRO}\n' + '\n'.join(recent_lines))

    if not parts:
        return ''
    return f'{open_tag}\n{INTRO}\n\n' + '\n\n'.join(parts) + f'\n{MEMORY_CONTEXT_CLOSE}'


def _tool_message_text(message: dict) -> str:
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(str(item.get('text') or '') for item in content if isinstance(item, dict))
    return ''


def _blank_tool_message(message: dict) -> None:
    content = message.get('content')
    if isinstance(content, list):
        kind = next((item.get('type') for item in content if isinstance(item, dict) and item.get('type')), 'text')
        message['content'] = [{'type': kind, 'text': REDACTED_CONTEXT}]
    else:
        message['content'] = REDACTED_CONTEXT


async def redact_foreign_memory_context(request, messages: list[dict], user, model: dict | None) -> int:
    """Blank saved memory contexts that the model about to answer may not read.

    Saved contexts are ordinary tool results in the conversation, so they are replayed to
    whichever model answers next. A context names its scope in the opening tag; one without
    a tag (saved before scopes existed, or by the stock code) takes the scope of the
    conversation. Returns the number of contexts blanked. Never raises and fails closed: if
    the scope of a context cannot be established, it is blanked.
    """
    # Fork: in a conversation that is not the caller's own, or that several accounts write in, no saved
    # context is replayed at all, whatever its scope.
    from open_webui.utils.memory_system.collaboration import private_context_allowed

    if not await private_context_allowed(_current_chat_id(request), getattr(user, 'id', None)):
        blanked = 0
        for message in messages or []:
            if isinstance(message, dict) and message.get('role') == 'tool' and 'memory_context' in _tool_message_text(message):
                _blank_tool_message(message)
                blanked += 1
        return blanked
    try:
        return await _redact_foreign_memory_context(request, messages, user, model)
    except Exception:
        log.exception('Could not check saved memory contexts; blanking all of them for this turn')
        blanked = 0
        for message in messages or []:
            if isinstance(message, dict) and message.get('role') == 'tool' and 'memory_context' in _tool_message_text(message):
                _blank_tool_message(message)
                blanked += 1
        return blanked


async def _redact_foreign_memory_context(request, messages: list[dict], user, model: dict | None) -> int:
    call_ids = {
        tool_call.get('id')
        for message in messages or []
        for tool_call in message.get('tool_calls') or []
        if (tool_call.get('function') or {}).get('name') == RECALL_TOOL_NAME
    }
    if not call_ids:
        return 0

    readable = visible_scopes(model_scope(model))
    chat_scope = None
    redacted = 0
    for message in messages:
        if message.get('role') != 'tool' or message.get('tool_call_id') not in call_ids:
            continue
        text = _tool_message_text(message)
        matches = list(MEMORY_CONTEXT_RE.finditer(text))
        if not matches:
            continue

        scopes = set()
        for match in matches:
            if match.group(1) is not None:
                scopes.add(match.group(1) or '_invalid')
                continue
            if chat_scope is None:
                try:
                    chat_scopes = await private_chat_scopes(user.id, await private_model_scopes(request))
                    chat_scope = chat_scopes.get(_current_chat_id(request), GLOBAL_SCOPE)
                except Exception:
                    log.exception('Could not establish the scope of a saved memory context; blanking it')
                    chat_scope = '_invalid'
            scopes.add(chat_scope)

        if scopes <= readable:
            continue
        _blank_tool_message(message)
        redacted += 1
    return redacted

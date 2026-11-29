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
"""

from __future__ import annotations

import logging
import re

from open_webui.models.config import Config
from open_webui.models.memories import Memories
from open_webui.utils.memory_system.history import (
    format_ts,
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
    model_layer_enabled,
    model_scope,
    split_memory_path,
    visible_scopes,
)

log = logging.getLogger(__name__)

MEMORY_CONTEXT_OPEN = '<memory_context>'
MEMORY_CONTEXT_CLOSE = '</memory_context>'

ENABLE_KEY = 'memories.personal_context.enable'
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
}

SAVED_HEADING = '# Model Set Context'
PROFILE_HEADING = '# User Knowledge Memories'
RELEVANT_HEADING = '# Relevant Context'
RECENT_HEADING = '# Recent Conversation Content'

INTRO = (
    'Background about the user that persists across conversations. Use it when it helps, without '
    'announcing it. What the user says in this conversation always takes precedence over it.'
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


async def personal_context_config() -> dict:
    stored = await Config.get_many(*DEFAULTS)
    config = {}
    for key, default in DEFAULTS.items():
        value = (stored or {}).get(key)
        if value is None:
            value = default
        if isinstance(default, bool):
            config[key] = bool(value)
        else:
            try:
                config[key] = max(1, int(value))
            except (TypeError, ValueError):
                config[key] = default
    return config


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
    return [line for line in lines if f'{line}\n' not in sent]


async def _recall_context_lines(request, messages, user, candidates: dict, event_emitter, limit: int = 8) -> list[str]:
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

        # Ask for more than needed: results outside the model's scope are dropped below.
        results = await query_memory(request, QueryMemoryForm(content=query, k=limit * 3), user)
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


def _current_chat_id(request) -> str | None:
    metadata = getattr(getattr(request, 'state', None), 'metadata', None) or {}
    return metadata.get('chat_id') if isinstance(metadata, dict) else None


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
    first_delivery = not sent

    saved_lines = keep_newest_lines(
        [saved_memory_line(memory, tz) for memory in select_saved_memories(memories, scope)],
        config['memories.user_char_limit'],
    )

    relevant_lines = []
    if model_layer_enabled(model, 'relevant'):
        relevant_lines = await _recall_context_lines(
            request, messages, user, select_context_memories(memories, scope), event_emitter
        )
        relevant_lines = keep_newest_lines(relevant_lines[::-1], config['memories.context_char_limit'])[::-1]

    if not first_delivery:
        parts = []
        new_saved = unsent(saved_lines, sent)
        if new_saved:
            parts.append(f'{SAVED_HEADING} (new or changed)\n' + '\n'.join(new_saved))
        new_relevant = unsent(relevant_lines, sent)
        if new_relevant:
            parts.append(f'{RELEVANT_HEADING}\n{RELEVANT_INTRO}\n' + '\n'.join(new_relevant))
        if not parts:
            return ''
        return f'{MEMORY_CONTEXT_OPEN}\n' + '\n\n'.join(parts) + f'\n{MEMORY_CONTEXT_CLOSE}'

    parts = []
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
            conversations = await recent_conversations(
                user.id,
                scope=scope,
                chat_scopes=chat_scopes,
                exclude_chat_id=_current_chat_id(request),
                max_chats=config['memories.personal_context.recent.max_chats'],
                days=config['memories.personal_context.recent.days'],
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
    return f'{MEMORY_CONTEXT_OPEN}\n{INTRO}\n\n' + '\n\n'.join(parts) + f'\n{MEMORY_CONTEXT_CLOSE}'

"""Conversations that more than one account writes in (fork).

Everything personal in this app hangs on one assumption: a conversation belongs to the one person who
talks in it. Memory context is stored in the replies and replayed on the next turn, memory and history
tools answer for whoever is asking, and what was said feeds that person's recent conversations and
profile. Let a second account continue the conversation and each of these crosses over.

So a conversation others may continue is a different kind of conversation, and it is made, not
converted: a *collaborative copy* of the original, built from what a reader of the page could see
(utils/chat_privacy.shareable_chat) and marked for good in its ``meta``. The original stays private
and untouched. In a collaborative conversation, for everyone including its owner:

- no memory context is recalled, no memory is written, no past conversation is searched;
- only the tool groups that read nobody's private stores are offered;
- the conversation is kept out of everyone's memory sources (it is ``memory_excluded`` and cannot
  be put back);
- what the other participants are sent, stored or live, is the shareable projection.

``private_context_allowed`` is the one question the rest of the code asks. It also says no for any
saved conversation that is not the caller's own, whatever let them into it, and for anything it
cannot establish.
"""

from __future__ import annotations

import logging

from open_webui.utils.chat_id import CHANNEL_CHAT_ID_PREFIX, is_saved_chat_id

log = logging.getLogger(__name__)

COLLABORATIVE_META_KEY = 'collaborative'

# Builtin tool groups (meta.builtinTools categories) a collaborative conversation may use: they act on
# the open web, on the conversation itself, or compute. Everything else reads or writes somebody's
# own stores (memory, past conversations, notes, knowledge, files, calendar, automations, skills, ...).
SHARED_CHAT_TOOL_CATEGORIES = frozenset(
    {'time', 'web_search', 'image_generation', 'video_generation', 'code_interpreter', 'tasks'}
)
# The functions of those groups: their calls and results are what other participants are shown.
SHARED_CHAT_TOOL_NAMES = frozenset(
    {
        'get_current_timestamp',
        'calculate_timestamp',
        'search_web',
        'fetch_url',
        'generate_image',
        'edit_image',
        'generate_video',
        'execute_code',
        'create_tasks',
        'update_task',
    }
)


def is_collaborative(meta) -> bool:
    return isinstance(meta, dict) and meta.get(COLLABORATIVE_META_KEY) is True


def collaborative_meta(source_chat_id: str | None = None) -> dict:
    """Meta of a new collaborative copy. Both marks are permanent (see Chats.set_memory_excluded)."""
    meta = {COLLABORATIVE_META_KEY: True, 'memory_excluded': True}
    if source_chat_id:
        meta['collaboration_source'] = source_chat_id
    return meta


def shared_chat_tool_gate(model_allows):
    """Wrap a model's "is this builtin tool group enabled" answer for a collaborative conversation."""

    def allowed(category: str, default: bool = True) -> bool:
        return category in SHARED_CHAT_TOOL_CATEGORIES and model_allows(category, default)

    return allowed


async def private_context_allowed(chat_id: str | None, user_id: str | None) -> bool:
    """Whether a turn in this conversation may read or write the caller's private context.

    Yes for a turn outside any stored conversation (no id, a temporary conversation, a person's own
    folder panels) and for the caller's own ordinary conversation. No for a channel, for a
    collaborative conversation, for a stored conversation that is someone else's or cannot be found,
    and whenever the answer cannot be established.
    """
    if not chat_id:
        return True
    if not isinstance(chat_id, str) or chat_id.startswith(CHANNEL_CHAT_ID_PREFIX):
        return False
    if not is_saved_chat_id(chat_id):
        return True
    if not user_id:
        return False
    try:
        from open_webui.internal.db import get_async_db_context
        from open_webui.models.chats import Chat
        from sqlalchemy import select

        async with get_async_db_context() as db:
            row = (await db.execute(select(Chat.user_id, Chat.meta).where(Chat.id == chat_id))).first()
    except Exception:
        log.exception('Could not establish whose conversation %r is; treating it as shared', chat_id)
        return False
    return row is not None and row.user_id == user_id and not is_collaborative(row.meta)


async def chat_is_collaborative(chat_id: str | None) -> bool:
    """Whether a stored conversation is a collaborative copy. Yes when that cannot be established: the
    callers use the answer to decide whether to send others a projection instead of raw data."""
    try:
        from open_webui.internal.db import get_async_db_context
        from open_webui.models.chats import Chat
        from sqlalchemy import select

        async with get_async_db_context() as db:
            return is_collaborative(await db.scalar(select(Chat.meta).where(Chat.id == chat_id)))
    except Exception:
        log.exception('Could not read whether %r is a collaborative conversation', chat_id)
        return True

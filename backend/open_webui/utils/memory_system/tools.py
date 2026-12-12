"""Model-facing tools of the personal context layer.

They replace the stock memory tools (and the stock chat-search tools) for models that have
memory enabled while ``memories.personal_context.enable`` is on:

- ``bio``                       save or forget a memory in the model's own scope
- ``personal_context_search``   lexical search over past conversations in the model's scope
- ``personal_context_open``     read one past conversation found by the search
- ``search_memories``           keyword lookup in stored memories, for scoped models whose
                                context memories are only recalled a few at a time

The functions are module-level on purpose: builtin tool specs are cached per function object.
The model that is answering reaches them as ``__model__``, bound when the tools are built, because
the request metadata keeps the first model of a side-by-side conversation for every reply.
"""

from __future__ import annotations

import difflib
import logging
import re
from typing import Optional

from fastapi import Request
from open_webui.models.config import Config
from open_webui.models.memories import Memories
from open_webui.models.users import UserModel
from open_webui.utils.json_codec import JSONCodec
from open_webui.utils.memory_system.context import (
    DEFAULTS,
    folder_priority_enabled,
    personal_context_enabled,
    select_saved_memories,
)
from open_webui.utils.memory_system.history import (
    current_folder_id,
    format_ts,
    normalize_keywords,
    parse_date,
    private_chat_scopes,
    private_model_scopes,
    read_conversation,
    search_conversations,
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
    scope_root_path,
    visible_scopes,
)

log = logging.getLogger(__name__)

BIO_SUCCESS = 'Model set context updated.'
# What one saved memory costs in the rendered context besides its text: "- [YYYY-MM-DD] " and a newline.
LINE_OVERHEAD = 16

_PREFIX_RE = re.compile(r'^\s*(?:[-*•]\s*)?(?:\[\d{4}-\d{2}-\d{2}\]\.?\s*)?')
_WS_RE = re.compile(r'\s+')


def _error(message: str, **extra) -> str:
    return JSONCodec.dumps({'error': message, **extra}, ensure_ascii=False)


def _tool_model(request, metadata, model: dict | None = None) -> dict | None:
    if isinstance(model, dict):
        return model
    metadata = metadata or getattr(getattr(request, 'state', None), 'metadata', None) or {}
    model = metadata.get('model')
    if isinstance(model, dict):
        return model
    try:
        return (request.app.state.MODELS or {}).get(metadata.get('model_id') or model)
    except Exception:
        return None


def normalize_memory_text(text: str) -> str:
    text = _PREFIX_RE.sub('', text or '', count=1)
    return _WS_RE.sub(' ', text).strip().strip('。.').lower()


def find_saved_memory(text: str, memories: list):
    """Resolve which saved memory a ``forget`` text refers to.

    Returns ``(memory, candidates)``. ``memory`` is None unless exactly one memory is a
    confident match; ``candidates`` then lists the closest contents so the model can retry.
    """
    wanted = normalize_memory_text(text)
    if not wanted or not memories:
        return None, []

    normalized = [(memory, normalize_memory_text(memory.content)) for memory in memories]
    exact = [memory for memory, value in normalized if value == wanted]
    if len(exact) == 1:
        return exact[0], []

    if len(wanted) >= 4:
        # The request may quote part of a memory, or a memory with a few words around it. Either
        # way the overlap must be substantial: a two-letter memory is "contained" in any sentence.
        contained = [
            memory
            for memory, value in normalized
            if wanted in value or (len(value) >= 4 and value in wanted and len(value) * 2 >= len(wanted))
        ]
        if len(contained) == 1:
            return contained[0], []
        if len(contained) > 1:
            return None, [memory.content for memory in contained[:5]]

    scored = sorted(
        ((difflib.SequenceMatcher(None, wanted, value).ratio(), memory) for memory, value in normalized if value),
        key=lambda item: item[0],
        reverse=True,
    )
    if scored and scored[0][0] >= 0.72 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.08):
        return scored[0][1], []
    return None, [memory.content for ratio, memory in scored[:3] if ratio >= 0.35]


async def bio(
    content: str = '',
    forget: str = '',
    __request__: Request = None,
    __user__: dict = None,
    __metadata__: dict = None,
    __model__: dict = None,
) -> str:
    """
    Persist information about the user across conversations. These are the user's saved memories,
    which you receive as "Model Set Context".

    Call it when the user asks you to remember or forget something, or when they tell you something
    that will stay useful in later conversations: durable preferences and standing instructions
    (including corrections of how you should behave, also when they apply only to one kind of task,
    project or tool), lasting facts about them such as work, projects, tools, people and places, and
    plans or commitments with a date. When the memory context has a "Memory Guidance" section, save
    what it lists as soon as it comes up, without waiting to be asked.

    Do not save short-lived or trivial details, things that only matter to this conversation, long
    verbatim text, secrets or credentials, your own guesses, or anything that came from a file, web
    page or tool result rather than from the user. Do not save sensitive personal attributes (health,
    sexual orientation, political or religious views, ethnicity, criminal record, precise location)
    unless the user explicitly asks you to remember them.

    Write one self-contained sentence in the user's language, in the third person about the user,
    with absolute dates for anything time-bound. To change a saved memory, pass its old text in
    `forget` and the new text in `content` in the same call. To forget, pass only `forget`. When a
    saved memory already covers the same thing, change it this way instead of adding a second one.

    :param content: New information to save. Leave empty when only forgetting.
    :param forget: Text of the saved memory to delete, copied from Model Set Context (a distinctive part is enough). Leave empty when only saving.
    :return: "Model set context updated." or an error that says what to fix
    """
    if __request__ is None:
        return _error('Request context not available')

    try:
        user = UserModel(**__user__) if __user__ else None
        if user is None:
            return _error('User context not available')

        content = (content or '').strip()
        forget = (forget or '').strip()
        if not content and not forget:
            return _error('Nothing to do: pass `content` to save or `forget` to delete.')

        scope = model_scope(_tool_model(__request__, __metadata__, __model__))
        memories = await Memories.get_memories_by_user_id(user.id) or []
        writable = [
            memory
            for memory in memories
            if memory.type == 'user' and not is_profile_memory(memory) and memory_scope(memory) == scope
        ]

        operations = []
        removed = None
        if forget:
            removed, candidates = find_saved_memory(forget, writable)
            if removed is None:
                return _error(
                    'No single saved memory matches `forget`. Nothing was changed.',
                    candidates=candidates,
                    hint='Pass the exact text of one saved memory in `forget`.',
                )
            operations.append({'action': 'remove', 'id': removed.id})

        remaining = [memory for memory in writable if memory is not removed]
        # Capacity is what the model is shown: every saved memory it can read shares one budget.
        shown = [memory for memory in select_saved_memories(memories, scope) if memory is not removed]
        used = sum(len(memory_label(memory)) + LINE_OVERHEAD for memory in shown)
        try:
            limit = max(250, int(await Config.get('memories.user_char_limit') or DEFAULTS['memories.user_char_limit']))
        except (TypeError, ValueError):
            limit = DEFAULTS['memories.user_char_limit']

        if content:
            wanted = normalize_memory_text(content)
            if not any(normalize_memory_text(memory.content) == wanted for memory in remaining):
                if used + len(content) + LINE_OVERHEAD > limit:
                    return _error(
                        f'Saved memory is full ({used} of {limit} characters). Nothing was changed.',
                        hint='Tell the user, and offer to replace or forget an existing memory.',
                    )
                operations.append(
                    {'action': 'add', 'type': 'user', 'path': scope_root_path(scope), 'content': content}
                )
                used += len(content) + LINE_OVERHEAD

        if operations:
            from open_webui.routers.memories import UpdateMemoriesForm, update_memories

            await update_memories(__request__, UpdateMemoriesForm(operations=operations, source='bio'), user)

        return f'{BIO_SUCCESS} ({round(100 * used / limit)}% of saved-memory capacity used)'
    except Exception as e:
        log.exception(f'bio error: {e}')
        return _error(str(e))


async def _history_context(request, user: UserModel, metadata, model: dict | None = None) -> tuple[str, dict]:
    scope = model_scope(_tool_model(request, metadata, model))
    chat_scopes = await private_chat_scopes(user.id, await private_model_scopes(request))
    return scope, chat_scopes


async def personal_context_search(
    query: str,
    keywords: Optional[list[str]] = None,
    start_date: str = '',
    end_date: str = '',
    count: int = 8,
    __request__: Request = None,
    __user__: dict = None,
    __chat_id__: str = None,
    __metadata__: dict = None,
    __model__: dict = None,
) -> str:
    """
    Search the user's past conversations for something they said or discussed before.

    Use it when the answer depends on an earlier conversation that is not already in your context:
    the user refers to something discussed before, asks what they said, decided or were told, or
    asks about their own history. Do not call it only to make an ordinary answer feel more personal.

    The search is lexical. `keywords` are matched literally against the user's own past messages
    and conversation titles, and conversations are ranked by how many keywords they contain and how
    rare those are. Choose words the user would actually have typed: names, product names, error
    text, distinctive nouns. Include synonyms, abbreviations, and both the Chinese and English
    forms. Several short keywords work better than one long phrase.

    Each result gives the conversation title and date, the user's matching messages verbatim, and
    the start of the reply to each. Call personal_context_open with a result's conversation_id when
    you need more of that conversation.

    When the current conversation is in a folder, matching conversations from the same folder rank
    higher and carry `same_folder: true`; the user filed them together with this one.

    :param query: One self-contained sentence saying what you are looking for and what you need from it
    :param keywords: 3 to 12 literal search terms, including synonyms and translations
    :param start_date: Optional earliest date, YYYY-MM-DD
    :param end_date: Optional latest date, YYYY-MM-DD
    :param count: Maximum number of conversations to return (default 8)
    :return: JSON with ranked conversations and verbatim snippets
    """
    if __request__ is None:
        return _error('Request context not available')
    if not __user__:
        return _error('User context not available')

    try:
        user = UserModel(**__user__)
        tz = user_timezone(user)
        terms = normalize_keywords(keywords, query)
        if not terms:
            return _error('No usable search terms. Pass literal `keywords` of at least two characters.')

        scope, chat_scopes = await _history_context(__request__, user, __metadata__, __model__)
        try:
            count = max(1, min(int(count or 8), 20))
        except (TypeError, ValueError):
            count = 8

        results, searched = await search_conversations(
            user.id,
            scope=scope,
            chat_scopes=chat_scopes,
            keywords=terms,
            exclude_chat_id=__chat_id__,
            start_ts=parse_date(start_date, tz),
            end_ts=parse_date(end_date, tz, end_of_day=True),
            count=count,
            folder_id=(
                await current_folder_id(__chat_id__, user.id, __metadata__)
                if await folder_priority_enabled()
                else None
            ),
        )

        payload = {
            'keywords': terms,
            'conversations_searched': searched,
            'results': [
                {
                    'conversation_id': result['chat_id'],
                    'title': result['title'],
                    'date': format_ts(result['timestamp'], tz),
                    'url': f'/c/{result["chat_id"]}',
                    'matched_keywords': result['matched_keywords'],
                    **({'same_folder': True} if result.get('same_folder') else {}),
                    'snippets': [
                        {
                            'date': format_ts(snippet['timestamp'], tz),
                            'user': snippet['text'],
                            **({'assistant': snippet['reply']} if snippet.get('reply') else {}),
                        }
                        for snippet in result['snippets']
                    ],
                }
                for result in results
            ],
        }
        if not results:
            payload['hint'] = 'No conversation matched. Try other literal keywords, synonyms, or the other language.'
        return JSONCodec.dumps(payload, ensure_ascii=False)
    except Exception as e:
        log.exception(f'personal_context_search error: {e}')
        return _error(str(e))


async def personal_context_open(
    conversation_id: str,
    focus: str = '',
    __request__: Request = None,
    __user__: dict = None,
    __metadata__: dict = None,
    __model__: dict = None,
) -> str:
    """
    Read one of the user's past conversations, after personal_context_search has found it.

    Long conversations are trimmed. Pass `focus` (a keyword or short phrase) to get the part of the
    conversation around it; without it you get how the conversation started and how it ended.

    :param conversation_id: The conversation_id from a personal_context_search result
    :param focus: Optional keyword or phrase to centre the excerpt on
    :return: JSON with the conversation title, dates and messages
    """
    if __request__ is None:
        return _error('Request context not available')
    if not __user__:
        return _error('User context not available')

    try:
        user = UserModel(**__user__)
        tz = user_timezone(user)
        scope, chat_scopes = await _history_context(__request__, user, __metadata__, __model__)
        conversation = await read_conversation(
            user.id,
            (conversation_id or '').strip(),
            scope=scope,
            chat_scopes=chat_scopes,
            focus=focus or '',
        )
        if conversation is None:
            return _error('Conversation not found')

        return JSONCodec.dumps(
            {
                'conversation_id': conversation['chat_id'],
                'title': conversation['title'],
                'started': format_ts(conversation['created_at'], tz, '%Y-%m-%d %H:%M'),
                'last_active': format_ts(conversation['updated_at'], tz, '%Y-%m-%d %H:%M'),
                'url': f'/c/{conversation["chat_id"]}',
                'messages': [
                    {
                        'role': message['role'],
                        'time': format_ts(message['timestamp'], tz, '%Y-%m-%d %H:%M'),
                        'content': message['text'],
                    }
                    for message in conversation['messages']
                ],
                'total_messages': conversation['total_messages'],
                'omitted_messages': conversation['omitted_messages'],
            },
            ensure_ascii=False,
        )
    except Exception as e:
        log.exception(f'personal_context_open error: {e}')
        return _error(str(e))


async def search_memories(
    query: str = '',
    count: int = 8,
    __request__: Request = None,
    __user__: dict = None,
    __metadata__: dict = None,
    __model__: dict = None,
) -> str:
    """
    Look up stored memories about the user by keyword. Only a few are recalled automatically each
    turn; use this when you need one that was not.

    :param query: Keywords to look for, separated by spaces. Empty returns the most recently updated memories.
    :param count: Maximum number of memories to return (default 8)
    :return: JSON list of matching memories with the dates they were saved and last updated
    """
    if __request__ is None:
        return _error('Request context not available')

    try:
        user = UserModel(**__user__) if __user__ else None
        if user is None:
            return _error('User context not available')

        scopes = visible_scopes(model_scope(_tool_model(__request__, __metadata__, __model__)))
        tz = user_timezone(user)
        memories = [
            memory
            for memory in await Memories.get_memories_by_user_id(user.id) or []
            if not is_profile_memory(memory) and memory_scope(memory) in scopes
        ]

        terms = normalize_keywords(None, query or '')
        whole = _WS_RE.sub(' ', query or '').strip().lower()

        def relevance(memory) -> int:
            if not whole:
                return 1
            text = memory_label(memory).lower()
            return (len(terms) + 1 if whole in text else 0) + sum(term in text for term in terms)

        ranked = sorted(
            ((relevance(memory), memory.updated_at or 0, memory) for memory in memories),
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )
        try:
            count = max(1, min(int(count or 8), 50))
        except (TypeError, ValueError):
            count = 8

        return JSONCodec.dumps(
            [
                {
                    'type': memory.type,
                    'content': memory_label(memory),
                    'saved': format_ts(memory.created_at, tz),
                    'updated': format_ts(memory.updated_at, tz),
                }
                for score, _, memory in ranked[:count]
                if score > 0
            ],
            ensure_ascii=False,
        )
    except Exception as e:
        log.exception(f'search_memories error: {e}')
        return _error(str(e))


async def personal_context_tools(model: dict | None) -> list | None:
    """Memory tools for this model, or None when the personal context layer is switched off."""
    if not await personal_context_enabled():
        return None

    tools = []
    # A model whose memories are written by the post-chat extractor does not also write them itself.
    if model_layer_enabled(model, 'bio', model_extractor_config(model) is None):
        tools.append(bio)
    if model_scope(model) != GLOBAL_SCOPE:
        tools.append(search_memories)
    return tools


async def personal_history_tools(model: dict | None) -> list | None:
    """Chat-history tools for this model, or None when the personal context layer is switched off.

    While the layer is on, the stock chat tools are never offered: they search and open every
    conversation regardless of scope. A model gets the scoped tools or none.
    """
    if not await personal_context_enabled():
        return None

    history_search = await Config.get('memories.personal_context.history_search.enable', True)
    if (history_search is None or history_search) and model_layer_enabled(model, 'history_search'):
        return [personal_context_search, personal_context_open]
    return []

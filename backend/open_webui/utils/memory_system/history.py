"""Past conversations as a memory source: recent content and on-demand search.

Everything here reads ``chat`` and ``chat_message`` only. Search is purely lexical, so it
never calls an embedding model; the caller supplies the keywords.

Conversations are partitioned by scope: a conversation held with a model that has a
private memory scope belongs to that scope, every other conversation is global.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from open_webui.utils.memory_system.scope import GLOBAL_SCOPE, model_scope, normalize_scope

log = logging.getLogger(__name__)

_DETAILS_RE = re.compile(r'<details\b[^>]*>.*?</details>', re.S | re.I)
_MEMORY_CONTEXT_RE = re.compile(r'<memory_context[^>]*>.*?</memory_context>', re.S)
_WS_RE = re.compile(r'\s+')
_TERM_RE = re.compile(r'[a-z0-9][a-z0-9._+#-]+|[㐀-鿿぀-ヿ]+')
_CJK_RE = re.compile(r'[㐀-鿿぀-ヿ]')

MAX_KEYWORDS = 16
SNIPPET_CHARS = 320
REPLY_CHARS = 300
CORPUS_TTL_SECONDS = 120

CHAT_SCOPE_META_KEY = 'memory_scope'

# Fork: conversations filed in the same folder as the current one come first, the way ChatGPT puts
# the chats of a project first. The first two bound their part of the recent content; the third
# multiplies their search score.
FOLDER_RECENT_MAX_CHATS = 10
FOLDER_RECENT_SHARE = 0.5
FOLDER_SEARCH_BOOST = 1.5
RECENT_FOLDER_LABEL = (
    'From the same folder as this conversation, newest first. They can be older than the rest and '
    'are more likely to relate to this conversation:'
)
RECENT_OTHER_LABEL = 'Other recent conversations, newest first:'

# user_id -> (fingerprint, loaded_at, messages, chats)
_corpus_cache: dict[str, tuple[tuple, float, list, dict]] = {}


# ---------------------------------------------------------------------------
# Text and time helpers
# ---------------------------------------------------------------------------


def message_text(content) -> str:
    """Plain text of a stored message content (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get('type') in {'text', 'input_text', 'output_text'}:
                parts.append(str(item.get('text') or ''))
        return '\n'.join(part for part in parts if part)
    return ''


def clean_text(text: str, *, assistant: bool = False) -> str:
    text = _MEMORY_CONTEXT_RE.sub('', text or '')
    if assistant:
        # Reasoning and tool output are folded into <details> blocks; they are not the reply.
        text = _DETAILS_RE.sub('', text)
    return _WS_RE.sub(' ', text).strip()


def clip(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + '…'


def bare_message_id(message_id: str, chat_id: str) -> str:
    """Message rows are keyed ``<chat_id>-<message_id>``; parent and current pointers hold the bare id."""
    prefix = f'{chat_id}-'
    return message_id[len(prefix) :] if message_id and message_id.startswith(prefix) else message_id


def to_seconds(value) -> int:
    """Timestamps are stored in seconds; tolerate milliseconds and nanoseconds."""
    try:
        ts = int(value or 0)
    except (TypeError, ValueError):
        return 0
    if ts > 10**16:
        return ts // 10**9
    if ts > 10**11:
        return ts // 10**3
    return ts


def user_timezone(user) -> ZoneInfo | timezone:
    name = getattr(user, 'timezone', None) if not isinstance(user, dict) else user.get('timezone')
    if name:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return timezone.utc


def format_ts(ts, tz, fmt: str = '%Y-%m-%d') -> str:
    seconds = to_seconds(ts)
    if not seconds:
        return ''
    return datetime.fromtimestamp(seconds, tz).strftime(fmt)


def parse_date(value: str | None, tz, *, end_of_day: bool = False) -> int | None:
    value = (value or '').strip()
    if not value:
        return None
    try:
        day = datetime.strptime(value[:10], '%Y-%m-%d').replace(tzinfo=tz)
    except ValueError:
        return None
    if end_of_day:
        # One second before the next local midnight; a day is not always 86400 seconds long.
        return int((day + timedelta(days=1)).timestamp()) - 1
    return int(day.timestamp())


# ---------------------------------------------------------------------------
# Scope of a conversation
# ---------------------------------------------------------------------------


async def private_model_scopes(request) -> dict[str, str]:
    """model id -> private scope, for every model configured with one (active or not)."""
    scopes: dict[str, str] = {}
    try:
        models = getattr(request.app.state, 'MODELS', None) or {}
        for model_id, model in models.items():
            scope = model_scope(model)
            if scope != GLOBAL_SCOPE:
                scopes[model_id] = scope
    except Exception as e:
        log.debug('Could not read loaded models for memory scopes: %s', e)

    # Stored models include inactive ones, whose old conversations keep their scope. A failure here
    # is not swallowed: without the full map a private conversation would be taken for a global one.
    from open_webui.models.models import Models

    for row in await Models.get_all_models():
        meta = row.meta.model_dump() if hasattr(row.meta, 'model_dump') else (row.meta or {})
        config = meta.get('memory_system') if isinstance(meta, dict) else None
        scope = normalize_scope((config or {}).get('scope')) if isinstance(config, dict) else GLOBAL_SCOPE
        if scope != GLOBAL_SCOPE:
            scopes[row.id] = scope

    return scopes


async def private_chat_scopes(user_id: str, model_scopes: dict[str, str]) -> dict[str, str]:
    """chat id -> private scope.

    A conversation is private when it carries a scope of its own (``chat.meta.memory_scope``,
    written the first time a scoped model answers in it, so it survives the model being deleted
    or reconfigured) or when it includes a reply from a model that has a private scope now.
    """
    from open_webui.internal.db import get_async_db_context
    from open_webui.models.chat_messages import ChatMessage
    from open_webui.models.chats import Chat
    from sqlalchemy import select

    scopes: dict[str, str] = {}
    async with get_async_db_context() as db:
        result = await db.execute(select(Chat.id, Chat.meta).where(Chat.user_id == user_id))
        owned = set()
        for chat_id, meta in result.all():
            owned.add(chat_id)
            scope = normalize_scope(meta.get(CHAT_SCOPE_META_KEY)) if isinstance(meta, dict) else GLOBAL_SCOPE
            if scope != GLOBAL_SCOPE:
                scopes[chat_id] = scope

        if model_scopes:
            # No user filter on the messages: a reply counts whoever asked for it, and filtering by
            # model alone uses the model index.
            result = await db.execute(
                select(ChatMessage.chat_id, ChatMessage.model_id)
                .where(ChatMessage.model_id.in_(list(model_scopes)))
                .distinct()
                .order_by(ChatMessage.chat_id, ChatMessage.model_id)
            )
            for chat_id, model_id in result.all():
                if chat_id in owned:
                    scopes.setdefault(chat_id, model_scopes[model_id])
    return scopes


async def current_memory_exclusion(chat_id: str | None) -> bool | None:
    # Fork: None means a saved source disappeared; never authorize a write from it.
    from open_webui.models.chats import Chats
    from open_webui.utils.chat_id import is_saved_chat_id

    return await Chats.get_memory_excluded(chat_id) if is_saved_chat_id(chat_id) else False


async def current_folder_id(chat_id: str | None, user_id: str, metadata: dict | None = None) -> str | None:
    """Folder of the conversation being answered, if it is filed in one."""
    from open_webui.models.chats import Chats
    from open_webui.utils.chat_id import is_saved_chat_id

    folder_id = await Chats.get_chat_folder_id(chat_id, user_id) if is_saved_chat_id(chat_id) else None
    # A conversation without a row of its own (a temporary one) names its folder in the request.
    # The id is only ever matched against the user's own conversations.
    if not folder_id and isinstance(metadata, dict):
        folder_id = metadata.get('folder_id')
    return folder_id if isinstance(folder_id, str) and folder_id else None


def invalidate_corpus(user_id: str) -> None:
    _corpus_cache.pop(user_id, None)


async def mark_chat_scope(chat_id: str | None, user_id: str, scope: str) -> bool:
    """Record on a saved conversation that it belongs to a private scope. Returns True when it changed."""
    from open_webui.utils.chat_id import is_saved_chat_id

    if scope == GLOBAL_SCOPE or not is_saved_chat_id(chat_id):
        return False

    from open_webui.models.chats import Chats

    async with Chats._chat_transaction(chat_id) as (_, chat):
        if chat is None or chat.user_id != user_id:
            return False
        meta = chat.meta if isinstance(chat.meta, dict) else {}
        if meta.get(CHAT_SCOPE_META_KEY):
            # The first private scope to answer in a conversation keeps it.
            return False
        chat.meta = {**meta, CHAT_SCOPE_META_KEY: scope}
        return True


def chat_in_scope(chat_id: str, scope: str, chat_scopes: dict[str, str]) -> bool:
    return chat_scopes.get(chat_id, GLOBAL_SCOPE) == scope


# ---------------------------------------------------------------------------
# Recent conversation content
# ---------------------------------------------------------------------------


async def recent_conversations(
    user_id: str,
    *,
    scope: str,
    chat_scopes: dict[str, str],
    exclude_chat_id: str | None = None,
    max_chats: int = 30,
    days: int = 14,
    now: float | None = None,
    folder_id: str | None = None,
    folder_max_chats: int = FOLDER_RECENT_MAX_CHATS,
) -> list[dict]:
    """Most recently active conversations in this scope with the user's own messages.

    With ``folder_id``, the conversations of that folder come first, marked ``same_folder``. They
    are taken newest first without the day limit: work filed together is often picked up again
    after weeks.
    """
    from open_webui.internal.db import get_async_db_context
    from open_webui.models.chat_messages import ChatMessage
    from open_webui.models.chats import Chat, memory_source_visible
    from sqlalchemy import select

    cutoff = int((now or time.time()) - days * 86400)
    # Filter by scope in the query, before the limit: otherwise a busy scope would fill the page
    # and hide the conversations of a quiet one.
    if scope == GLOBAL_SCOPE:
        in_scope = Chat.id.notin_(list(chat_scopes)) if chat_scopes else None
    else:
        in_scope = Chat.id.in_([chat_id for chat_id, value in chat_scopes.items() if value == scope])
    conditions = [Chat.user_id == user_id, memory_source_visible()]
    if exclude_chat_id:
        conditions.append(Chat.id != exclude_chat_id)
    if in_scope is not None:
        conditions.append(in_scope)

    async with get_async_db_context() as db:
        columns = select(Chat.id, Chat.title, Chat.updated_at).order_by(Chat.updated_at.desc())
        filed = []
        if folder_id and folder_max_chats > 0:
            result = await db.execute(columns.where(*conditions, Chat.folder_id == folder_id).limit(folder_max_chats))
            filed = result.all()
        filed_ids = [row[0] for row in filed]
        if filed_ids:
            conditions.append(Chat.id.notin_(filed_ids))
        result = await db.execute(columns.where(*conditions, Chat.updated_at >= cutoff).limit(max_chats))
        chats = []
        for chat_id, title, updated_at in [*filed, *result.all()]:
            chats.append(
                {
                    'id': chat_id,
                    'title': title or '',
                    'timestamp': to_seconds(updated_at),
                    'messages': [],
                    'same_folder': chat_id in filed_ids,
                }
            )

        if not chats:
            return []

        by_id = {chat['id']: chat for chat in chats}
        result = await db.execute(
            select(ChatMessage.chat_id, ChatMessage.content, ChatMessage.created_at)
            .where(ChatMessage.chat_id.in_(list(by_id)), ChatMessage.role == 'user')
            .order_by(ChatMessage.created_at)
        )
        for chat_id, content, created_at in result.all():
            text = clean_text(message_text(content))
            if not text:
                continue
            chat = by_id[chat_id]
            if chat['messages'] and chat['messages'][-1] == text:
                continue
            chat['messages'].append(text)
            chat['timestamp'] = max(chat['timestamp'], to_seconds(created_at))

    conversations = [chat for chat in chats if chat['messages']]
    conversations.sort(key=lambda chat: (chat['same_folder'], chat['timestamp']), reverse=True)
    return conversations


def render_recent_conversations(
    conversations: list[dict],
    tz,
    *,
    char_limit: int = 6000,
    message_chars: int = 280,
    max_messages: int = 5,
    folder_share: float = FOLDER_RECENT_SHARE,
) -> list[str]:
    """One line per conversation: ``- 2026-11-29T21:03 title:||||message||||message``.

    Conversations marked ``same_folder`` are listed first under a label of their own and get at
    most ``folder_share`` of the budget; the others then follow under a second label.
    """

    def fit(chats: list[dict], budget: int) -> list[str]:
        lines: list[str] = []
        used = 0
        for chat in chats:
            messages = chat['messages']
            if len(messages) > max_messages:
                # Keep how the conversation opened and where it ended up.
                messages = [messages[0], *messages[-(max_messages - 1) :]]
            body = '||||'.join(clip(message, message_chars) for message in messages)
            line = f'- {format_ts(chat["timestamp"], tz, "%Y-%m-%dT%H:%M")} {clip(chat["title"], 80)}:||||{body}'
            if lines and used + len(line) + 1 > budget:
                break
            lines.append(clip(line, budget))
            used += len(line) + 1
        return lines

    filed = [chat for chat in conversations if chat.get('same_folder')]
    others = [chat for chat in conversations if not chat.get('same_folder')]
    if not filed:
        return fit(others, char_limit)
    filed_lines = fit(filed, max(1, int(char_limit * folder_share)))
    other_lines = fit(others, max(1, char_limit - sum(len(line) + 1 for line in filed_lines)))
    return [RECENT_FOLDER_LABEL, *filed_lines, *([RECENT_OTHER_LABEL, *other_lines] if other_lines else [])]


# ---------------------------------------------------------------------------
# Search over past conversations
# ---------------------------------------------------------------------------


def fallback_terms(query: str) -> list[str]:
    """Search terms from free text, for callers that supplied no keywords."""
    terms: list[str] = []
    for token in _TERM_RE.findall((query or '').lower()):
        if _CJK_RE.match(token):
            if len(token) <= 4:
                candidates = [token]
            else:
                candidates = [token[idx : idx + 2] for idx in range(len(token) - 1)]
        else:
            candidates = [token]
        for candidate in candidates:
            if len(candidate) >= 2 and candidate not in terms:
                terms.append(candidate)
    return terms[: MAX_KEYWORDS * 2]


def normalize_keywords(keywords, query: str = '') -> list[str]:
    terms: list[str] = []
    if isinstance(keywords, str):
        keywords = re.split(r'[,，、;；\n]+', keywords)
    for keyword in keywords or []:
        term = _WS_RE.sub(' ', str(keyword or '')).strip().lower()
        if len(term) >= 2 and term not in terms:
            terms.append(term)
    if not terms:
        terms = fallback_terms(query)
    return terms[:MAX_KEYWORDS] if keywords else terms


def _snippet(text: str, lowered: str, terms: list[str]) -> str:
    if len(text) <= SNIPPET_CHARS:
        return text
    position = min((lowered.find(term) for term in terms if term in lowered), default=0)
    start = max(0, position - SNIPPET_CHARS // 3)
    end = min(len(text), start + SNIPPET_CHARS)
    start = max(0, end - SNIPPET_CHARS)
    return ('…' if start else '') + text[start:end].strip() + ('…' if end < len(text) else '')


def rank_conversations(
    messages: list[tuple],
    chats: dict[str, dict],
    keywords: list[str],
    *,
    count: int = 8,
    start_ts: int | None = None,
    end_ts: int | None = None,
    now: float | None = None,
    snippets_per_chat: int = 3,
    preferred: frozenset[str] = frozenset(),
    boost: float = FOLDER_SEARCH_BOOST,
) -> list[dict]:
    """Rank conversations by keyword evidence in the user's own messages and in titles.

    ``messages`` are ``(message_id, chat_id, created_at, text, lowered_text)`` tuples.
    A keyword counts more the fewer conversations contain it, so supplying several
    alternative spellings or translations of the same idea is cheap.

    ``preferred`` conversations (those of the current folder) have their score multiplied by
    ``boost`` and are marked ``same_folder``. They still need a keyword match to appear, and a
    clearly better match elsewhere still ranks above them.
    """
    if not keywords:
        return []

    now = now or time.time()
    chat_terms: dict[str, dict[str, int]] = {}
    chat_hits: dict[str, list[tuple[int, set[str]]]] = {}
    chats_seen: dict[str, int] = {}  # chat id -> time of its latest message inside the date range

    for index, (_, chat_id, created_at, _, lowered) in enumerate(messages):
        if chat_id not in chats:
            continue
        if start_ts is not None and created_at < start_ts:
            continue
        if end_ts is not None and created_at > end_ts:
            continue
        chats_seen[chat_id] = max(chats_seen.get(chat_id, 0), created_at)
        matched = {term for term in keywords if term in lowered}
        if not matched:
            continue
        counts = chat_terms.setdefault(chat_id, {})
        for term in matched:
            counts[term] = counts.get(term, 0) + lowered.count(term)
        chat_hits.setdefault(chat_id, []).append((index, matched))

    title_terms: dict[str, set[str]] = {}
    for chat_id in chats_seen:
        title = (chats[chat_id].get('title') or '').lower()
        matched = {term for term in keywords if term in title}
        if matched:
            title_terms[chat_id] = matched

    total = max(1, len(chats_seen))
    frequency: dict[str, int] = {}
    for chat_id in chats_seen:
        for term in set(chat_terms.get(chat_id, {})) | title_terms.get(chat_id, set()):
            frequency[term] = frequency.get(term, 0) + 1
    weight = {term: math.log(1 + total / (1 + frequency.get(term, 0))) for term in keywords}

    ranked = []
    for chat_id in set(chat_terms) | set(title_terms):
        counts = chat_terms.get(chat_id, {})
        matched = set(counts) | title_terms.get(chat_id, set())
        score = sum(weight[term] * (1 + math.log(1 + tf)) for term, tf in counts.items())
        score += sum(0.6 * weight[term] for term in title_terms.get(chat_id, set()))
        score *= 1 + 0.5 * len(matched) / len(keywords)
        if chat_id in preferred:
            score *= boost
        latest = max((messages[index][2] for index, _ in chat_hits.get(chat_id, [])), default=chats_seen[chat_id])
        age_days = max(0.0, (now - latest) / 86400)
        score += 0.05 * math.exp(-age_days / 180)
        ranked.append((score, latest, chat_id, matched))

    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

    results = []
    for score, latest, chat_id, matched in ranked[: max(1, min(count or 8, 20))]:
        hits = sorted(
            chat_hits.get(chat_id, []),
            key=lambda hit: (sum(weight[term] for term in hit[1]), messages[hit[0]][2]),
            reverse=True,
        )[:snippets_per_chat]
        hits.sort(key=lambda hit: messages[hit[0]][2])
        snippets = []
        for index, terms in hits:
            message_id, _, created_at, text, lowered = messages[index]
            ordered = sorted(terms, key=lambda term: weight[term], reverse=True)
            snippets.append(
                {'message_id': message_id, 'timestamp': created_at, 'text': _snippet(text, lowered, ordered)}
            )
        results.append(
            {
                'chat_id': chat_id,
                'title': chats[chat_id].get('title') or '',
                'timestamp': latest,
                'score': round(score, 3),
                'matched_keywords': sorted(matched, key=keywords.index),
                'snippets': snippets,
                **({'same_folder': True} if chat_id in preferred else {}),
            }
        )
    return results


def _build_corpus(chat_rows: list, message_rows: list) -> tuple[list[tuple], dict[str, dict]]:
    chats = {
        chat_id: {'title': title or '', 'updated_at': to_seconds(updated_at)}
        for chat_id, title, updated_at in chat_rows
    }
    messages = []
    for message_id, chat_id, created_at, content in message_rows:
        if chat_id not in chats:
            continue
        text = clean_text(message_text(content))
        if text:
            messages.append((message_id, chat_id, to_seconds(created_at), text, text.lower()))
    return messages, chats


async def load_corpus(user_id: str) -> tuple[list[tuple], dict[str, dict]]:
    """The user's own messages and chat titles from conversations that are not archived.

    A full pass over the user's messages is cheap (tens of thousands of short rows) and keeps the
    search independent of the database engine and of any index. The result is cached briefly and
    dropped as soon as the set of conversations or messages changes, so a deleted conversation
    never outlives its row.
    """
    from open_webui.internal.db import get_async_db_context
    from open_webui.models.chat_messages import ChatMessage
    from open_webui.models.chats import Chat, memory_excluded_column, memory_source_visible
    from sqlalchemy import func, select

    async with get_async_db_context() as db:
        chat_stats = (
            await db.execute(select(func.count(Chat.id), func.max(Chat.updated_at)).where(Chat.user_id == user_id))
        ).first()
        message_stats = (
            await db.execute(
                select(func.count(ChatMessage.id), func.max(ChatMessage.created_at)).where(
                    ChatMessage.user_id == user_id
                )
            )
        ).first()
        excluded = await db.scalars(select(Chat.id).where(Chat.user_id == user_id, memory_excluded_column()))
        fingerprint = (tuple(chat_stats), tuple(message_stats), frozenset(excluded))

        cached = _corpus_cache.get(user_id)
        if cached and cached[0] == fingerprint and time.time() - cached[1] < CORPUS_TTL_SECONDS:
            return cached[2], cached[3]

        chat_rows = (
            await db.execute(
                select(Chat.id, Chat.title, Chat.updated_at).where(Chat.user_id == user_id, memory_source_visible())
            )
        ).all()
        message_rows = (
            await db.execute(
                select(ChatMessage.id, ChatMessage.chat_id, ChatMessage.created_at, ChatMessage.content)
                .join(Chat, Chat.id == ChatMessage.chat_id)
                .where(
                    Chat.user_id == user_id, memory_source_visible(),
                    ChatMessage.user_id == user_id, ChatMessage.role == 'user',
                )
                .order_by(ChatMessage.created_at)
            )
        ).all()

    messages, chats = await asyncio.to_thread(_build_corpus, chat_rows, message_rows)
    _corpus_cache.clear()
    _corpus_cache[user_id] = (fingerprint, time.time(), messages, chats)
    return messages, chats


async def _attach_replies(results: list[dict]) -> None:
    """Add the opening of the assistant's reply to each matched user message."""
    wanted = {
        (result['chat_id'], bare_message_id(snippet['message_id'], result['chat_id'])): snippet
        for result in results
        for snippet in result['snippets']
    }
    if not wanted:
        return

    from open_webui.internal.db import get_async_db_context
    from open_webui.models.chat_messages import ChatMessage
    from sqlalchemy import select

    async with get_async_db_context() as db:
        result = await db.execute(
            select(ChatMessage.chat_id, ChatMessage.parent_id, ChatMessage.content)
            .where(
                ChatMessage.chat_id.in_(list({chat_id for chat_id, _ in wanted})),
                ChatMessage.parent_id.in_(list({parent_id for _, parent_id in wanted})),
                ChatMessage.role == 'assistant',
            )
            .order_by(ChatMessage.created_at)
        )
        for chat_id, parent_id, content in result.all():
            snippet = wanted.get((chat_id, parent_id))
            if snippet is None:
                continue
            text = clean_text(message_text(content), assistant=True)
            if text:
                # Later rows are regenerations: the newest reply wins.
                snippet['reply'] = clip(text, REPLY_CHARS)


async def search_conversations(
    user_id: str,
    *,
    scope: str,
    chat_scopes: dict[str, str],
    keywords: list[str],
    exclude_chat_id: str | None = None,
    start_ts: int | None = None,
    end_ts: int | None = None,
    count: int = 8,
    folder_id: str | None = None,
) -> tuple[list[dict], int]:
    """Return ``(results, number_of_conversations_searched)``.

    With ``folder_id``, conversations of that folder rank higher.
    """
    messages, chats = await load_corpus(user_id)
    visible = {
        chat_id: chat
        for chat_id, chat in chats.items()
        if chat_id != exclude_chat_id and chat_in_scope(chat_id, scope, chat_scopes)
    }
    preferred = frozenset()
    if folder_id:
        from open_webui.models.chats import Chats

        # Read for every search, not cached with the corpus: moving a conversation changes no timestamp.
        filed = await Chats.get_chat_ids_by_user_id_and_folder_id(user_id, folder_id)
        preferred = frozenset(chat_id for chat_id in filed if chat_id in visible)
    results = await asyncio.to_thread(
        rank_conversations,
        messages,
        visible,
        keywords,
        count=count,
        start_ts=start_ts,
        end_ts=end_ts,
        preferred=preferred,
    )
    await _attach_replies(results)
    return results, len(visible)


async def read_conversation(
    user_id: str,
    chat_id: str,
    *,
    scope: str,
    chat_scopes: dict[str, str],
    focus: str = '',
    max_chars: int = 9000,
    user_chars: int = 1200,
    assistant_chars: int = 2000,
) -> dict | None:
    """The current branch of one past conversation, trimmed to a budget.

    Returns None when the conversation does not exist, is not the user's, or is outside
    the caller's scope.
    """
    from open_webui.internal.db import get_async_db_context
    from open_webui.models.chat_messages import ChatMessage
    from open_webui.models.chats import Chat, memory_source_visible
    from sqlalchemy import select

    async with get_async_db_context() as db:
        result = await db.execute(
            select(Chat.id, Chat.title, Chat.created_at, Chat.updated_at, Chat.current_message_id).where(
                Chat.id == chat_id, Chat.user_id == user_id, memory_source_visible()
            )
        )
        chat = result.first()
        if not chat or not chat_in_scope(chat_id, scope, chat_scopes):
            return None

        result = await db.execute(
            select(
                ChatMessage.id, ChatMessage.parent_id, ChatMessage.role, ChatMessage.content, ChatMessage.created_at
            )
            .where(ChatMessage.chat_id == chat_id, ChatMessage.role.in_(['user', 'assistant']))
            .order_by(ChatMessage.created_at)
        )
        rows = result.all()

    by_id = {bare_message_id(row[0], chat_id): row for row in rows}
    branch = []
    current = chat[4]
    seen = set()
    while current and current in by_id and current not in seen:
        seen.add(current)
        branch.append(by_id[current])
        current = by_id[current][1]
    branch.reverse()
    if not branch:
        branch = rows

    focus_terms = _focus_terms(focus)
    items = []
    for _, _, role, content, created_at in branch:
        text = clean_text(message_text(content), assistant=role == 'assistant')
        if not text:
            continue
        limit = assistant_chars if role == 'assistant' else user_chars
        items.append(
            {
                'role': role,
                'timestamp': to_seconds(created_at),
                # Cut around the focus, so that a match deep inside a long message survives the cut.
                'text': clip_around(text, limit, focus_terms),
            }
        )

    total = len(items)
    kept = _fit_messages(items, focus, max_chars)
    return {
        'chat_id': chat[0],
        'title': chat[1] or '',
        'created_at': to_seconds(chat[2]),
        'updated_at': to_seconds(chat[3]),
        'messages': kept,
        'total_messages': total,
        'omitted_messages': total - len(kept),
    }


def _focus_terms(focus: str) -> list[str]:
    """The focus as given, then the terms it breaks into."""
    whole = _WS_RE.sub(' ', focus or '').strip().lower()
    if not whole:
        return []
    return [whole, *(term for term in fallback_terms(whole) if term != whole)]


def clip_around(text: str, limit: int, terms: list[str]) -> str:
    """Clip to ``limit`` characters, keeping the first of ``terms`` found in the text in view."""
    if len(text) <= limit:
        return text
    lowered = text.lower()
    position = next((lowered.find(term) for term in terms if term in lowered), -1)
    if position < limit * 2 // 3:
        return clip(text, limit)
    start = max(0, position - limit // 3)
    end = min(len(text), start + limit)
    start = max(0, end - limit)
    return '…' + text[start:end].strip() + ('…' if end < len(text) else '')


def _fit_messages(items: list[dict], focus: str, max_chars: int) -> list[dict]:
    if sum(len(item['text']) for item in items) <= max_chars:
        return items

    terms = _focus_terms(focus)
    anchor = None
    if terms:
        whole, parts = terms[0], terms[1:]
        for index, item in enumerate(items):
            lowered = item['text'].lower()
            if whole in lowered or (parts and sum(term in lowered for term in parts) * 2 >= len(parts)):
                anchor = index
                break

    if anchor is None:
        # No focus: keep how it started and, mostly, how it ended.
        order = [0, *range(len(items) - 1, 0, -1)]
    else:
        order = [anchor]
        for step in range(1, len(items)):
            for index in (anchor + step, anchor - step):
                if 0 <= index < len(items):
                    order.append(index)

    chosen: set[int] = set()
    used = 0
    for index in order:
        size = len(items[index]['text'])
        if chosen and used + size > max_chars:
            if anchor is None:
                break
            continue
        chosen.add(index)
        used += size
    return [item for index, item in enumerate(items) if index in chosen]

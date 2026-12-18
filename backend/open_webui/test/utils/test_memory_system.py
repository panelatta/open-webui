import asyncio
import json
import sqlite3
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from open_webui.utils.memory_system import context, dream, history, scope, tools


@pytest.fixture(autouse=True)
def own_conversation(monkeypatch):
    """The conversations in these tests are the caller's own ordinary ones (no chat table here)."""
    from unittest.mock import AsyncMock as _AsyncMock

    from open_webui.utils.memory_system import collaboration

    monkeypatch.setattr(collaboration, 'private_context_allowed', _AsyncMock(return_value=True))


DAY = 86400
NOW = 1_800_000_000


def _memory(memory_id, content, *, path=None, memory_type='user', created_at=NOW, meta=None):
    return SimpleNamespace(
        id=memory_id,
        content=content,
        path=path,
        type=memory_type,
        meta=meta,
        created_at=created_at,
        updated_at=created_at,
    )


def _model(**memory_system):
    return {'id': 'm', 'info': {'meta': {'memory_system': memory_system} if memory_system else {}}}


PASTOR = _model(scope='pastor', extractor={'enabled': True})
PLAIN = _model()


# --- scope ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    'path, expected',
    [
        (None, ('global', False, '')),
        ('', ('global', False, '')),
        ('work/tools', ('global', False, 'work/tools')),
        ('profile/工作', ('global', True, '工作')),
        ('profile', ('global', True, '')),
        ('@pastor', ('pastor', False, '')),
        ('@Pastor/family', ('pastor', False, 'family')),
        ('@pastor/profile/信仰', ('pastor', True, '信仰')),
        ('@', ('_invalid', False, '')),
        ('@bad name/x', ('_invalid', False, 'x')),
        ('pastor/notes', ('global', False, 'pastor/notes')),
        ('@global/notes', ('_invalid', False, 'notes')),
    ],
)
def test_split_memory_path(path, expected):
    assert scope.split_memory_path(path) == expected


def test_malformed_scope_marker_is_never_global_and_never_a_model_scope():
    assert scope.memory_scope(_memory('x', 'c', path='@bad name')) not in scope.visible_scopes('global')
    assert scope.normalize_scope('_invalid') == 'global'


@pytest.mark.parametrize(
    'value, expected',
    [('pastor', 'pastor'), ('@Pastor ', 'pastor'), ('', 'global'), (None, 'global'), ('global', 'global'), ('a b', 'global')],
)
def test_normalize_scope(value, expected):
    assert scope.normalize_scope(value) == expected


def test_model_configuration():
    assert scope.model_scope(PASTOR) == 'pastor'
    assert scope.model_scope(PLAIN) == 'global'
    assert scope.model_scope(None) == 'global'
    assert scope.model_extractor_config(PASTOR) == {'enabled': True}
    assert scope.model_extractor_config(_model(extractor=True)) == {}
    assert scope.model_extractor_config(_model(extractor={'enabled': False})) is None
    assert scope.model_extractor_config(PLAIN) is None
    assert scope.model_layer_enabled(_model(layers={'recent': False}), 'recent') is False
    assert scope.model_layer_enabled(PLAIN, 'recent') is True
    assert scope.scope_root_path('global') is None
    assert scope.scope_root_path('pastor') == '@pastor'
    assert scope.profile_path('global', '工作') == 'profile/工作'
    assert scope.profile_path('pastor', '信仰') == '@pastor/profile/信仰'


# --- selection and rendering ---------------------------------------------------------------

MEMORIES = [
    _memory('g2', 'User prefers concise answers.', created_at=NOW),
    _memory('g1', '[2024-10-14]. User works on databases.', created_at=NOW - 400 * DAY),
    _memory('p1', 'User leads a small group.', path='@pastor', created_at=NOW - DAY),
    _memory('pc', 'User prays in the morning.', path='@pastor', memory_type='context'),
    _memory('gc', 'User uses a Mac.', memory_type='context'),
    _memory('other', 'User plays chess.', path='@coach'),
    _memory('prof-b', '后端工程师', path='profile/02-工作', memory_type='context'),
    _memory('prof-a', '住在新加坡', path='profile/01-基本情况', memory_type='context'),
    _memory('pprof', '每周参加聚会', path='@pastor/profile/信仰', memory_type='context'),
]


def test_saved_memories_are_scoped_and_oldest_first():
    assert [m.id for m in context.select_saved_memories(MEMORIES, 'global')] == ['g1', 'g2']
    assert [m.id for m in context.select_saved_memories(MEMORIES, 'pastor')] == ['g1', 'p1', 'g2']


def test_context_memories_are_scoped():
    assert set(context.select_context_memories(MEMORIES, 'global')) == {'gc'}
    assert set(context.select_context_memories(MEMORIES, 'pastor')) == {'gc', 'pc'}


def test_profile_sections_follow_scope_and_order():
    assert [m.id for m in context.select_profile_sections(MEMORIES, 'global')] == ['prof-a', 'prof-b']
    assert [m.id for m in context.select_profile_sections(MEMORIES, 'pastor')] == ['pprof']
    assert [m.id for m in context.select_profile_sections(MEMORIES, 'pastor', include_global=True)] == [
        'prof-a',
        'prof-b',
        'pprof',
    ]
    rendered = context.render_profile(context.select_profile_sections(MEMORIES, 'global'), 1000)
    assert rendered == '[基本情况]\n住在新加坡\n\n[工作]\n后端工程师'


def test_saved_memory_line_dates_without_doubling_an_existing_date():
    assert context.saved_memory_line(MEMORIES[1], timezone.utc) == '- [2024-10-14]. User works on databases.'
    assert context.saved_memory_line(MEMORIES[0], timezone.utc) == '- [2027-01-15] User prefers concise answers.'
    assert context.saved_memory_line(MEMORIES[2], timezone.utc).endswith('User leads a small group.')
    assert '@pastor' not in context.saved_memory_line(MEMORIES[2], timezone.utc)


def test_keep_newest_lines_drops_the_oldest_first():
    lines = ['- a' * 10, '- b' * 10, '- c' * 10]
    assert context.keep_newest_lines(lines, 70) == lines[1:]
    assert context.keep_newest_lines(lines, 10) == [lines[2][:10]]
    assert context.keep_newest_lines(lines, 1000) == lines


def _build(
    monkeypatch, model, *, sent='', memories=MEMORIES, recalled=(), conversations=(), config=None, excluded=False,
    folder=None, user=None,
):
    values = dict(context.DEFAULTS)
    values['memories.user_char_limit'] = 20000
    values.update(config or {})
    calls = SimpleNamespace(
        query=AsyncMock(return_value=SimpleNamespace(ids=[list(recalled)])),
        recent=AsyncMock(return_value=list(conversations)),
        mark=AsyncMock(return_value=True),
        folder=AsyncMock(return_value=folder),
    )

    async def get_many(*keys):
        return {key: values.get(key) for key in keys}

    monkeypatch.setattr(context.Config, 'get_many', get_many)
    monkeypatch.setattr(context.Memories, 'get_memories_by_user_id', AsyncMock(return_value=list(memories)))
    monkeypatch.setattr(context, 'private_model_scopes', AsyncMock(return_value={}))
    monkeypatch.setattr(context, 'private_chat_scopes', AsyncMock(return_value={}))
    monkeypatch.setattr(context, 'mark_chat_scope', calls.mark)
    monkeypatch.setattr(context, 'current_memory_exclusion', AsyncMock(return_value=excluded))
    monkeypatch.setattr(context, 'recent_conversations', calls.recent)
    monkeypatch.setattr(context, 'current_folder_id', calls.folder)
    import open_webui.routers.memories as memories_router

    monkeypatch.setattr(memories_router, 'query_memory', calls.query)

    request = SimpleNamespace(state=SimpleNamespace(metadata={'chat_id': 'current'}))
    user = user or SimpleNamespace(id='u1', timezone='UTC', role='admin')
    text = asyncio.run(
        context.build_personal_context(request, [{'role': 'user', 'content': 'hello'}], user, model, sent=sent)
    )
    return text, calls


RECENT = [{'id': 'c1', 'title': '备份方案', 'timestamp': NOW, 'messages': ['怎么备份数据库', '用挂载卷']}]


def test_full_context_for_a_global_model(monkeypatch):
    text, calls = _build(monkeypatch, PLAIN, recalled=['pc', 'gc', 'g1'], conversations=RECENT)

    assert text.startswith('<memory_context scope="global">\n') and text.endswith('\n</memory_context>')
    calls.mark.assert_not_awaited()
    assert calls.query.await_args.args[1].k == len(MEMORIES)
    saved, profile, relevant, recent = (
        text.index(context.SAVED_HEADING),
        text.index(context.PROFILE_HEADING),
        text.index(context.RELEVANT_HEADING),
        text.index(context.RECENT_HEADING),
    )
    assert saved < profile < relevant < recent
    assert '- [2027-01-15] User prefers concise answers.' in text
    assert '[工作]\n后端工程师' in text
    assert '- User uses a Mac.' in text
    assert '- 2027-01-15T08:00 备份方案:||||怎么备份数据库||||用挂载卷' in text
    for private in ('small group', 'prays in the morning', 'chess', '每周参加聚会'):
        assert private not in text
    assert calls.recent.await_args.kwargs['scope'] == 'global'
    assert calls.recent.await_args.kwargs['exclude_chat_id'] == 'current'


def test_full_context_for_a_scoped_model(monkeypatch):
    text, calls = _build(monkeypatch, PASTOR, recalled=['pc', 'other', 'gc'], conversations=RECENT)

    assert text.startswith('<memory_context scope="pastor">\n')
    calls.mark.assert_awaited_once_with('current', 'u1', 'pastor')
    assert 'User leads a small group.' in text and 'User prefers concise answers.' in text
    assert '- User prays in the morning.' in text and '- User uses a Mac.' in text
    assert '[信仰]\n每周参加聚会' in text
    assert '后端工程师' not in text and 'chess' not in text
    assert calls.recent.await_args.kwargs['scope'] == 'pastor'


def test_layers_can_be_switched_off_per_model(monkeypatch):
    model = _model(layers={'recent': False, 'profile': False, 'relevant': False})
    text, calls = _build(monkeypatch, model, recalled=['gc'], conversations=RECENT)

    assert context.SAVED_HEADING in text
    for heading in (context.PROFILE_HEADING, context.RELEVANT_HEADING, context.RECENT_HEADING):
        assert heading not in text
    calls.query.assert_not_awaited()
    calls.recent.assert_not_awaited()


def test_no_vector_query_without_context_memories_in_scope(monkeypatch):
    memories = [memory for memory in MEMORIES if memory.id != 'gc']
    _, calls = _build(monkeypatch, PLAIN, memories=memories)

    calls.query.assert_not_awaited()


def test_later_turns_only_carry_lines_not_sent_before(monkeypatch):
    first, _ = _build(monkeypatch, PLAIN, recalled=['gc'], conversations=RECENT)

    again, calls = _build(monkeypatch, PLAIN, sent=f'{first}\n', recalled=['gc'], conversations=RECENT)
    assert again == ''
    calls.recent.assert_not_awaited()

    grown = [*MEMORIES, _memory('g3', 'User moved to Tokyo.', created_at=NOW + DAY)]
    delta, _ = _build(monkeypatch, PLAIN, sent=f'{first}\n', memories=grown, recalled=['gc'], conversations=RECENT)
    assert '- [2027-01-16] User moved to Tokyo.' in delta
    assert 'concise answers' not in delta
    assert context.PROFILE_HEADING not in delta and context.RECENT_HEADING not in delta
    assert delta.startswith('<memory_context scope="global">\n')


def test_a_full_snapshot_is_sent_again_when_only_later_additions_survive(monkeypatch):
    # After compaction, or after another scope's snapshot was blanked, only a delta may be left.
    survivor = '<memory_context scope="global">\n# Model Set Context (new or changed)\n- [2027-01-15] User prefers concise answers.\n</memory_context>\n'
    text, calls = _build(monkeypatch, PLAIN, sent=survivor, conversations=RECENT)

    assert context.INTRO in text and context.RECENT_HEADING in text
    calls.recent.assert_awaited_once()


def test_unsent_compares_whole_lines():
    sent = '- Project - Oslo\n- [2027-01-15] User likes tea.\n'
    assert context.unsent(['- Oslo', '- [2027-01-15] User likes tea.', '- User likes tea.'], sent) == [
        '- Oslo',
        '- User likes tea.',
    ]


def _replay(*blocks):
    messages = [{'role': 'user', 'content': 'hi'}]
    for index, block in enumerate(blocks):
        messages.append(
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'fc{index}', 'function': {'name': 'recall_memories'}}]}
        )
        messages.append({'role': 'tool', 'tool_call_id': f'fc{index}', 'content': block})
    messages.append({'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'other', 'function': {'name': 'bio'}}]})
    messages.append({'role': 'tool', 'tool_call_id': 'other', 'content': 'Model set context updated.'})
    return messages


def _redact(monkeypatch, model, messages, *, chat_scopes=None, fail=False):
    lookup = AsyncMock(side_effect=RuntimeError('db down')) if fail else AsyncMock(return_value=chat_scopes or {})
    monkeypatch.setattr(context, 'private_model_scopes', AsyncMock(return_value={}))
    monkeypatch.setattr(context, 'private_chat_scopes', lookup)
    request = SimpleNamespace(state=SimpleNamespace(metadata={'chat_id': 'current'}))
    count = asyncio.run(context.redact_foreign_memory_context(request, messages, SimpleNamespace(id='u1'), model))
    return count, [message['content'] for message in messages if message.get('role') == 'tool'], lookup


PASTOR_BLOCK = '<memory_context scope="pastor">\n# Model Set Context\n- secret\n</memory_context>'
GLOBAL_BLOCK = '<memory_context scope="global">\n# Model Set Context\n- public\n</memory_context>'
LEGACY_BLOCK = '<memory_context>\n[User Memory]\n- old\n</memory_context>'


def test_replay_blanks_contexts_of_scopes_the_model_cannot_read(monkeypatch):
    count, contents, lookup = _redact(monkeypatch, PLAIN, _replay(PASTOR_BLOCK, GLOBAL_BLOCK))
    assert count == 1
    assert contents == [context.REDACTED_CONTEXT, GLOBAL_BLOCK, 'Model set context updated.']
    lookup.assert_not_awaited()

    count, contents, _ = _redact(monkeypatch, PASTOR, _replay(PASTOR_BLOCK, GLOBAL_BLOCK))
    assert count == 0 and contents[:2] == [PASTOR_BLOCK, GLOBAL_BLOCK]

    count, contents, _ = _redact(monkeypatch, _model(scope='coach'), _replay(PASTOR_BLOCK, GLOBAL_BLOCK))
    assert count == 1 and contents[0] == context.REDACTED_CONTEXT


def test_replay_gives_untagged_contexts_the_scope_of_their_conversation(monkeypatch):
    count, contents, _ = _redact(monkeypatch, PLAIN, _replay(LEGACY_BLOCK), chat_scopes={'current': 'pastor'})
    assert count == 1 and contents[0] == context.REDACTED_CONTEXT

    count, contents, _ = _redact(monkeypatch, PASTOR, _replay(LEGACY_BLOCK), chat_scopes={'current': 'pastor'})
    assert count == 0 and contents[0] == LEGACY_BLOCK

    count, contents, _ = _redact(monkeypatch, PLAIN, _replay(LEGACY_BLOCK), chat_scopes={'other': 'pastor'})
    assert count == 0 and contents[0] == LEGACY_BLOCK


def test_replay_fails_closed_and_keeps_structured_content_shape(monkeypatch):
    count, contents, _ = _redact(monkeypatch, PLAIN, _replay(LEGACY_BLOCK), fail=True)
    assert count == 1 and contents[0] == context.REDACTED_CONTEXT

    messages = _replay(PASTOR_BLOCK)
    messages[2]['content'] = [{'type': 'input_text', 'text': PASTOR_BLOCK}]
    _redact(monkeypatch, PLAIN, messages)
    assert messages[2]['content'] == [{'type': 'input_text', 'text': context.REDACTED_CONTEXT}]

    assert _redact(monkeypatch, PLAIN, [{'role': 'user', 'content': 'hi'}])[0] == 0
    # Malformed history must not break the turn, and what looks like a memory context is blanked.
    broken = [{'role': 'assistant', 'tool_calls': [{'id': 'x', 'function': {'name': 'recall_memories'}}]}, 'garbage']
    assert asyncio.run(context.redact_foreign_memory_context(None, broken, SimpleNamespace(id='u1'), PLAIN)) == 0


def test_recent_content_puts_the_current_folder_first(monkeypatch):
    filed = {'id': 'f1', 'title': '迁移计划', 'timestamp': NOW - 60 * DAY, 'messages': ['先迁数据库'], 'same_folder': True}
    text, calls = _build(monkeypatch, PLAIN, conversations=[filed, *RECENT], folder='folder-1')

    assert calls.folder.await_args.args[:2] == ('current', 'u1')
    assert calls.recent.await_args.kwargs['folder_id'] == 'folder-1'
    label, first, other, second = (
        text.index(history.RECENT_FOLDER_LABEL),
        text.index('- 2026-11-16T08:00 迁移计划:||||先迁数据库'),
        text.index(history.RECENT_OTHER_LABEL),
        text.index('- 2027-01-15T08:00 备份方案'),
    )
    assert text.index(context.RECENT_HEADING) < label < first < other < second
    assert 'folder-1' not in text

    # Outside a folder nothing changes, and the switch turns the lookup off altogether.
    text, calls = _build(monkeypatch, PLAIN, conversations=RECENT)
    assert calls.recent.await_args.kwargs['folder_id'] is None
    assert history.RECENT_FOLDER_LABEL not in text and history.RECENT_OTHER_LABEL not in text
    off = {context.FOLDER_PRIORITY_KEY: False}
    _, calls = _build(monkeypatch, PLAIN, conversations=RECENT, folder='folder-1', config=off)
    calls.folder.assert_not_awaited()
    assert calls.recent.await_args.kwargs['folder_id'] is None


def test_empty_context_is_an_empty_string(monkeypatch):
    text, _ = _build(monkeypatch, PLAIN, memories=[])
    assert text == ''


# --- recent conversations -------------------------------------------------------------------


def test_render_recent_conversations_trims_messages_and_respects_the_budget():
    conversations = [
        {'id': 'a', 'title': 'T1', 'timestamp': NOW, 'messages': [f'm{i}' for i in range(8)]},
        {'id': 'b', 'title': 'T2', 'timestamp': NOW - DAY, 'messages': ['x' * 500]},
        {'id': 'c', 'title': 'T3', 'timestamp': NOW - 2 * DAY, 'messages': ['y' * 500]},
    ]
    lines = history.render_recent_conversations(conversations, timezone.utc, char_limit=250, message_chars=100)

    assert lines[0] == '- 2027-01-15T08:00 T1:||||m0||||m4||||m5||||m6||||m7'
    assert lines[1].endswith('…') and len(lines[1]) < 140
    assert len(lines) == 2


def test_render_recent_conversations_lists_the_folder_first_within_its_share():
    filed = [
        {'id': f'f{i}', 'title': f'F{i}', 'timestamp': NOW - (40 + i) * DAY, 'messages': ['f' * 100], 'same_folder': True}
        for i in range(5)
    ]
    others = [{'id': f'o{i}', 'title': f'O{i}', 'timestamp': NOW - i * DAY, 'messages': ['o' * 100]} for i in range(5)]
    lines = history.render_recent_conversations([*filed, *others], timezone.utc, char_limit=700, message_chars=200)

    split = lines.index(history.RECENT_OTHER_LABEL)
    assert lines[0] == history.RECENT_FOLDER_LABEL
    # Half of 700 characters holds two folder lines of ~128; what they leave goes to the rest.
    assert [line.split()[2][:2] for line in lines[1:split]] == ['F0', 'F1']
    assert [line.split()[2][:2] for line in lines[split + 1 :]] == ['O0', 'O1', 'O2']
    assert sum(len(line) + 1 for line in lines if line.startswith('- ')) <= 700

    # A folder with nothing else recent has no second label; no folder, no labels at all.
    assert history.render_recent_conversations(filed[:1], timezone.utc) == [history.RECENT_FOLDER_LABEL, lines[1]]
    assert history.render_recent_conversations(others[:1], timezone.utc) == [lines[split + 1]]


def test_text_helpers():
    assert history.message_text([{'type': 'text', 'text': 'a'}, {'type': 'image_url'}, {'type': 'text', 'text': 'b'}]) == 'a\nb'
    assert history.clean_text('x <memory_context>secret</memory_context>  y') == 'x y'
    assert history.clean_text('<details type="reasoning">think</details> answer', assistant=True) == 'answer'
    assert history.to_seconds(NOW * 1000) == NOW and history.to_seconds(NOW * 10**9) == NOW
    assert history.parse_date('2027-01-15', timezone.utc) == NOW - 8 * 3600
    assert history.parse_date('2027-01-15', timezone.utc, end_of_day=True) == NOW - 8 * 3600 + 86399
    from zoneinfo import ZoneInfo

    # 2026-11-01 has 25 hours in New York; the end of the day is still its last second.
    new_york = ZoneInfo('America/New_York')
    start = history.parse_date('2026-11-01', new_york)
    assert history.parse_date('2026-11-01', new_york, end_of_day=True) - start == 25 * 3600 - 1
    assert history.parse_date('bad', timezone.utc) is None
    assert history.bare_message_id('chat-1-msg-9', 'chat-1') == 'msg-9'
    assert history.bare_message_id('msg-9', 'chat-1') == 'msg-9'


# --- search ---------------------------------------------------------------------------------


def _corpus():
    rows = [
        ('m1', 'c1', NOW - 200 * DAY, 'MacBook 的电池续航突然变差，一小时掉 30%'),
        ('m2', 'c1', NOW - 200 * DAY + 60, '重置 SMC 之后还是这样'),
        ('m3', 'c2', NOW - 5 * DAY, '帮我写一个数据库备份脚本'),
        ('m4', 'c3', NOW - 2 * DAY, '今天吃什么'),
        ('m5', 'c4', NOW - 300 * DAY, '续航这个词是什么意思'),
        ('m6', 'c5', NOW - DAY, 'private battery talk'),
    ]
    messages = [(mid, cid, ts, text, text.lower()) for mid, cid, ts, text in rows]
    chats = {
        'c1': {'title': '电池问题排查', 'updated_at': NOW - 200 * DAY},
        'c2': {'title': '备份脚本', 'updated_at': NOW - 5 * DAY},
        'c3': {'title': '晚饭', 'updated_at': NOW - 2 * DAY},
        'c4': {'title': '词语解释', 'updated_at': NOW - 300 * DAY},
    }
    return messages, chats


def test_rank_conversations_prefers_more_and_rarer_keyword_evidence():
    messages, chats = _corpus()
    results = history.rank_conversations(messages, chats, ['续航', '电池', 'macbook', 'battery'], now=NOW)

    assert [result['chat_id'] for result in results] == ['c1', 'c4']
    top = results[0]
    assert top['matched_keywords'] == ['续航', '电池', 'macbook']
    assert top['snippets'][0]['text'].startswith('MacBook 的电池续航')
    assert top['snippets'][0]['message_id'] == 'm1'


def test_rank_conversations_matches_titles_and_honours_dates_and_scope():
    messages, chats = _corpus()

    assert [r['chat_id'] for r in history.rank_conversations(messages, chats, ['排查'], now=NOW)] == ['c1']
    assert history.rank_conversations(messages, chats, ['battery'], now=NOW) == []
    recent_only = history.rank_conversations(messages, chats, ['续航', '备份'], start_ts=NOW - 30 * DAY, now=NOW)
    assert [r['chat_id'] for r in recent_only] == ['c2']
    assert history.rank_conversations(messages, chats, [], now=NOW) == []


def test_rank_conversations_prefers_the_current_folder_without_overriding_better_evidence():
    messages, chats = _corpus()
    keywords = ['续航', '电池', 'macbook']

    plain = history.rank_conversations(messages, chats, keywords, now=NOW)
    assert [r['chat_id'] for r in plain] == ['c1', 'c4'] and all('same_folder' not in r for r in plain)

    # One keyword in a filed conversation does not beat three keywords elsewhere...
    weak = history.rank_conversations(messages, chats, keywords, now=NOW, preferred=frozenset({'c4', 'c3'}))
    assert [(r['chat_id'], r.get('same_folder', False)) for r in weak] == [('c1', False), ('c4', True)]
    # ...and being filed there is not a match in itself: c3 never appears.

    # Between comparable matches the filed one comes first.
    messages.append(('m7', 'c6', NOW - 250 * DAY, '续航测试记录', '续航测试记录'))
    chats['c6'] = {'title': '测试', 'updated_at': NOW - 250 * DAY}
    assert [r['chat_id'] for r in history.rank_conversations(messages, chats, ['续航'], now=NOW)][:2] == ['c1', 'c6']
    boosted = history.rank_conversations(messages, chats, ['续航'], now=NOW, preferred=frozenset({'c4'}))
    assert boosted[0]['chat_id'] == 'c4' and boosted[0]['same_folder'] is True
    assert boosted[0]['score'] == pytest.approx(
        next(r['score'] for r in history.rank_conversations(messages, chats, ['续航'], now=NOW) if r['chat_id'] == 'c4')
        * history.FOLDER_SEARCH_BOOST,
        rel=0.02,
    )


def test_title_only_matches_are_dated_by_a_message_inside_the_range():
    messages, chats = _corpus()
    chats['c1']['updated_at'] = NOW  # touched long after its last message
    result = history.rank_conversations(messages, chats, ['排查'], end_ts=NOW - 100 * DAY, now=NOW)[0]
    assert result['chat_id'] == 'c1' and result['timestamp'] == NOW - 200 * DAY + 60


def test_clip_around_keeps_a_deep_match_in_view():
    text = 'a' * 3000 + ' 续航 ' + 'b' * 3000
    assert '续航' not in history.clip(text, 1200)
    clipped = history.clip_around(text, 1200, ['续航'])
    assert '续航' in clipped and len(clipped) <= 1202
    assert history.clip_around(text, 1200, []) == history.clip(text, 1200)
    assert history.clip_around('short', 1200, ['x']) == 'short'
    assert history._focus_terms(' 电池 续航 ') == ['电池 续航', '电池', '续航']


def test_keywords_are_normalised_with_a_fallback_from_the_query():
    assert history.normalize_keywords([' MacBook ', '续航', 'a', 'macbook']) == ['macbook', '续航']
    assert history.normalize_keywords('续航, battery；电池') == ['续航', 'battery', '电池']
    assert history.normalize_keywords(None, '电池续航变差 MacBook') == ['电池', '池续', '续航', '航变', '变差', 'macbook']


def test_long_snippets_are_centred_on_the_match():
    text = 'a' * 500 + ' 续航 ' + 'b' * 500
    snippet = history._snippet(text, text.lower(), ['续航'])
    assert '续航' in snippet and snippet.startswith('…') and snippet.endswith('…')
    assert len(snippet) <= history.SNIPPET_CHARS + 2


def test_fit_messages_keeps_the_part_around_the_focus():
    items = [{'role': 'user', 'timestamp': i, 'text': f'{i}:' + 'x' * 98} for i in range(10)]
    items[6]['text'] = '6: 这里讨论续航 ' + 'x' * 80

    assert history._fit_messages(items, '', 10_000) == items
    ends = history._fit_messages(items, '', 300)
    assert [item['timestamp'] for item in ends] == [0, 8, 9]
    focused = history._fit_messages(items, '续航', 300)
    assert [item['timestamp'] for item in focused] == [5, 6, 7]


def test_chat_in_scope_partitions_conversations():
    chat_scopes = {'p': 'pastor'}
    assert history.chat_in_scope('p', 'pastor', chat_scopes)
    assert not history.chat_in_scope('p', 'global', chat_scopes)
    assert history.chat_in_scope('g', 'global', chat_scopes)
    assert not history.chat_in_scope('g', 'pastor', chat_scopes)


# --- tools ----------------------------------------------------------------------------------


def test_find_saved_memory():
    memories = [
        _memory('a', '[2024-10-14]. User works on databases.'),
        _memory('b', '用户计划 2027 年 3 月搬到东京'),
        _memory('c', '用户计划 2027 年 5 月去大阪旅行'),
    ]
    assert tools.find_saved_memory('User works on databases', memories)[0].id == 'a'
    assert tools.find_saved_memory('- [2024-10-14] User works on databases.', memories)[0].id == 'a'
    assert tools.find_saved_memory('搬到东京', memories)[0].id == 'b'
    match, candidates = tools.find_saved_memory('用户计划 2027 年', memories)
    assert match is None and len(candidates) == 2
    match, candidates = tools.find_saved_memory('completely unrelated text', memories)
    assert match is None
    assert tools.find_saved_memory('', memories) == (None, [])
    # A tiny memory is "contained" in almost any request; that must not select it.
    tiny = [_memory('r', 'R'), _memory('s', 'tea')]
    assert tools.find_saved_memory('favorite color', tiny)[0] is None
    assert tools.find_saved_memory('forget that I like tea, please', tiny)[0] is None
    assert tools.find_saved_memory('tea', tiny)[0].id == 's'


def _bio(monkeypatch, *, model=PLAIN, limit=20000, memories=None, **kwargs):
    update = AsyncMock(return_value=[])
    import open_webui.routers.memories as memories_router

    monkeypatch.setattr(memories_router, 'update_memories', update)
    monkeypatch.setattr(tools.Config, 'get', AsyncMock(return_value=limit))
    monkeypatch.setattr(
        tools.Memories,
        'get_memories_by_user_id',
        AsyncMock(return_value=list(MEMORIES if memories is None else memories)),
    )
    # Request metadata keeps the first model of a side-by-side chat; the bound model must win.
    request = SimpleNamespace(state=SimpleNamespace(metadata={'model': _model(scope='someone-else')}))
    user = {'id': 'u1', 'name': 'U', 'email': 'u@example.com', 'role': 'admin', 'last_active_at': 0, 'updated_at': 0, 'created_at': 0}
    result = asyncio.run(tools.bio(__request__=request, __user__=user, __model__=model, **kwargs))
    operations = [op.model_dump() for call in update.await_args_list for op in call.args[1].operations]
    sources = [call.args[1].source for call in update.await_args_list]
    return result, operations, sources


def test_bio_saves_a_global_memory(monkeypatch):
    result, operations, sources = _bio(monkeypatch, content='User moved to Tokyo.')

    assert result.startswith(tools.BIO_SUCCESS)
    assert sources == ['bio']
    assert [(op['action'], op['type'], op['path'], op['content']) for op in operations] == [
        ('add', 'user', None, 'User moved to Tokyo.')
    ]


def test_bio_writes_into_the_model_scope(monkeypatch):
    _, operations, _ = _bio(monkeypatch, model=_model(scope='pastor'), content='User fasts on Fridays.')
    assert operations[0]['path'] == '@pastor'


def test_bio_replaces_a_memory_in_one_call(monkeypatch):
    _, operations, _ = _bio(monkeypatch, content='User prefers detailed answers.', forget='User prefers concise answers')

    assert [(op['action'], op.get('id')) for op in operations] == [('remove', 'g2'), ('add', None)]


def test_bio_cannot_forget_outside_its_scope_or_guess(monkeypatch):
    result, operations, _ = _bio(monkeypatch, forget='User leads a small group.')
    assert 'error' in json.loads(result) and operations == []

    result, operations, _ = _bio(monkeypatch, model=_model(scope='pastor'), forget='User prefers concise answers.')
    assert 'error' in json.loads(result) and operations == []


def test_bio_skips_duplicates_and_refuses_when_full(monkeypatch):
    result, operations, _ = _bio(monkeypatch, content='user prefers concise answers')
    assert result.startswith(tools.BIO_SUCCESS) and operations == []

    result, operations, _ = _bio(monkeypatch, limit=250, content='x' * 240)
    assert 'full' in json.loads(result)['error'] and operations == []

    result, operations, _ = _bio(monkeypatch)
    assert 'error' in json.loads(result) and operations == []


def test_bio_capacity_counts_every_saved_memory_the_model_is_shown(monkeypatch):
    # A scoped model reads global saved memories too; they share the budget it writes into.
    shown = sum(len(m.content) + tools.LINE_OVERHEAD for m in MEMORIES if m.id in {'g1', 'g2', 'p1'})
    content = 'x' * 200
    result, operations, _ = _bio(monkeypatch, model=_model(scope='pastor'), limit=shown + 210, content=content)
    assert 'full' in json.loads(result)['error'] and operations == []
    result, operations, _ = _bio(monkeypatch, model=_model(scope='pastor'), limit=shown + 220, content=content)
    assert result.startswith(tools.BIO_SUCCESS) and len(operations) == 1


def _tool_names(monkeypatch, selector, model, *, enabled=True, history_search=True):
    monkeypatch.setattr(tools, 'personal_context_enabled', AsyncMock(return_value=enabled))
    monkeypatch.setattr(tools.Config, 'get', AsyncMock(return_value=history_search))
    result = asyncio.run(selector(model))
    return None if result is None else [func.__name__ for func in result]


def test_tool_selection(monkeypatch):
    memory, chats = tools.personal_context_tools, tools.personal_history_tools
    assert _tool_names(monkeypatch, memory, PLAIN, enabled=False) is None
    assert _tool_names(monkeypatch, memory, PLAIN) == ['bio']
    assert _tool_names(monkeypatch, memory, PASTOR) == ['search_memories']
    assert _tool_names(monkeypatch, memory, _model(scope='pastor')) == ['bio', 'search_memories']
    assert _tool_names(monkeypatch, memory, _model(layers={'bio': False})) == []

    # With the layer on, the answer is the scoped tools or none; None hands back the stock tools.
    assert _tool_names(monkeypatch, chats, PLAIN, enabled=False) is None
    assert _tool_names(monkeypatch, chats, PLAIN) == ['personal_context_search', 'personal_context_open']
    assert _tool_names(monkeypatch, chats, PLAIN, history_search=False) == []
    assert _tool_names(monkeypatch, chats, _model(layers={'history_search': False})) == []


def test_scoped_search_memories_never_returns_other_scopes(monkeypatch):
    monkeypatch.setattr(tools.Memories, 'get_memories_by_user_id', AsyncMock(return_value=list(MEMORIES)))
    user = {'id': 'u1', 'name': 'U', 'email': 'u@example.com', 'role': 'admin', 'last_active_at': 0, 'updated_at': 0, 'created_at': 0}

    def search(model, query):
        request = SimpleNamespace(state=SimpleNamespace(metadata={}))
        result = tools.search_memories(query=query, count=50, __request__=request, __user__=user, __model__=model)
        return json.loads(asyncio.run(result))

    everything = [row['content'] for row in search(PASTOR, '')]
    assert 'User prays in the morning.' in everything and 'User uses a Mac.' in everything
    assert all('chess' not in content and '聚会' not in content and '工程师' not in content for content in everything)
    assert [row['content'] for row in search(PASTOR, 'prays morning')][0] == 'User prays in the morning.'
    assert search(PASTOR, 'nonexistentword') == []
    assert all('small group' not in row['content'] for row in search(PLAIN, ''))


# --- dreaming -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    'path',
    [None, 'work/tools', 'profile/01-工作', '@pastor', '@Pastor/family', '@pastor/profile/信仰', '@', '@bad name/x', '@global/x'],
)
def test_dream_script_uses_the_same_scope_rules(path):
    assert dream.split_memory_path(path) == scope.split_memory_path(path)


def test_dream_profile_paths_sort_in_reading_order_and_render_without_the_prefix():
    assert dream.profile_path('global', 1, '基本情况') == 'profile/01-基本情况'
    assert dream.profile_path('pastor', 12, '信仰 / 生活') == '@pastor/profile/12-信仰 生活'
    assert dream.section_title('@pastor/profile/12-信仰 生活') == '信仰 生活'
    assert scope.split_memory_path(dream.profile_path('pastor', 3, 'x')) == ('pastor', True, '03-x')


def test_dream_consolidation_only_accepts_well_formed_groups():
    rows = [{'id': f'r{i}', 'content': f'User fact {i}.'} for i in range(1, 6)]
    groups = dream.validate_consolidation(
        rows,
        [
            {'ids': ['r1', 'r2', 'r1'], 'content': 'User fact 1 and 2.'},
            {'ids': ['r2', 'r3'], 'content': 'User fact 3, dated 2026-04.'},
            {'ids': ['r4'], 'content': 'User fact 4.'},
            {'ids': ['unknown'], 'content': 'Invented.'},
            {'ids': ['r5'], 'content': '  '},
            'garbage',
        ],
    )
    assert groups == [
        {'ids': ['r1', 'r2'], 'content': 'User fact 1 and 2.'},
        {'ids': ['r3'], 'content': 'User fact 3, dated 2026-04.'},
    ]
    assert dream.validate_consolidation(rows, None) == []


def test_dream_fingerprints_follow_ids_and_text():
    rows = [{'id': 'a', 'content': 'x'}, {'id': 'b', 'content': 'y'}]
    assert dream.rows_hash(rows) == dream.rows_hash(list(reversed(rows)))
    assert dream.rows_hash(rows) != dream.rows_hash([{'id': 'a', 'content': 'x'}, {'id': 'b', 'content': 'z'}])
    assert dream.rows_hash(rows) != dream.rows_hash(rows[:1])
    assert dream.content_hash('x') != dream.content_hash('y') and dream.content_hash(None) == dream.content_hash('')


def test_dream_consolidation_rejects_merges_that_grow_too_long():
    rows = [{'id': 'a', 'content': 'x' * 50}, {'id': 'b', 'content': 'y' * 60}, {'id': 'c', 'content': 'z' * 500}]
    too_long = [{'ids': ['a', 'b'], 'content': 'm' * 120}]
    assert dream.validate_consolidation(rows, too_long, 100) == []
    assert len(dream.validate_consolidation(rows, too_long, 200)) == 1
    # A merge may be as long as its longest source, and a single rewrite is never length-checked.
    assert len(dream.validate_consolidation(rows, [{'ids': ['a', 'c'], 'content': 'm' * 480}], 100)) == 1
    assert len(dream.validate_consolidation(rows, [{'ids': ['c'], 'content': 'm' * 600}], 100)) == 1


def test_dream_text_helpers():
    assert dream.parse_json_object('noise {"a": 1} tail') == {'a': 1}
    assert dream.parse_json_object('[1]') is None and dream.parse_json_object('{bad') is None
    assert len(dream.clip_middle('x' * 1000, 100)) < 130
    assert dream.clean_text('<details>r</details> a\n b', assistant=True) == 'a b'


def test_scope_marker_is_not_part_of_the_embedded_text():
    from open_webui.utils.memory import memory_vector_text

    assert memory_vector_text('User prays.', '@pastor') == 'User prays.'
    assert memory_vector_text('User prays.', '@pastor/family') == 'family\nUser prays.'
    assert memory_vector_text('User codes.', 'work/tools') == 'work/tools\nUser codes.'
    assert memory_vector_text('User codes.', None) == 'User codes.'


def test_memory_guidance_is_given_only_to_a_model_that_can_save(monkeypatch):
    guidance = {'memories.personal_context.bio.guidance': '角色设定有变化时保存，每个角色一条。'}
    text, _ = _build(monkeypatch, PLAIN, config=guidance)
    assert text.index(context.GUIDANCE_HEADING) < text.index(context.SAVED_HEADING)
    assert '角色设定有变化时保存，每个角色一条。' in text

    text, _ = _build(monkeypatch, PLAIN)
    assert context.GUIDANCE_HEADING not in text

    extractor = {'id': 'x', 'info': {'meta': {'memory_system': {'extractor': True}}}}
    text, _ = _build(monkeypatch, extractor, config=guidance)
    assert context.GUIDANCE_HEADING not in text

    no_bio = {'id': 'y', 'info': {'meta': {'memory_system': {'layers': {'bio': False}}}}}
    text, _ = _build(monkeypatch, no_bio, config=guidance)
    assert context.GUIDANCE_HEADING not in text


def test_own_guidance_takes_the_place_of_the_instance_guidance(monkeypatch):
    config = {'memories.personal_context.bio.guidance': '- general rule\n<!-- admin-only -->\n- operator rule'}

    def render(role, own=None, **kwargs):
        settings = {'ui': {'memoryGuidance': own}} if own is not None else None
        user = SimpleNamespace(id='u1', timezone='UTC', role=role, settings=settings)
        return _build(monkeypatch, PLAIN, config=config, user=user, **kwargs)[0]

    def guidance_section(text):
        return text.split(context.GUIDANCE_HEADING + '\n', 1)[1].split('\n\n', 1)[0]

    assert guidance_section(render('user')) == context.GUIDANCE_INTRO + '\n- general rule'
    assert guidance_section(render('admin')) == context.GUIDANCE_INTRO + '\n- general rule\n- operator rule'
    for role in ('user', 'admin'):
        first = render(role, '- rule of my own')
        assert guidance_section(first) == context.GUIDANCE_INTRO + '\n- rule of my own'
        assert 'general rule' not in first and 'operator rule' not in first
        # Like the instance text it goes out with the first context only, and comes back after an exclusion.
        assert context.GUIDANCE_HEADING not in render(role, '- changed later', sent=first)
        excluded = render(role, '- rule of my own', excluded=True)
        assert context.EXCLUDED_GUIDANCE in excluded and 'rule of my own' not in excluded
        assert '- rule of my own' in render(role, '- rule of my own', sent=excluded)
    assert guidance_section(render('user', '  ')) == context.GUIDANCE_INTRO + '\n- general rule'

    # A member with nothing of their own under an instance text that is all operator's: no guidance section.
    config['memories.personal_context.bio.guidance'] = '<!-- admin-only -->\n- operator rule'
    assert context.GUIDANCE_HEADING not in render('user')
    assert '- mine' in render('user', '- mine')


@pytest.mark.parametrize('guidance', ['', 'Save book preferences.'])
def test_exclusion_guidance_and_repeated_switches(monkeypatch, guidance):
    config = {'memories.personal_context.bio.guidance': guidance}
    def render(excluded, sent='', model=PLAIN):
        return _build(monkeypatch, model, excluded=excluded, sent=sent, config=config,
                      recalled=['gc'], conversations=RECENT)[0]

    first = render(True)
    assert context.EXCLUDED_GUIDANCE in first and context.GUIDANCE_INTRO not in first
    assert not guidance or guidance not in first
    assert all(section in first for section in (
        context.SAVED_HEADING, context.PROFILE_HEADING, context.RELEVANT_HEADING, context.RECENT_HEADING))
    assert render(True, first) == ''
    restored = render(False, first)
    assert (guidance or context.RESTORED_GUIDANCE) in restored and context.PROFILE_HEADING not in restored
    assert render(False, first + restored) == ''
    assert context.EXCLUDED_GUIDANCE in render(True, first + restored)
    assert context.GUIDANCE_HEADING not in render(True, model=PASTOR)


def test_dream_consolidation_selects_saved_or_context_memories():
    rows = [
        {'id': 'u1', 'type': 'user', 'path': None, 'content': 'a', 'created_at': 2},
        {'id': 'c1', 'type': 'context', 'path': None, 'content': 'b', 'created_at': 1},
        {'id': 'p1', 'type': 'user', 'path': '@pastor', 'content': 'c', 'created_at': 3},
        {'id': 'f1', 'type': 'context', 'path': 'profile/01-x', 'content': 'd', 'created_at': 4},
    ]
    source = SimpleNamespace(memories=lambda: rows)
    assert [row['id'] for row in dream.scope_context_rows(source, 'global')] == ['c1']
    assert [row['id'] for row in dream.scope_context_rows(source, 'global', 'user')] == ['u1']
    assert [row['id'] for row in dream.scope_context_rows(source, 'pastor', 'user')] == ['p1']


def test_dream_profile_leaves_archived_conversations_out(tmp_path):
    db = tmp_path / 'webui.db'
    with sqlite3.connect(db) as connection:
        connection.executescript("""
            create table user(id, role, timezone, settings);
            insert into user values ('u', 'admin', 'UTC', '{}');
            create table model(id, meta);
            create table chat(id, user_id, title, created_at, updated_at, meta, current_message_id, archived);
            insert into chat values ('open', 'u', 'a', 1, 5, '{}', null, 0);
            insert into chat values ('archived', 'u', 'b', 1, 5, '{}', null, 1);
            insert into chat values ('archived-later', 'u', 'c', 1, 5, '{}', null, 1);
            insert into chat values ('excluded', 'u', 'd', 1, 5, '{"memory_excluded":1}', null, 0);
        """)
    connection.close()
    source = dream.Source(str(db))
    assert [chat['id'] for chat in source.chats('global')] == ['open']

    state = dream.State(str(tmp_path / 'state'), 'u')
    # Digested while it was still open: its facts must not be folded once it is archived.
    state.save_digest({'id': 'archived-later', 'updated_at': 5}, 'global', '2026-12-01', 'm', [{'text': 'x'}])
    assert [chat['id'] for chat in dream.pending_chats(source, state, 'global', None)] == ['open']
    assert state.digests('global', {chat['id'] for chat in source.chats('global')}) == {}
    for force in (False, True):
        with pytest.raises(SystemExit, match='source conversation'):
            dream.apply_profile(source, None, state, {'scope': 'global', 'chat_ids': ['open', 'excluded']},
                                SimpleNamespace(force=force))

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from open_webui.utils import post_chat_memory
from open_webui.utils.post_chat_memory import run_post_chat_memory_extractor


@pytest.fixture(autouse=True)
def own_conversation(monkeypatch):
    """The conversations in these tests are the caller's own ordinary ones (no chat table here)."""
    from unittest.mock import AsyncMock as _AsyncMock

    from open_webui.utils.memory_system import collaboration

    monkeypatch.setattr(collaboration, 'private_context_allowed', _AsyncMock(return_value=True))


MODEL_ID = 'gpt-immanuel-pastor'
BASE_MODEL_ID = 'base-model'
EXTRACTOR_META = {'memory_system': {'scope': 'pastor', 'extractor': {'enabled': True, 'scene': '牧养对话'}}}


def _request():
    # app.state.config has carried no ENABLE_MEMORIES attribute since the per-key config refactor.
    state = SimpleNamespace(config=SimpleNamespace(), MODELS={MODEL_ID: {}, BASE_MODEL_ID: {}})
    return SimpleNamespace(app=SimpleNamespace(state=state))


def _memory(memory_id, content, *, path=None, memory_type='context'):
    return SimpleNamespace(id=memory_id, content=content, path=path, type=memory_type, meta=None)


def _run(
    monkeypatch,
    *,
    enabled=True,
    model_id=MODEL_ID,
    chat_id='chat-1',
    task=None,
    meta=EXTRACTOR_META,
    existing=(),
    recalled=(),
    reply=None,
    user_message='I like tea.',
    env_model_ids=None,
    features=None,
    excluded=False,
):
    reply = reply or {'updates': [], 'adds': [{'content': 'User likes tea.'}]}

    async def update(request, form_data, user):
        action = form_data.operations[0].action
        return [{'action': action, 'status': 'created' if action == 'add' else 'updated'}]

    calls = SimpleNamespace(
        config=AsyncMock(return_value=enabled),
        completion=AsyncMock(return_value={'choices': [{'message': {'content': json.dumps(reply)}}]}),
        update=AsyncMock(side_effect=update),
        query=AsyncMock(return_value=SimpleNamespace(documents=[list(recalled)], ids=[list(recalled)])),
    )
    monkeypatch.delenv('POST_CHAT_MEMORY_EXTRACTOR_MODEL_IDS', raising=False)
    monkeypatch.delenv('POST_CHAT_MEMORY_EXTRACTOR_MODEL', raising=False)
    monkeypatch.delenv('POST_CHAT_MEMORY_EXTRACTOR_MAX_PER_TURN', raising=False)
    if env_model_ids is not None:
        monkeypatch.setenv('POST_CHAT_MEMORY_EXTRACTOR_MODEL_IDS', env_model_ids)
    monkeypatch.setattr(post_chat_memory.Config, 'get', calls.config)
    policy = AsyncMock(side_effect=excluded) if isinstance(excluded, list) else AsyncMock(return_value=excluded)
    monkeypatch.setattr(post_chat_memory, 'current_memory_exclusion', policy)
    monkeypatch.setattr(post_chat_memory, 'generate_chat_completion', calls.completion)
    monkeypatch.setattr(post_chat_memory, 'update_memories', calls.update)
    monkeypatch.setattr(post_chat_memory, 'query_memory', calls.query)
    monkeypatch.setattr(
        post_chat_memory.Memories, 'get_memories_by_user_id', AsyncMock(return_value=list(existing))
    )

    metadata = {'chat_id': chat_id, 'features': {'memory': True} if features is None else features}
    if task:
        metadata['task'] = task
    result = asyncio.run(
        run_post_chat_memory_extractor(
            request=_request(),
            user=SimpleNamespace(id='u1', role='admin'),
            model={'id': model_id, 'info': {'base_model_id': BASE_MODEL_ID, 'meta': meta}},
            metadata=metadata,
            messages=[
                {'role': 'user', 'content': user_message},
                {'role': 'assistant', 'content': 'Noted.'},
            ],
        )
    )
    return result, calls


def _operations(calls):
    return [call.args[1].operations[0] for call in calls.update.await_args_list]


@pytest.mark.parametrize('explicit', [False, True])
def test_excluded_turn_never_calls_extractor_or_retrieval(monkeypatch, explicit):
    result, calls = _run(monkeypatch, excluded=True, user_message='记住 X' if explicit else 'I like tea.')
    calls.completion.assert_not_awaited()
    calls.query.assert_not_awaited()
    assert result == {'added': int(explicit), 'updated': 0}
    assert [(op.content, op.path) for op in _operations(calls)] == (
        [('User 明确要求记住：X', '@pastor')] if explicit else [])


def test_extractor_discards_automatic_results_if_excluded_while_waiting(monkeypatch):
    result, calls = _run(monkeypatch, excluded=[False, True])
    calls.completion.assert_awaited_once()
    calls.update.assert_not_awaited()
    assert result == {'added': 0, 'updated': 0}


def test_extractor_writes_into_the_model_scope(monkeypatch):
    result, calls = _run(monkeypatch)

    assert result == {'added': 1, 'updated': 0}
    calls.config.assert_awaited_once_with('memories.enable')
    payload = calls.completion.await_args.kwargs['form_data']
    assert payload['model'] == BASE_MODEL_ID
    assert payload['metadata']['task'] == post_chat_memory.EXTRACTOR_TASK_NAME
    assert payload['metadata']['memory_scope'] == 'pastor'
    assert '牧养对话' in payload['messages'][0]['content']

    operation = _operations(calls)[0]
    assert (operation.action, operation.type, operation.path) == ('add', 'context', '@pastor')
    assert operation.content == 'User likes tea.'
    assert calls.update.await_args.args[1].source == 'post_chat_extractor'


def test_extractor_writes_global_memories_for_an_unscoped_model(monkeypatch):
    result, calls = _run(monkeypatch, meta={'memory_system': {'extractor': True}})

    assert result == {'added': 1, 'updated': 0}
    assert _operations(calls)[0].path is None
    assert '牧养对话' not in calls.completion.await_args.kwargs['form_data']['messages'][0]['content']


def test_extractor_skips_when_memories_are_disabled(monkeypatch):
    result, calls = _run(monkeypatch, enabled=False)

    assert result == {'added': 0, 'updated': 0}
    calls.completion.assert_not_awaited()
    calls.update.assert_not_awaited()


@pytest.mark.parametrize(
    'kwargs',
    [
        {'meta': {}},
        {'meta': {'memory_system': {'scope': 'pastor'}}},
        {'meta': {'memory_system': {'scope': 'pastor', 'extractor': {'enabled': False}}}},
        {'meta': {**EXTRACTOR_META, 'capabilities': {'memory': False}}},
        {'chat_id': 'local:abc'},
        {'chat_id': 'temporary:session:9f1c2d3e-0000-4000-8000-000000000000'},
        {'chat_id': 'channel:abc'},
        {'chat_id': ''},
        {'task': 'title_generation'},
        {'features': {}},
        {'features': {'memory': False}},
    ],
)
def test_extractor_skips_turns_it_is_not_configured_for(monkeypatch, kwargs):
    result, calls = _run(monkeypatch, **kwargs)

    assert result == {'added': 0, 'updated': 0}
    calls.completion.assert_not_awaited()
    calls.update.assert_not_awaited()


def test_extractor_model_list_can_still_come_from_the_environment(monkeypatch):
    result, _ = _run(monkeypatch, meta={}, model_id='legacy-model')
    assert result == {'added': 0, 'updated': 0}

    result, calls = _run(monkeypatch, meta={}, model_id='legacy-model', env_model_ids='legacy-model, other')
    assert result == {'added': 1, 'updated': 0}
    assert _operations(calls)[0].path is None


def test_extractor_only_sees_and_updates_memories_of_its_own_scope(monkeypatch):
    existing = [
        _memory('mine', 'User prays in the morning.', path='@pastor'),
        _memory('global-context', 'User uses a Mac.'),
        _memory('global-saved', 'User prefers concise answers.', memory_type='user'),
        _memory('other', 'User plays chess.', path='@coach'),
        _memory('profile', 'Faith summary', path='@pastor/profile/faith'),
    ]
    reply = {
        'updates': [
            {'id': 'mine', 'content': 'User prays in the morning and evening.'},
            {'id': 'global-context', 'content': 'User uses a Mac for prayer notes.'},
            {'id': 'global-saved', 'content': 'User prefers pastoral answers.'},
            {'id': 'other', 'content': 'User plays chess after prayer.'},
        ],
        'adds': [],
    }
    result, calls = _run(
        monkeypatch,
        existing=existing,
        recalled=['global-saved', 'mine', 'other', 'global-context', 'profile'],
        reply=reply,
    )

    prompt = calls.completion.await_args.kwargs['form_data']['messages'][0]['content']
    assert 'id=mine' in prompt
    for hidden in ('global-context', 'global-saved', 'id=other', 'id=profile'):
        assert hidden not in prompt

    assert result == {'added': 0, 'updated': 1}
    operation = _operations(calls)[0]
    assert (operation.action, operation.id, operation.path, operation.type) == ('replace', 'mine', '@pastor', 'context')


def test_a_fact_held_only_in_another_scope_is_not_a_duplicate(monkeypatch):
    reply = {'updates': [], 'adds': [{'content': 'User likes tea.'}]}

    elsewhere = [_memory('other', 'User likes tea.', path='@coach')]
    assert _run(monkeypatch, existing=elsewhere, reply=reply)[0] == {'added': 1, 'updated': 0}

    readable = [_memory('saved', 'User likes tea.', memory_type='user')]
    assert _run(monkeypatch, existing=readable, reply=reply)[0] == {'added': 0, 'updated': 0}


def test_extractor_asks_the_index_for_every_row_before_filtering_by_scope(monkeypatch):
    existing = [_memory(f'g{i}', f'User fact {i}.') for i in range(40)] + [_memory('mine', 'User prays.', path='@pastor')]
    _, calls = _run(monkeypatch, existing=existing, recalled=[f'g{i}' for i in range(40)] + ['mine'])

    assert calls.query.await_args.args[1].k == 41
    assert 'id=mine' in calls.completion.await_args.kwargs['form_data']['messages'][0]['content']


def test_extractor_does_not_query_vectors_when_its_scope_is_empty(monkeypatch):
    result, calls = _run(monkeypatch, existing=[_memory('global-saved', 'User likes coffee.', memory_type='user')])

    assert result == {'added': 1, 'updated': 0}
    calls.query.assert_not_awaited()


def test_extractor_respects_the_per_model_limit(monkeypatch):
    meta = {'memory_system': {'scope': 'pastor', 'extractor': {'enabled': True, 'max_per_turn': 1}}}
    reply = {'updates': [], 'adds': [{'content': 'User likes tea.'}, {'content': 'User likes hymns.'}]}
    result, calls = _run(monkeypatch, meta=meta, reply=reply)

    assert result == {'added': 1, 'updated': 0}
    assert len(_operations(calls)) == 1


def test_explicit_request_is_saved_when_the_extractor_returns_nothing(monkeypatch):
    result, calls = _run(
        monkeypatch,
        reply={'updates': [], 'adds': []},
        user_message='请记住我周三晚上有小组聚会',
    )

    assert result == {'added': 1, 'updated': 0}
    operation = _operations(calls)[0]
    assert operation.path == '@pastor'
    assert '周三晚上有小组聚会' in operation.content

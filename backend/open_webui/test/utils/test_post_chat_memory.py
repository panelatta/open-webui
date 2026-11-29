import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from open_webui.utils import post_chat_memory
from open_webui.utils.post_chat_memory import run_post_chat_memory_extractor

MODEL_ID = 'gpt-immanuel-pastor'
BASE_MODEL_ID = 'base-model'


def _request():
    # app.state.config has carried no ENABLE_MEMORIES attribute since the per-key config refactor.
    state = SimpleNamespace(config=SimpleNamespace(), MODELS={MODEL_ID: {}, BASE_MODEL_ID: {}})
    return SimpleNamespace(app=SimpleNamespace(state=state))


def _run(monkeypatch, *, enabled, model_id=MODEL_ID, chat_id='chat-1', task=None):
    calls = SimpleNamespace(
        config=AsyncMock(return_value=enabled),
        completion=AsyncMock(
            return_value={
                'choices': [{'message': {'content': json.dumps({'updates': [], 'adds': [{'content': 'User likes tea.'}]})}}]
            }
        ),
        add=AsyncMock(return_value=SimpleNamespace(id='m1')),
        query=AsyncMock(return_value=SimpleNamespace(documents=[[]], ids=[[]])),
    )
    monkeypatch.delenv('POST_CHAT_MEMORY_EXTRACTOR_MODEL_IDS', raising=False)
    monkeypatch.delenv('POST_CHAT_MEMORY_EXTRACTOR_MODEL', raising=False)
    monkeypatch.setattr(post_chat_memory.Config, 'get', calls.config)
    monkeypatch.setattr(post_chat_memory, 'generate_chat_completion', calls.completion)
    monkeypatch.setattr(post_chat_memory, 'add_memory', calls.add)
    monkeypatch.setattr(post_chat_memory, 'query_memory', calls.query)
    monkeypatch.setattr(post_chat_memory.Memories, 'get_memories_by_user_id', AsyncMock(return_value=[]))

    metadata = {'chat_id': chat_id}
    if task:
        metadata['task'] = task
    result = asyncio.run(
        run_post_chat_memory_extractor(
            request=_request(),
            user=SimpleNamespace(id='u1', role='admin'),
            model={'id': model_id, 'info': {'base_model_id': BASE_MODEL_ID}},
            metadata=metadata,
            messages=[
                {'role': 'user', 'content': 'I like tea.'},
                {'role': 'assistant', 'content': 'Noted.'},
            ],
        )
    )
    return result, calls


def test_extractor_runs_when_memories_are_enabled(monkeypatch):
    result, calls = _run(monkeypatch, enabled=True)

    assert result == {'added': 1, 'updated': 0}
    calls.config.assert_awaited_once_with('memories.enable')
    payload = calls.completion.await_args.kwargs['form_data']
    assert payload['model'] == BASE_MODEL_ID
    assert payload['metadata']['task'] == post_chat_memory.EXTRACTOR_TASK_NAME
    assert calls.add.await_args.args[1].content == 'User likes tea.'


def test_extractor_skips_when_memories_are_disabled(monkeypatch):
    result, calls = _run(monkeypatch, enabled=False)

    assert result == {'added': 0, 'updated': 0}
    calls.completion.assert_not_awaited()
    calls.add.assert_not_awaited()


@pytest.mark.parametrize(
    'kwargs',
    [
        {'model_id': 'some-other-model'},
        {'chat_id': 'local:abc'},
        {'chat_id': ''},
        {'task': 'title_generation'},
    ],
)
def test_extractor_skips_out_of_scope_turns(monkeypatch, kwargs):
    result, calls = _run(monkeypatch, enabled=True, **kwargs)

    assert result == {'added': 0, 'updated': 0}
    calls.completion.assert_not_awaited()
    calls.add.assert_not_awaited()

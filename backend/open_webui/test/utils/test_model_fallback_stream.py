"""Falling back inside the stream: allowed while the model has produced nothing, whatever was preloaded."""

import json

import pytest

from open_webui.utils import middleware
from open_webui.test.utils.test_responses_background_resume import (
    _completed_response_event,
    _run_streaming_handler,
    _sse_response,
)

OVERLOADED = {
    'type': 'error',
    'sequence_number': 3,
    'error': {
        'type': 'service_unavailable_error',
        'code': 'server_is_overloaded',
        'message': 'Our servers are currently overloaded. Please try again later.',
    },
}
MEMORY = [
    {
        'type': 'function_call',
        'id': 'fc_memory',
        'call_id': 'call_memory',
        'name': 'recall_memories',
        'arguments': '{}',
        'status': 'completed',
    },
    {
        'type': 'function_call_output',
        'id': 'fco_memory',
        'call_id': 'call_memory',
        'status': 'completed',
        'output': [{'type': 'input_text', 'text': 'remembered facts'}],
    },
]


def _overloaded_stream(*before):
    return _sse_response(
        [
            {'type': 'response.in_progress', 'sequence_number': 1, 'response': {'id': 'resp_origin'}},
            *before,
            OVERLOADED,
        ],
        route_idx=2,
    )


def _setup(monkeypatch, candidates=('fallback-model',)):
    requests = []
    remaining = list(candidates)

    async def fake_generate_chat_completion(request, form_data, user, bypass_system_prompt=False):
        requests.append({'model': form_data['model'], 'messages': json.loads(json.dumps(form_data['messages']))})
        return _sse_response(
            [_completed_response_event(response_id='resp_fallback', sequence_number=2, text='fallback answer')],
            route_idx=2,
        )

    async def fake_next_fallback(request, user, metadata, current_model_id=None):
        if not remaining:
            return None
        model_id = remaining.pop(0)
        return {'id': model_id, 'mode': 'model', 'model': {'id': model_id}, 'info': None, 'name': model_id}

    def fake_fallback_status(request, origin_id, fallback, reason):
        return {'action': 'model_fallback', 'from_id': origin_id, 'to_id': fallback['id'], 'reason': reason, 'done': True}

    monkeypatch.setattr(middleware, 'generate_chat_completion', fake_generate_chat_completion)
    monkeypatch.setattr(middleware, 'next_fallback', fake_next_fallback)
    monkeypatch.setattr(middleware, 'fallback_status', fake_fallback_status)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_BACKGROUND_RESUME', False)
    monkeypatch.setattr(middleware, 'CHAT_RESPONSE_STREAM_RETRY_ATTEMPTS', 1)
    return requests


def _form(**metadata):
    meta = {'chat_id': 'chat_1', 'message_id': 'message_1', 'session_id': 'session_1', 'params': {},
            'model_id': 'origin-model', **metadata}
    messages = [{'role': 'user', 'content': 'Hello'}]
    if meta.get('initial_output'):
        messages += middleware.convert_output_to_messages(meta['initial_output'], raw=True)
    return {'model': 'origin-model', 'stream': True, 'messages': messages, 'metadata': meta}


def _fallback_lines(events):
    return [e['data'] for e in events if e['type'] == 'status' and e['data'].get('action') == 'model_fallback']


@pytest.mark.anyio
async def test_overload_before_any_answer_falls_back(monkeypatch):
    requests = _setup(monkeypatch)

    events, upserts = await _run_streaming_handler(monkeypatch, _overloaded_stream(), form_data=_form())

    assert [r['model'] for r in requests] == ['fallback-model']
    assert len(_fallback_lines(events)) == 1
    assert upserts[-1]['done'] is True
    assert middleware.get_output_text(upserts[-1]['output']) == 'fallback answer'
    assert not upserts[-1].get('error')


@pytest.mark.anyio
async def test_overload_falls_back_when_memory_was_preloaded(monkeypatch):
    requests = _setup(monkeypatch)

    events, upserts = await _run_streaming_handler(
        monkeypatch, _overloaded_stream(), form_data=_form(initial_output=[dict(item) for item in MEMORY])
    )

    assert [r['model'] for r in requests] == ['fallback-model']
    assert len(_fallback_lines(events)) == 1
    # The fallback model gets the recalled memories, once.
    assert json.dumps(requests[0]['messages']).count('remembered facts') == 1
    # The reply keeps the recall item in front of the fallback model's answer, once.
    final = upserts[-1]
    assert final['done'] is True and not final.get('error')
    assert [item['type'] for item in final['output']] == ['function_call', 'function_call_output', 'message']
    assert middleware.get_output_text(final['output']) == 'fallback answer'
    # While switching, the reply is reset to the preloaded part, not wiped.
    resets = [
        e['data'] for e in events
        if e['type'] == 'chat:completion' and e['data'].get('output') is not None and not e['data'].get('done')
        and [i['type'] for i in e['data']['output']] == ['function_call', 'function_call_output']
    ]
    assert resets


@pytest.mark.anyio
async def test_no_fallback_when_continuing_an_earlier_reply(monkeypatch):
    requests = _setup(monkeypatch)
    prefix = {'id': 'msg_prefix', 'type': 'message', 'role': 'assistant', 'status': 'completed',
              'content': [{'type': 'output_text', 'text': 'Earlier text. '}]}
    form = _form(assistant_message_id='message_1')
    form['messages'].append({'role': 'assistant', 'content': 'Earlier text. '})

    events, upserts = await _run_streaming_handler(
        monkeypatch, _overloaded_stream(), form_data=form,
        assistant_message={'content': 'Earlier text. ', 'output': [prefix]},
    )

    assert 'fallback-model' not in [r['model'] for r in requests]
    assert not _fallback_lines(events)


@pytest.mark.anyio
async def test_no_fallback_after_answer_text_even_with_preloaded_memory(monkeypatch):
    requests = _setup(monkeypatch)
    text = {
        'type': 'response.output_item.done', 'sequence_number': 2, 'response_id': 'resp_origin', 'output_index': 0,
        'item': {'type': 'message', 'id': 'msg_1', 'status': 'completed', 'role': 'assistant',
                 'content': [{'type': 'output_text', 'text': 'Partial answer already shown.'}]},
    }

    events, upserts = await _run_streaming_handler(
        monkeypatch, _overloaded_stream(text), form_data=_form(initial_output=[dict(item) for item in MEMORY])
    )

    assert 'fallback-model' not in [r['model'] for r in requests]
    assert not _fallback_lines(events)

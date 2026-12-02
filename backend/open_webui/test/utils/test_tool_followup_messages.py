"""Tool follow-up requests carry each earlier tool call once, however many rounds the reply takes."""

import json
from collections import Counter

import pytest
from fastapi.responses import StreamingResponse

from open_webui.utils import middleware
from open_webui.test.utils.test_responses_background_resume import (
    _completed_response_event,
    _run_streaming_handler,
    _sse_response,
)


def _function_call(call_id, name='lookup', arguments='{}'):
    return {
        'type': 'function_call',
        'id': f'fc_{call_id}',
        'call_id': call_id,
        'name': name,
        'arguments': arguments,
        'status': 'completed',
    }


def _tool_call_response(call_id, response_id, route_idx=2):
    item = _function_call(call_id)
    return _sse_response(
        [
            {
                'type': 'response.output_item.done',
                'sequence_number': 1,
                'response_id': response_id,
                'output_index': 0,
                'item': item,
            },
            {
                'type': 'response.completed',
                'sequence_number': 2,
                'response': {'id': response_id, 'output': [item], 'usage': {}},
            },
        ],
        route_idx=route_idx,
    )


def _tools(results):
    async def lookup():
        results.append(f'result {len(results) + 1}')
        return results[-1]

    return {
        'lookup': {
            'callable': lookup,
            'spec': {'parameters': {'properties': {}}},
            'type': 'function',
            'direct': False,
        }
    }


def _metadata(results, **extra):
    return {
        'chat_id': 'chat_1',
        'message_id': 'message_1',
        'session_id': 'session_1',
        'params': {},
        'tools': _tools(results),
        **extra,
    }


def _call_ids(messages):
    return Counter(call['id'] for message in messages for call in message.get('tool_calls') or [])


def _result_ids(messages):
    return Counter(message['tool_call_id'] for message in messages if message.get('role') == 'tool')


def _capture(monkeypatch, responses):
    requests = []

    async def fake_generate_chat_completion(request, form_data, user, bypass_system_prompt=False):
        requests.append(json.loads(json.dumps(form_data['messages'], default=str)))
        return responses[len(requests) - 1]()

    monkeypatch.setattr(middleware, 'generate_chat_completion', fake_generate_chat_completion)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_BACKGROUND_RESUME', False)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', False)
    return requests


def _final():
    return _sse_response([_completed_response_event(response_id='resp_final', sequence_number=3)], route_idx=2)


@pytest.mark.anyio
async def test_each_tool_round_is_sent_once_in_every_followup(monkeypatch):
    requests = _capture(
        monkeypatch,
        [
            lambda: _tool_call_response('call_2', 'resp_2'),
            lambda: _tool_call_response('call_3', 'resp_3'),
            lambda: _tool_call_response('call_4', 'resp_4'),
            _final,
        ],
    )
    results = []
    form_data = {
        'model': 'gpt-5-long',
        'stream': True,
        'messages': [{'role': 'user', 'content': 'Look it up'}],
        'metadata': _metadata(results),
    }

    events, upserts = await _run_streaming_handler(
        monkeypatch, _tool_call_response('call_1', 'resp_1'), form_data=form_data
    )

    assert len(requests) == 4
    for round_number, messages in enumerate(requests, start=1):
        expected = {f'call_{n}': 1 for n in range(1, round_number + 1)}
        assert dict(_call_ids(messages)) == expected
        assert dict(_result_ids(messages)) == expected
        assert sum(message.get('role') == 'user' for message in messages) == 1
    # The request grows by one round each time, not by the whole history again.
    sizes = [len(messages) for messages in requests]
    assert [b - a for a, b in zip(sizes, sizes[1:])] == [2, 2, 2]
    assert results == ['result 1', 'result 2', 'result 3', 'result 4']
    assert not any(event.get('data', {}).get('error') for event in events)
    assert upserts[-1]['done'] is True
    # The stored reply still holds every call and result, once.
    stored = upserts[-1]['output']
    assert Counter(item['call_id'] for item in stored if item['type'] == 'function_call') == Counter(
        {f'call_{n}': 1 for n in range(1, 5)}
    )


@pytest.mark.anyio
async def test_preloaded_tool_results_are_not_sent_again(monkeypatch):
    """Memory recall is preloaded: it is in the request messages and at the front of the output."""
    requests = _capture(monkeypatch, [lambda: _tool_call_response('call_2', 'resp_2'), _final])
    preloaded = [
        _function_call('call_memory', name='recall_memories'),
        {
            'type': 'function_call_output',
            'id': 'fco_memory',
            'call_id': 'call_memory',
            'status': 'completed',
            'output': [{'type': 'input_text', 'text': 'remembered facts'}],
        },
    ]
    results = []
    form_data = {
        'model': 'gpt-5-long',
        'stream': True,
        'messages': [
            {'role': 'user', 'content': 'Look it up'},
            *middleware.convert_output_to_messages(preloaded, raw=True),
        ],
        'metadata': _metadata(results, initial_output=preloaded),
    }

    await _run_streaming_handler(monkeypatch, _tool_call_response('call_1', 'resp_1'), form_data=form_data)

    assert len(requests) == 2
    assert dict(_call_ids(requests[0])) == {'call_memory': 1, 'call_1': 1}
    assert dict(_result_ids(requests[0])) == {'call_memory': 1, 'call_1': 1}
    assert dict(_call_ids(requests[1])) == {'call_memory': 1, 'call_1': 1, 'call_2': 1}
    assert dict(_result_ids(requests[1])) == {'call_memory': 1, 'call_1': 1, 'call_2': 1}
    assert json.dumps(requests[1]).count('remembered facts') == 1


@pytest.mark.anyio
async def test_followup_after_interrupted_stream_keeps_its_text_once(monkeypatch):
    """A follow-up stream breaks after writing text; the retry asks for another tool."""
    monkeypatch.setattr(middleware, 'CHAT_RESPONSE_STREAM_RETRY_ATTEMPTS', 1)
    monkeypatch.setattr(middleware, 'RESPONSES_API_CONTEXTUAL_RETRY_TOOL_ALLOWLIST', set())

    def interrupted():
        return _sse_response(
            [
                {
                    'type': 'response.output_item.done',
                    'sequence_number': 1,
                    'response_id': 'resp_broken',
                    'output_index': 0,
                    'item': {
                        'type': 'message',
                        'id': 'msg_partial',
                        'status': 'completed',
                        'role': 'assistant',
                        'content': [{'type': 'output_text', 'text': 'Partial answer so far.'}],
                    },
                }
            ],
            route_idx=2,
        )

    requests = _capture(
        monkeypatch,
        [interrupted, lambda: _tool_call_response('call_2', 'resp_retry'), _final],
    )
    results = []
    form_data = {
        'model': 'gpt-5-long',
        'stream': True,
        'messages': [{'role': 'user', 'content': 'Look it up'}],
        'metadata': _metadata(results),
    }

    events, upserts = await _run_streaming_handler(
        monkeypatch, _tool_call_response('call_1', 'resp_1'), form_data=form_data
    )

    assert len(requests) == 3
    # 1: follow-up to the first tool call. 2: the retry, rebuilt from the cleaned reply. 3: follow-up to call_2.
    assert dict(_call_ids(requests[0])) == {'call_1': 1}
    assert any('interrupted before a final response.completed event' in str(m.get('content')) for m in requests[1])
    last = requests[2]
    assert dict(_call_ids(last)) == {'call_1': 1, 'call_2': 1}
    assert dict(_result_ids(last)) == {'call_1': 1, 'call_2': 1}
    assert json.dumps(last).count('Partial answer so far.') == 1
    assert not any(event.get('data', {}).get('error') for event in events)


@pytest.mark.anyio
async def test_continue_with_tool_call_sends_only_the_new_part(monkeypatch):
    requests = _capture(monkeypatch, [_final])
    prefix = {
        'id': 'msg_prefix',
        'type': 'message',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': 'Hello '}],
    }

    async def stream():
        yield 'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
        call = {'index': 0, 'id': 'call_1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}
        yield 'data: ' + json.dumps({'choices': [{'delta': {'tool_calls': [call]}}]}) + '\n\n'
        yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield 'data: [DONE]\n\n'

    results = []
    await _run_streaming_handler(
        monkeypatch,
        StreamingResponse(stream(), media_type='text/event-stream'),
        form_data={
            'model': 'claude-test',
            'stream': True,
            'messages': [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello '}],
            'metadata': _metadata(results, assistant_message_id='message_1'),
        },
        assistant_message={'content': 'Hello ', 'output': [prefix]},
    )

    assert len(requests) == 1
    messages = requests[0]
    assert dict(_call_ids(messages)) == {'call_1': 1}
    assert dict(_result_ids(messages)) == {'call_1': 1}
    serialized = json.dumps(messages)
    assert serialized.count('Hello ') == 1
    assert serialized.count('world') == 1

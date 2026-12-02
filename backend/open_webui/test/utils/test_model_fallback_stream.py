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


# --- tool follow-up requests: the request holds the earlier rounds, so another model can continue from it ---

from collections import Counter

from fastapi import HTTPException
from fastapi.responses import JSONResponse


def _call(call_id):
    return {'type': 'function_call', 'id': f'fc_{call_id}', 'call_id': call_id, 'name': 'lookup', 'arguments': '{}',
            'status': 'completed'}


def _tool_call_stream(call_id, response_id):
    item = _call(call_id)
    return _sse_response(
        [
            {'type': 'response.output_item.done', 'sequence_number': 1, 'response_id': response_id, 'output_index': 0,
             'item': item},
            {'type': 'response.completed', 'sequence_number': 2,
             'response': {'id': response_id, 'output': [item], 'usage': {}}},
        ],
        route_idx=2,
    )


def _final_stream():
    return _sse_response(
        [_completed_response_event(response_id='resp_final', sequence_number=2, text='final answer')], route_idx=2
    )


def _script(monkeypatch, steps, candidates=('fallback-model',)):
    requests = _setup(monkeypatch, candidates)
    requests.clear()

    async def fake_generate_chat_completion(request, form_data, user, bypass_system_prompt=False):
        requests.append({'model': form_data['model'], 'messages': json.loads(json.dumps(form_data['messages'])),
                         'bypass': bypass_system_prompt})
        step = steps[len(requests) - 1]
        if isinstance(step, Exception):
            raise step
        return step()

    monkeypatch.setattr(middleware, 'generate_chat_completion', fake_generate_chat_completion)
    return requests


def _tool_form(results):
    async def lookup():
        results.append(f'result {len(results) + 1}')
        return results[-1]

    form = _form(tools={'lookup': {'callable': lookup, 'spec': {'parameters': {'properties': {}}}, 'type': 'function',
                                   'direct': False}})
    return form


def _ids(messages):
    calls = Counter(call['id'] for m in messages for call in m.get('tool_calls') or [])
    results = Counter(m['tool_call_id'] for m in messages if m.get('role') == 'tool')
    return dict(calls), dict(results)


@pytest.mark.anyio
async def test_overload_in_a_tool_followup_stream_continues_on_the_fallback(monkeypatch):
    requests = _script(
        monkeypatch,
        [
            _overloaded_stream,  # follow-up to call_1 on the picked model
            lambda: _tool_call_stream('call_2', 'resp_fb_1'),  # the fallback replays it and asks for another tool
            _final_stream,  # the next round stays on the fallback
        ],
    )
    results = []

    events, upserts = await _run_streaming_handler(
        monkeypatch, _tool_call_stream('call_1', 'resp_1'), form_data=_tool_form(results)
    )

    assert [r['model'] for r in requests] == ['origin-model', 'fallback-model', 'fallback-model']
    assert all(r['bypass'] is True for r in requests)
    # The fallback gets the very request that failed: the first tool round, once.
    assert requests[1]['messages'] == requests[0]['messages']
    assert _ids(requests[1]['messages']) == ({'call_1': 1}, {'call_1': 1})
    assert _ids(requests[2]['messages']) == ({'call_1': 1, 'call_2': 1}, {'call_1': 1, 'call_2': 1})
    # Tools ran once each; nothing already done was repeated.
    assert results == ['result 1', 'result 2']
    assert len(_fallback_lines(events)) == 1
    final = upserts[-1]
    assert final['done'] is True and not final.get('error')
    assert Counter(i['call_id'] for i in final['output'] if i['type'] == 'function_call') == Counter(
        {'call_1': 1, 'call_2': 1}
    )
    assert middleware.get_output_text(final['output']) == 'final answer'
    assert not any(e.get('data', {}).get('error') for e in events)


@pytest.mark.anyio
@pytest.mark.parametrize('refusal', ['response', 'exception'])
async def test_tool_followup_refused_before_the_stream_goes_to_the_fallback(monkeypatch, refusal):
    detail = 'auth_unavailable: no auth available (providers=codex, model=origin; last upstream error: server_is_overloaded)'
    refused = (
        (lambda: JSONResponse(status_code=503, content={'error': {'message': detail, 'type': 'server_error'}}))
        if refusal == 'response'
        else HTTPException(status_code=503, detail=detail)
    )
    requests = _script(monkeypatch, [refused, _final_stream])
    results = []

    events, upserts = await _run_streaming_handler(
        monkeypatch, _tool_call_stream('call_1', 'resp_1'), form_data=_tool_form(results)
    )

    assert [r['model'] for r in requests] == ['origin-model', 'fallback-model']
    assert requests[1]['messages'] == requests[0]['messages']
    assert results == ['result 1']
    assert len(_fallback_lines(events)) == 1
    final = upserts[-1]
    assert final['done'] is True and not final.get('error')
    assert middleware.get_output_text(final['output']) == 'final answer'


@pytest.mark.anyio
async def test_no_fallback_when_the_followup_stream_already_wrote_text(monkeypatch):
    text = {
        'type': 'response.output_item.done', 'sequence_number': 2, 'response_id': 'resp_origin', 'output_index': 0,
        'item': {'type': 'message', 'id': 'msg_1', 'status': 'completed', 'role': 'assistant',
                 'content': [{'type': 'output_text', 'text': 'Partial answer already shown.'}]},
    }
    requests = _script(monkeypatch, [lambda: _overloaded_stream(text), _final_stream])
    results = []

    events, upserts = await _run_streaming_handler(
        monkeypatch, _tool_call_stream('call_1', 'resp_1'), form_data=_tool_form(results)
    )

    assert [r['model'] for r in requests] == ['origin-model']
    assert not _fallback_lines(events)


@pytest.mark.anyio
async def test_tool_followup_request_errors_stay_errors(monkeypatch):
    too_long = lambda: JSONResponse(
        status_code=400,
        content={'error': {'message': 'Your input exceeds the context window of this model.',
                           'type': 'invalid_request_error', 'code': 'context_length_exceeded'}},
    )
    requests = _script(monkeypatch, [too_long, _final_stream])
    results = []

    events, upserts = await _run_streaming_handler(
        monkeypatch, _tool_call_stream('call_1', 'resp_1'), form_data=_tool_form(results)
    )

    assert [r['model'] for r in requests] == ['origin-model']
    assert not _fallback_lines(events)
    assert any(e.get('data', {}).get('error') for e in events)


@pytest.mark.anyio
async def test_tool_followup_with_no_fallback_left_reports_the_error(monkeypatch):
    refused = lambda: JSONResponse(status_code=503, content={'error': {'message': 'server_is_overloaded'}})
    requests = _script(monkeypatch, [refused, refused], candidates=('fallback-model',))
    results = []

    events, upserts = await _run_streaming_handler(
        monkeypatch, _tool_call_stream('call_1', 'resp_1'), form_data=_tool_form(results)
    )

    assert [r['model'] for r in requests] == ['origin-model', 'fallback-model']
    assert any(e.get('data', {}).get('error') for e in events)


@pytest.mark.anyio
async def test_tool_rounds_after_a_first_round_switch_stay_on_the_fallback(monkeypatch):
    requests = _script(
        monkeypatch,
        [
            lambda: _tool_call_stream('call_1', 'resp_fb_1'),  # the fallback answers the first request with a tool call
            _final_stream,  # its follow-up
        ],
    )
    results = []

    events, upserts = await _run_streaming_handler(monkeypatch, _overloaded_stream(), form_data=_tool_form(results))

    assert [r['model'] for r in requests] == ['fallback-model', 'fallback-model']
    assert results == ['result 1']
    assert len(_fallback_lines(events)) == 1
    assert upserts[-1]['done'] is True and not upserts[-1].get('error')

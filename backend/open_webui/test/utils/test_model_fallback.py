import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from open_webui.models.models import ModelForm, ModelMeta
from open_webui.routers import openai
from open_webui.utils import model_fallback as mf


def info(model_id, base=None, fallbacks=None, user_id='owner'):
    meta = SimpleNamespace(model_dump=lambda: {'fallback_model_ids': fallbacks})
    row = SimpleNamespace(id=model_id, base_model_id=base, meta=meta, user_id=user_id)
    row.model_copy = lambda update: SimpleNamespace(**{**row.__dict__, **update})
    return row


def preset(model_id, base):
    return {'id': model_id, 'owned_by': 'openai', 'preset': True, 'info': {'id': model_id, 'base_model_id': base}}


def bare(model_id):
    return {'id': model_id, 'owned_by': 'openai', 'urlIdx': 0}


def request_with(models):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(MODELS=models)))


ADMIN = SimpleNamespace(id='admin', role='admin')


@pytest.fixture
def rows(monkeypatch):
    table = {}
    monkeypatch.setattr(mf.Models, 'get_model_by_id', AsyncMock(side_effect=lambda model_id: table.get(model_id)))
    return table


def test_meta_and_form_normalize_the_list():
    meta = ModelMeta(fallback_model_ids=[' a ', 'a', '', 'agent:x:y:z', 'b', 3, *[f'm{i}' for i in range(10)]])
    assert meta.fallback_model_ids == ['a', 'b', 'm0', 'm1', 'm2', 'm3', 'm4', 'm5']
    assert ModelMeta(fallback_model_ids=[]).fallback_model_ids is None
    form = ModelForm(id='self', name='Self', meta={'fallback_model_ids': ['self', 'other']}, params={})
    assert form.meta.fallback_model_ids == ['other']
    with pytest.raises(ValueError):
        ModelMeta(fallback_model_ids='other')


def test_unavailable_reason_follows_the_base_chain():
    models = {'sol': preset('sol', 'gpt-sol'), 'outer': preset('outer', 'sol'), 'astra': preset('astra', 'gpt-astra')}
    models['gpt-astra'] = bare('gpt-astra')
    assert mf.model_unavailable_reason(models, 'missing') == 'model_missing'
    assert mf.model_unavailable_reason(models, 'sol') == 'base_missing'
    assert mf.model_unavailable_reason(models, 'outer') == 'base_missing'
    assert mf.model_unavailable_reason(models, 'astra') is None
    assert mf.model_unavailable_reason(models, 'gpt-astra') is None


@pytest.mark.asyncio
async def test_candidates_are_breadth_first_without_cycles(rows):
    rows.update(
        sol=info('sol', 'gpt-sol', ['astra', 'gpt-6.1-sol']),
        astra=info('astra', 'gpt-astra', ['sol', 'gpt-luna']),
        **{'gpt-luna': info('gpt-luna', None, ['gpt-terra'])},
    )
    assert await mf.fallback_candidates('sol') == ['astra', 'gpt-6.1-sol', 'gpt-luna', 'gpt-terra']


@pytest.mark.asyncio
async def test_pick_prefers_listed_order_and_chooses_mode(rows):
    rows.update(sol=info('sol', 'gpt-sol', ['astra', 'gpt-6.1-sol']), astra=info('astra', 'gpt-astra'))
    models = {
        'sol': preset('sol', 'gpt-sol'),
        'astra': preset('astra', 'gpt-astra'),
        'gpt-astra': bare('gpt-astra'),
        'gpt-6.1-sol': bare('gpt-6.1-sol'),
    }
    request = request_with(models)

    first = await mf.pick_fallback(request, ADMIN, 'sol')
    assert (first['id'], first['mode']) == ('astra', 'model')

    second = await mf.pick_fallback(request, ADMIN, 'sol', tried={'astra'})
    assert (second['id'], second['mode']) == ('gpt-6.1-sol', 'base')

    del models['gpt-astra']  # astra's own base is gone too
    skipped = await mf.pick_fallback(request, ADMIN, 'sol')
    assert skipped['id'] == 'gpt-6.1-sol'

    assert await mf.pick_fallback(request, ADMIN, 'sol', tried={'gpt-6.1-sol'}) is None


@pytest.mark.asyncio
async def test_users_only_get_fallbacks_they_may_use(rows, monkeypatch):
    rows.update(sol=info('sol', 'gpt-sol', ['astra', 'gpt-6.1-sol']), astra=info('astra', 'gpt-astra'))
    models = {
        'sol': preset('sol', 'gpt-sol'),
        'astra': preset('astra', 'gpt-astra'),
        'gpt-astra': bare('gpt-astra'),
        'gpt-6.1-sol': bare('gpt-6.1-sol'),
    }
    user = SimpleNamespace(id='u', role='user')
    denied = AsyncMock(side_effect=Exception('Model not found'))
    monkeypatch.setattr('open_webui.utils.models.check_model_access', denied)
    monkeypatch.setattr('open_webui.utils.access_control.has_base_model_access', AsyncMock(return_value=False))
    assert await mf.pick_fallback(request_with(models), user, 'sol') is None

    monkeypatch.setattr('open_webui.utils.access_control.has_base_model_access', AsyncMock(return_value=True))
    picked = await mf.pick_fallback(request_with(models), user, 'sol')
    assert (picked['id'], picked['mode']) == ('gpt-6.1-sol', 'base')


@pytest.mark.parametrize(
    'error,status,expected',
    [
        ({'type': 'error', 'error': {'code': 'server_is_overloaded', 'message': 'Our servers are overloaded'}}, None, True),
        ('auth_unavailable: no auth available (model=gpt-6.2-sol)', 503, True),
        ('Model not found', None, True),
        ({'code': 'rate_limit_exceeded', 'message': 'slow down'}, 429, True),
        ({'code': 'context_length_exceeded', 'message': 'too long'}, 400, False),
        ({'code': 'invalid_request_error', 'message': 'bad tool schema'}, 400, False),
        ('Provider returned HTTP 503', 503, True),
        ({'code': 'stream_read_error', 'message': 'stream_read_error'}, None, False),
        ({'code': 'content_policy_violation', 'message': 'blocked'}, 500, False),
    ],
)
def test_only_unavailable_errors_trigger_fallback(error, status, expected):
    assert mf.is_fallback_error(error, status) is expected


def test_fallback_only_before_answer_text_or_tool_side_effects():
    reasoning = {'type': 'reasoning', 'summary': [{'text': 'thinking'}]}
    search = {'type': 'web_search_call', 'status': 'completed'}
    empty = {'type': 'message', 'content': [{'type': 'output_text', 'text': ' '}]}
    answer = {'type': 'message', 'content': [{'type': 'output_text', 'text': 'Hi'}]}
    tool = {'type': 'function_call', 'name': 'add_memory'}
    assert mf.output_allows_fallback([])
    assert mf.output_allows_fallback([reasoning, search, empty])
    assert not mf.output_allows_fallback([reasoning, answer])
    assert not mf.output_allows_fallback([tool])


def test_apply_fallback_sets_model_or_base_swap():
    metadata = {'model_id': 'sol'}
    form = {'model': 'sol', 'reasoning_effort_level': 'high', 'messages': []}
    swapped = mf.apply_fallback_to_form_data(form, metadata, 'sol', {'id': 'gpt-6.1-sol', 'mode': 'base'})
    assert swapped['model'] == 'sol'
    assert metadata[mf.FALLBACK_BASE_MODELS_KEY] == {'sol': 'gpt-6.1-sol'}
    assert 'reasoning_effort_level' not in swapped and form['reasoning_effort_level'] == 'high'

    replaced = mf.apply_fallback_to_form_data(swapped, metadata, 'sol', {'id': 'astra', 'mode': 'model'})
    assert replaced['model'] == 'astra' and mf.FALLBACK_BASE_MODELS_KEY not in metadata


@pytest.mark.asyncio
async def test_next_fallback_skips_what_this_reply_already_tried(rows):
    rows.update(sol=info('sol', 'gpt-sol', ['astra', 'gpt-6.1-sol']), astra=info('astra', 'gpt-astra'))
    models = {
        'sol': preset('sol', 'gpt-sol'),
        'astra': preset('astra', 'gpt-astra'),
        'gpt-astra': bare('gpt-astra'),
        'gpt-6.1-sol': bare('gpt-6.1-sol'),
    }
    request = request_with(models)
    metadata = {'model_id': 'sol'}
    mf.fallback_state(metadata)
    first = await mf.next_fallback(request, ADMIN, metadata)
    mf.record_fallback(metadata, first, 'upstream_error')
    second = await mf.next_fallback(request, ADMIN, metadata)
    mf.record_fallback(metadata, second, 'upstream_error')
    assert [first['id'], second['id']] == ['astra', 'gpt-6.1-sol']
    assert await mf.next_fallback(request, ADMIN, metadata) is None
    assert metadata[mf.FALLBACK_STATE_KEY]['active']['id'] == 'gpt-6.1-sol'


@pytest.mark.asyncio
@pytest.mark.parametrize('internal, sent_model', [(True, 'gpt-6.2-astra'), (False, 'gpt-6.2-sol')])
async def test_router_swaps_the_base_model_only_for_the_servers_own_dispatch(monkeypatch, internal, sent_model):
    # The swap is the server's fallback decision. The same metadata in a request from outside is dropped,
    # or anyone with access to a preset could choose its upstream model.
    params = {'custom_params': {'reasoning': {'summary': 'auto', 'effort': 'xhigh'}}}
    row = SimpleNamespace(
        id='daily-sol',
        base_model_id='gpt-6.2-sol',
        params=SimpleNamespace(model_dump=lambda: deepcopy(params)),
    )
    row.model_dump = lambda: {'id': 'daily-sol', 'base_model_id': 'gpt-6.2-sol', 'meta': {}}
    monkeypatch.setattr(
        openai.Models, 'get_model_by_id', AsyncMock(side_effect=lambda id: row if id == 'daily-sol' else None)
    )
    monkeypatch.setattr(openai.Config, 'get', AsyncMock(return_value=True))
    monkeypatch.setattr(openai, 'check_model_access', AsyncMock())
    monkeypatch.setattr(
        openai, 'get_openai_connection', AsyncMock(return_value=('https://cpa.example/v1', 'k', {}))
    )
    monkeypatch.setattr(openai, 'get_headers_and_cookies', AsyncMock(return_value=({}, {})))
    monkeypatch.setattr(openai, 'cleanup_response', AsyncMock())
    monkeypatch.setattr(openai, 'start_generation_status', AsyncMock(return_value=None))
    fallback_model = {'id': 'gpt-6.2-astra', 'urlIdx': 0}
    own_base = {'id': 'gpt-6.2-sol', 'urlIdx': 0}
    monkeypatch.setattr(openai, 'get_all_models', AsyncMock(return_value={'data': [fallback_model, own_base]}))
    response = SimpleNamespace(
        status=200, headers={'Content-Type': 'application/json'}, json=AsyncMock(return_value={'choices': []})
    )
    session = SimpleNamespace(request=AsyncMock(return_value=response))
    monkeypatch.setattr(openai, 'get_session', AsyncMock(return_value=session))
    request = SimpleNamespace(
        state=SimpleNamespace(
            bypass_system_prompt=True, client_reasoning_effort_supplied=False, internal_chat_dispatch=internal
        ),
        app=SimpleNamespace(
            state=SimpleNamespace(OPENAI_MODELS={'gpt-6.2-astra': fallback_model, 'gpt-6.2-sol': own_base})
        ),
    )
    body = {
        'model': 'daily-sol',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'stream': False,
        'metadata': {mf.FALLBACK_BASE_MODELS_KEY: {'daily-sol': 'gpt-6.2-astra'}},
    }
    await openai.generate_chat_completion(request, body, SimpleNamespace(role='admin'))
    sent = json.loads(session.request.call_args.kwargs['data'])
    assert sent['model'] == sent_model
    assert sent['reasoning'] == {'effort': 'xhigh', 'summary': 'auto'}

    # Another model's swap never applies to this one.
    body['metadata'] = {mf.FALLBACK_BASE_MODELS_KEY: {'other': 'gpt-6.2-astra'}}
    request.app.state.OPENAI_MODELS['gpt-6.2-sol'] = {'id': 'gpt-6.2-sol', 'urlIdx': 0}
    await openai.generate_chat_completion(request, body, SimpleNamespace(role='admin'))
    assert json.loads(session.request.call_args.kwargs['data'])['model'] == 'gpt-6.2-sol'


# --- replies stopped by the provider's safety check ------------------------------------------------

CYBER = {
    'type': 'error',
    'error': {
        'code': 'cyber_policy',
        'message': 'This content was flagged for possible cybersecurity risk.',
        'param': None,
        'type': 'invalid_request',
    },
    'sequence_number': 190,
}


def policy_info(model_id, base=None, fallbacks=None, policy=None):
    row = info(model_id, base, fallbacks)
    row.meta = SimpleNamespace(model_dump=lambda: {'fallback_model_ids': fallbacks, 'policy_fallback_model_ids': policy})
    return row


def test_policy_errors_are_their_own_kind():
    assert mf.is_policy_error(CYBER) and not mf.is_fallback_error(CYBER)
    assert mf.fallback_kind(CYBER) == 'policy'
    assert mf.fallback_kind({'error': CYBER['error']}, 400) == 'policy'
    assert mf.fallback_kind('auth_unavailable: no auth available', 503) == 'unavailable'
    assert mf.fallback_kind({'code': 'content_policy_violation', 'message': 'blocked'}, 500) is None
    assert mf.fallback_kind({'code': 'context_length_exceeded'}, 400) is None
    assert mf.fallback_reason('policy') == 'policy' and mf.fallback_reason('unavailable') == 'upstream_error'
    # An error response carries the code in its body; the message alone is what the detail helper returns.
    refused = SimpleNamespace(status_code=400, body=json.dumps({'error': CYBER['error']}).encode())
    assert mf.response_fallback_kind(refused) == 'policy'
    worded = SimpleNamespace(status_code=400, body=json.dumps({'error': {'message': CYBER['error']['message']}}).encode())
    assert mf.response_fallback_kind(worded) == 'policy'
    busy = SimpleNamespace(status_code=503, body=json.dumps({'error': {'message': 'server_is_overloaded'}}).encode())
    assert mf.response_fallback_kind(busy) == 'unavailable'
    too_long = SimpleNamespace(status_code=400, body=json.dumps({'error': {'code': 'context_length_exceeded'}}).encode())
    assert mf.response_fallback_kind(too_long) is None


def test_meta_keeps_a_separate_policy_list():
    meta = ModelMeta(policy_fallback_model_ids=[' opus ', 'opus', 'agent:x:y:z', ''])
    assert meta.policy_fallback_model_ids == ['opus'] and meta.fallback_model_ids is None
    form = ModelForm(id='self', name='Self', meta={'policy_fallback_model_ids': ['self', 'opus']}, params={})
    assert form.meta.policy_fallback_model_ids == ['opus']
    assert mf.get_policy_fallback_model_ids({'policy_fallback_model_ids': ['a', 'self']}, 'self') == ['a']
    assert mf.get_policy_fallback_model_ids({'fallback_model_ids': ['a']}) == []


@pytest.mark.asyncio
async def test_policy_fallback_uses_only_the_models_own_policy_list(rows):
    rows.update(
        sol=policy_info('sol', 'gpt-sol', ['astra'], ['opus', 'haiku']),
        astra=policy_info('astra', 'gpt-astra', ['sol'], ['other']),
        opus=policy_info('opus', 'claude-opus', ['astra']),
        haiku=policy_info('haiku', 'claude-haiku'),
    )
    models = {
        'sol': preset('sol', 'gpt-sol'),
        'astra': preset('astra', 'gpt-astra'),
        'opus': preset('opus', 'claude-opus'),
        'haiku': preset('haiku', 'claude-haiku'),
        'other': preset('other', 'claude-opus'),
        **{base: bare(base) for base in ('gpt-sol', 'gpt-astra', 'claude-opus', 'claude-haiku')},
    }
    request = request_with(models)
    assert await mf.fallback_candidates('sol', kind='policy') == ['opus', 'haiku']
    assert await mf.fallback_candidates('sol') == ['astra']
    assert await mf.fallback_candidates('opus', kind='policy') == []

    metadata = {'model_id': 'sol'}
    mf.fallback_state(metadata)
    first = await mf.next_fallback(request, ADMIN, metadata, kind='policy')
    assert (first['id'], first['mode']) == ('opus', 'model')
    mf.record_fallback(metadata, first, mf.POLICY_REASON)
    assert metadata[mf.FALLBACK_STATE_KEY]['policy'] is True
    # Once off the provider that stopped it, the reply never goes back to the ordinary list.
    second = await mf.next_fallback(request, ADMIN, metadata)
    assert second['id'] == 'haiku'
    mf.record_fallback(metadata, second, 'upstream_error')
    assert await mf.next_fallback(request, ADMIN, metadata) is None

    untouched = {'model_id': 'sol'}
    mf.fallback_state(untouched)
    assert (await mf.next_fallback(request, ADMIN, untouched))['id'] == 'astra'
    rows['sol'] = policy_info('sol', 'gpt-sol', ['astra'])
    assert await mf.next_fallback(request, ADMIN, {'model_id': 'sol'}, kind='policy') is None


def test_request_system_message_is_kept_and_put_back():
    user_system = {'role': 'system', 'content': 'About me'}
    form = {'messages': [deepcopy(user_system), {'role': 'user', 'content': 'hi'}]}
    metadata = {}
    mf.remember_request_system(form, metadata)
    form['messages'][0]['content'] = 'PROMPT-SOL\nAbout me'  # what sending the request does
    mf.remember_request_system(form, metadata)  # a later call keeps the first copy
    restored = mf.restore_request_system(form['messages'], metadata)
    assert restored == [user_system, {'role': 'user', 'content': 'hi'}]
    assert form['messages'][0]['content'] == 'PROMPT-SOL\nAbout me'

    bare_meta = {}
    mf.remember_request_system({'messages': [{'role': 'user', 'content': 'hi'}]}, bare_meta)
    sent = [{'role': 'system', 'content': 'PROMPT-SOL'}, {'role': 'user', 'content': 'hi'}]
    assert mf.restore_request_system(sent, bare_meta) == [{'role': 'user', 'content': 'hi'}]
    assert mf.restore_request_system(sent, {}) is None


def test_policy_status_says_what_happened():
    request = request_with({'sol': {'id': 'sol', 'name': 'Sol'}})
    status = mf.fallback_status(request, 'sol', {'id': 'opus', 'mode': 'model', 'name': 'Opus'}, mf.POLICY_REASON)
    assert status['reason'] == 'policy' and 'safety check' in status['description']
    plain = mf.fallback_status(request, 'sol', {'id': 'astra', 'mode': 'model', 'name': 'Astra'}, 'upstream_error')
    assert 'unavailable' in plain['description']

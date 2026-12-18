"""A conversation others can reply in is a copy without private context, and stays without it."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from open_webui.internal import db as db_module
from open_webui.models import chats as chats_module
from open_webui.models import shared_chats
from open_webui.models.chats import Chat, Chats
from open_webui.utils import chat_privacy, memory as memory_utils
from open_webui.utils.memory_system import collaboration
from open_webui.utils.memory_system.collaboration import SHARED_CHAT_TOOL_NAMES, collaborative_meta

CANARY = 'CANARY-collab'
OWNER, OTHER = SimpleNamespace(id='owner', role='user'), SimpleNamespace(id='other', role='user')
ADMIN = SimpleNamespace(id='admin', role='admin')


@pytest.fixture
async def chats(monkeypatch, tmp_path):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "webui.db"}')
    async with engine.begin() as conn:
        await conn.run_sync(Chat.__table__.create)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(db_module, 'AsyncSessionLocal', lambda: maker())

    async def add(chat_id, owner='owner', meta=None, folder_id=None):
        async with maker() as session:
            session.add(Chat(id=chat_id, user_id=owner, title=chat_id, chat={}, meta=meta or {}, folder_id=folder_id, created_at=1, updated_at=1))
            await session.commit()

    await add('own')
    await add('copy', meta=collaborative_meta('own'))
    await add('in-folder', folder_id='folder')
    await add('run', meta={'automation_id': 'automation'})
    yield SimpleNamespace(add=add)
    await engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    'chat_id, user_id, allowed',
    [
        (None, 'owner', True),
        ('', 'owner', True),
        ('temporary:session:1', 'owner', True),
        ('local:1', 'owner', True),
        ('folder:abc', 'owner', True),
        ('channel:abc', 'owner', False),
        ('own', 'owner', True),
        ('own', 'other', False),
        ('own', None, False),
        ('copy', 'owner', False),  # its owner included
        ('copy', 'other', False),
        ('no-such-chat', 'owner', False),
        (123, 'owner', False),
    ],
)
async def test_private_context_is_for_ones_own_ordinary_conversation(chats, chat_id, user_id, allowed):
    assert await collaboration.private_context_allowed(chat_id, user_id) is allowed


@pytest.mark.anyio
async def test_private_context_is_refused_when_ownership_cannot_be_read(monkeypatch):
    monkeypatch.setattr(db_module, 'AsyncSessionLocal', lambda: (_ for _ in ()).throw(RuntimeError('database is locked')))
    assert await collaboration.private_context_allowed('own', 'owner') is False
    assert await collaboration.chat_is_collaborative('own') is True
    assert await collaboration.is_collaborative_copy('copy') is False


@pytest.mark.anyio
async def test_two_questions_about_a_copy_err_on_opposite_sides(chats):
    # Whether to send others a projection: yes when unsure. Whether it is open to others: no when unsure.
    assert [await collaboration.chat_is_collaborative(c) for c in ('own', 'copy', 'no-such-chat')] == [False, True, True]
    assert [await collaboration.is_collaborative_copy(c) for c in ('own', 'copy', 'no-such-chat')] == [False, True, False]


@pytest.mark.anyio
async def test_memory_context_is_off_where_private_context_is(chats, monkeypatch):
    monkeypatch.setattr(memory_utils.Config, 'get', AsyncMock(return_value=True))
    monkeypatch.setattr(memory_utils, 'has_permission', AsyncMock(return_value=True))
    features = {'memory': True}
    assert await memory_utils.memory_context_enabled(OWNER, features, 'own') is True
    assert await memory_utils.memory_context_enabled(OWNER, features, None) is True
    assert await memory_utils.memory_context_enabled(OWNER, features, 'copy') is False
    assert await memory_utils.memory_context_enabled(OTHER, features, 'own') is False
    assert await memory_utils.memory_context_enabled(OWNER, {}, 'own') is False


def test_only_tool_groups_that_read_no_private_store_are_offered():
    model_allows = lambda category, default=True: category != 'video_generation'
    allowed = collaboration.shared_chat_tool_gate(model_allows)
    assert [c for c in ('time', 'web_search', 'image_generation', 'code_interpreter', 'tasks') if allowed(c)] == [
        'time', 'web_search', 'image_generation', 'code_interpreter', 'tasks'
    ]
    assert not allowed('video_generation')  # the model's own setting still counts
    for category in ('memory', 'chats', 'notes', 'knowledge', 'files', 'users', 'channels', 'calendar', 'automations',
                     'skills', 'tools', 'subagents', 'notifications', 'visualizations', 'user_input', 'anything-new'):
        assert not allowed(category), category


@pytest.mark.anyio
async def test_each_way_into_someone_elses_conversation_has_its_own_switch(chats, monkeypatch):
    grant = AsyncMock(return_value=True)
    monkeypatch.setattr(chats_module.AccessGrants, 'has_access', grant)
    shared = SimpleNamespace(chat={'share_mode': 'continue'})
    monkeypatch.setattr(shared_chats.SharedChats, 'get_by_chat_id', AsyncMock(return_value=shared))
    from open_webui.utils.access_control import folders as folder_access
    from open_webui.models import automations as automation_models
    from open_webui.utils.access_control import automations as automation_access

    monkeypatch.setattr(chats_module.Folders, 'get_folder_by_id', AsyncMock(return_value=SimpleNamespace(id='folder', user_id='owner', parent_id=None, data={})))
    monkeypatch.setattr(folder_access, 'has_folder_access', AsyncMock(return_value=True))
    monkeypatch.setattr(automation_models.Automations, 'get_by_id', AsyncMock(return_value=SimpleNamespace(user_id='owner')))
    monkeypatch.setattr(automation_access, 'has_automation_access', AsyncMock(return_value=True))

    async def reach(chat_id, permission='read'):
        return await Chats.has_chat_access(chat_id, OTHER, permission=permission)

    for flag in ('ENABLE_CHAT_COLLABORATION', 'ENABLE_SHARED_FOLDERS', 'ENABLE_SHARED_AUTOMATION_CHATS'):
        monkeypatch.setattr(chats_module, flag, False)
    assert [await reach(c) for c in ('own', 'copy', 'in-folder', 'run')] == [False, False, False, False]
    assert await Chats.has_chat_access('own', OWNER, permission='write') is True
    assert await Chats.has_chat_access('own', ADMIN) is True and await Chats.has_chat_access('own', ADMIN, permission='write') is False

    monkeypatch.setattr(chats_module, 'ENABLE_CHAT_COLLABORATION', True)
    # Only the collaborative copy: a share row in continue mode on an ordinary conversation opens nothing.
    assert [await reach(c, 'write') for c in ('own', 'copy', 'in-folder', 'run')] == [False, True, False, False]
    monkeypatch.setattr(chats_module, 'ENABLE_SHARED_FOLDERS', True)
    assert [await reach(c) for c in ('own', 'copy', 'in-folder', 'run')] == [False, True, True, False]
    monkeypatch.setattr(chats_module, 'ENABLE_SHARED_AUTOMATION_CHATS', True)
    assert [await reach(c) for c in ('own', 'copy', 'in-folder', 'run')] == [False, True, True, True]


def test_a_share_others_can_reply_in_needs_a_collaborative_copy_and_the_switch(monkeypatch):
    monkeypatch.setattr(shared_chats, 'ENABLE_CHAT_COLLABORATION', True)
    assert shared_chats.allowed_share_mode('continue', collaborative_meta()) == 'continue'
    assert shared_chats.allowed_share_mode('continue', {}) is None
    assert shared_chats.allowed_share_mode('continue', None) is None
    assert shared_chats.allowed_share_mode(None, collaborative_meta()) is None
    monkeypatch.setattr(shared_chats, 'ENABLE_CHAT_COLLABORATION', False)
    assert shared_chats.allowed_share_mode('continue', collaborative_meta()) is None


def call(call_id, name, text=CANARY, hidden=False):
    return [
        {'type': 'function_call', 'id': call_id, 'call_id': call_id, 'name': name, 'arguments': '{"code": "1+1"}', 'status': 'completed',
         **({'hidden': True} if hidden else {}), 'internal': CANARY},
        {'type': 'function_call_output', 'id': 'out-' + call_id, 'call_id': call_id, 'status': 'completed',
         'output': [{'type': 'input_text', 'text': text, 'extra': CANARY}], 'files': [{'name': CANARY}]},
    ]


def test_others_see_the_calls_of_the_tools_a_copy_may_use_and_no_other():
    output = [
        *call('a', 'execute_code', text='2'),
        *call('b', 'bio'),
        *call('c', 'personal_context_search'),
        *call('d', 'execute_code', hidden=True),
        *call('e', 'some_custom_tool'),
        # The same id used by a kept and by a private tool: neither result can be told apart, both go.
        *call('f', 'execute_code'), {'type': 'function_call', 'id': 'f2', 'call_id': 'f', 'name': 'bio', 'arguments': '{}'},
        {'type': 'function_call_output', 'id': 'orphan', 'call_id': 'zzz', 'output': [{'type': 'input_text', 'text': CANARY}]},
        {'type': 'message', 'id': 'm', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'done'}]},
    ]
    message = {'id': 'x', 'role': 'assistant', 'content': 'done', 'output': output}
    strict = chat_privacy.shareable_message(message)
    assert [item['type'] for item in strict['output']] == ['message']
    shown = chat_privacy.shareable_message(message, SHARED_CHAT_TOOL_NAMES)
    assert CANARY not in json.dumps(shown)
    assert [(item['type'], item.get('call_id')) for item in shown['output']] == [
        ('function_call', 'a'), ('function_call_output', 'a'), ('message', None)
    ]
    assert shown['output'][0] == {'type': 'function_call', 'id': 'a', 'call_id': 'a', 'name': 'execute_code', 'arguments': '{"code": "1+1"}', 'status': 'completed'}
    assert shown['output'][1]['output'] == [{'type': 'input_text', 'text': '2'}]


def test_live_events_for_others_are_the_same_projection():
    keep = SHARED_CHAT_TOOL_NAMES
    completion = {'type': 'chat:completion', 'data': {
        'done': False, 'content': f'hi <memory_context>{CANARY}</memory_context>', 'usage': {'x': CANARY}, 'selected_model_id': 'public',
        'output': [*call('a', 'execute_code', text='2'), *call('b', 'recall_memories', hidden=True),
                   {'type': 'message', 'id': 'm', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'hi'}]}],
        'sources': [{'source': {'name': 'notes'}, 'document': [CANARY], 'metadata': [{'source': 'note-1'}]},
                    {'source': {'name': 'A', 'url': 'https://example.com'}, 'document': ['page'], 'metadata': [{'source': 'https://example.com'}]}],
        'error': {'content': CANARY}}}
    shared = chat_privacy.shareable_event(completion, keep)
    assert CANARY not in json.dumps(shared) and shared['type'] == 'chat:completion'
    assert set(shared['data']) == {'done', 'content', 'selected_model_id', 'output', 'sources', 'error'}
    assert [item['type'] for item in shared['data']['output']] == ['function_call', 'function_call_output', 'message']
    assert len(shared['data']['sources']) == 1

    turn = {'type': 'chat:messages', 'data': {'currentId': 'a1', 'internal': CANARY, 'messages': {
        'u1': {'id': 'u1', 'role': 'user', 'content': 'question', 'files': [{'type': 'file', 'id': 'f', 'file': {'data': {'content': CANARY}}}]},
        'a1': {'id': 'a1', 'role': 'assistant', 'content': '', 'statusHistory': [{'description': CANARY}]}}}}
    shared = chat_privacy.shareable_event(turn, keep)
    assert CANARY not in json.dumps(shared) and shared['data']['currentId'] == 'a1' and set(shared['data']['messages']) == {'u1', 'a1'}

    assert chat_privacy.shareable_event({'type': 'chat:active', 'data': {'active': False, 'x': CANARY}}, keep) == {'type': 'chat:active', 'data': {'active': False}}
    assert chat_privacy.shareable_event({'type': 'chat:message:error', 'data': {'error': {'content': CANARY}}}, keep)['data'] == {
        'error': {'content': chat_privacy.ERROR_TEXT}
    }
    # Nothing kept of the output: no empty list is sent, which the page would take for "no text".
    only_private = {'type': 'chat:completion', 'data': {'content': 'text so far', 'output': call('z', 'bio')}}
    assert chat_privacy.shareable_event(only_private, keep)['data'] == {'content': 'text so far'}
    assert chat_privacy.shareable_event({'type': 'source', 'data': {'source': {'name': 'n'}, 'document': [CANARY], 'metadata': [{'source': 'memory'}]}}, keep) is None
    for dropped in ('status', 'embeds', 'chat:title', 'something:new'):
        assert chat_privacy.shareable_event({'type': dropped, 'data': {'description': CANARY}}, keep) is None
    assert chat_privacy.shareable_event(None, keep) is None


def test_meta_of_a_copy_marks_it_for_good():
    meta = collaborative_meta('source')
    assert collaboration.is_collaborative(meta) and meta['memory_excluded'] is True and meta['collaboration_source'] == 'source'
    assert not collaboration.is_collaborative({'collaborative': 'true'}) and not collaboration.is_collaborative(None)


def test_a_turn_in_a_shared_conversation_takes_nothing_of_the_callers_own():
    form = {
        'model': 'public', 'tools': [{'type': 'function', 'name': 'mine'}], 'tool_ids': ['my-tool', 'server:mcp:mine'],
        'tool_servers': [{'url': 'http://mine'}], 'machine_id': 'my-machine', 'terminal_id': 'old', 'skill_ids': ['my-skill'],
        'files': [{'id': 'attached-on-purpose'}],
        'messages': [{'role': 'system', 'content': CANARY}, {'role': 'user', 'content': 'hello'}, 'not a message'],
    }
    metadata = {'tool_ids': ['my-tool'], 'tool_servers': [{'url': 'http://mine'}], 'filter_ids': ['my-filter'], 'machine_id': 'my-machine',
                'chat_context': {'mentioned_skill_ids': ['my-skill'], 'other': 1}, 'chat_id': 'copy', 'features': {'memory': True}}
    collaboration.without_personal_request_parts(form, metadata)
    assert form == {'model': 'public', 'files': [{'id': 'attached-on-purpose'}], 'messages': [{'role': 'user', 'content': 'hello'}, 'not a message']}
    assert metadata == {'tool_ids': [], 'tool_servers': [], 'filter_ids': [], 'machine_id': None,
                        'chat_context': {'mentioned_skill_ids': [], 'other': 1}, 'chat_id': 'copy', 'features': {'memory': True}}
    collaboration.without_personal_request_parts({}, {})  # nothing to take out is fine


def test_the_model_is_sent_a_shared_conversation_as_its_readers_see_it():
    reasoning = {'type': 'reasoning', 'id': 'r', 'encrypted_content': 'opaque-but-needed', 'summary': []}
    checkpoint = {'type': 'open_webui:context_compaction', 'call_id': 'k', 'summary': 'what was said so far', 'status': 'completed'}
    stored = {
        'id': 'a', 'role': 'assistant', 'model': 'public', 'usage': {'total': 3}, 'meta': {'task_id': 't'},
        'content': f'answer <memory_context>{CANARY}</memory_context>', 'contextSummary': 'what was said so far',
        'output': [*call('h', 'recall_memories', hidden=True), *call('b', 'bio'), *call('c', 'execute_code', text='2'), reasoning,
                   {'type': 'function_call_output', 'call_id': 'orphan', 'output': [{'type': 'input_text', 'text': CANARY}]},
                   {'type': 'mcp_call', 'id': 'm', 'output': CANARY}, {'type': 'file_search_call', 'results': [CANARY]},
                   {'type': 'something_new', 'text': CANARY}, checkpoint, 'junk'],
    }
    before = json.dumps(stored)
    safe = chat_privacy.replay_safe_message(stored, SHARED_CHAT_TOOL_NAMES)
    assert json.dumps(stored) == before
    # The summary of earlier context stays: it is made from this same view, and a copy is never compacted by hand.
    assert set(safe) == {'id', 'role', 'model', 'usage', 'meta', 'content', 'output', 'contextSummary'}
    # Kept items are the stored ones, whole (the provider needs them as they were); every other type goes.
    assert safe['output'] == [stored['output'][4], stored['output'][5], reasoning, checkpoint]
    assert CANARY not in safe['content'] and safe['content'].startswith('answer ')
    assert [i['type'] for i in chat_privacy.replay_safe_message(stored)['output']] == ['reasoning', 'open_webui:context_compaction']
    parts = chat_privacy.replay_safe_message({'role': 'user', 'content': [
        {'type': 'text', 'text': f'see <memory_context>{CANARY}</memory_context>'}, {'type': 'image_url', 'image_url': {'url': 'data:x'}}]})
    assert CANARY not in json.dumps(parts) and parts['content'][1] == {'type': 'image_url', 'image_url': {'url': 'data:x'}}
    assert chat_privacy.replay_safe_message('text') == 'text'


def test_only_the_server_marks_a_copy(monkeypatch):
    from open_webui.models.chats import ChatImportForm

    form = ChatImportForm(chat={'title': 't', 'history': {'messages': {}}},
                          meta={'collaborative': True, 'collaboration_source': 'x', 'memory_excluded': True, 'tags': ['a'], 'other': 1})
    model = Chats._chat_import_form_to_chat_model('owner', form)
    # An import, a clone or a fork that carries the marks makes an ordinary conversation; its other meta stays.
    assert model.meta == {'memory_excluded': True, 'other': 1}
    assert not collaboration.is_collaborative(model.meta)

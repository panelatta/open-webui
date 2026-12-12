import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import event, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from open_webui.internal import db as database
from open_webui.models.chat_messages import ChatMessage
from open_webui.models.chats import Chat, Chats
from open_webui.models.config import Config
from open_webui.models.shared_chats import SharedChat
from open_webui.models.tags import ResourceTag, Tag
from open_webui.routers import chats as routes
from open_webui.tools import builtin
from open_webui.utils import memory, subagents
from open_webui.utils.memory_system import context, dream, history, scope

pytestmark = pytest.mark.anyio


@pytest.fixture
async def store(tmp_path, monkeypatch):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path}/chats.db')
    async with engine.begin() as conn:
        for table in (Chat, ChatMessage, SharedChat, Tag, ResourceTag, Config):
            await conn.run_sync(table.__table__.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, 'AsyncSessionLocal', sessions)
    monkeypatch.setattr(history, '_corpus_cache', {})
    try:
        yield SimpleNamespace(sessions=sessions, engine=engine)
    finally:
        await engine.dispose()


def row(id, *, meta=None, owner='owner', ts=100, **fields):
    return Chat(id=id, user_id=owner, title=id, created_at=1, updated_at=ts, last_read_at=3,
                chat={}, variables={}, meta=meta or {}, **fields)


def message(id):
    return ChatMessage(id=f'{id}-m', chat_id=id, user_id='owner', role='user', content=f'needle {id}', created_at=100)


async def save(store, *rows):
    async with store.sessions() as session:
        session.add_all(rows)
        await session.commit()


async def test_pinned_list_filters_and_uses_ordered_index(store):
    await save(
        store,
        row('older', pinned=True, ts=1),
        row('newer', pinned=True, ts=2, meta={'memory_excluded': True}),
        row('internal', pinned=True, meta={'internal': True}),
        row('archived', pinned=True, archived=True),
        row('other', pinned=True, owner='other'),
        row('unpinned', pinned=False),
    )
    plan = []

    @event.listens_for(store.engine.sync_engine, 'before_cursor_execute')
    def explain(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith('SELECT'):
            cursor.execute('EXPLAIN QUERY PLAN ' + statement, parameters)
            plan.extend(record[-1] for record in cursor.fetchall())

    chats = await Chats.get_pinned_chats_by_user_id('owner')
    assert [(chat.id, chat.memory_excluded) for chat in chats] == [('newer', True), ('older', False)]
    assert any('user_id_pinned_archived_updated_at_idx' in step for step in plan)
    assert not any('TEMP B-TREE' in step for step in plan)


async def test_rules_agree_in_python_dream_and_sql(store):
    for index, (value, expected) in enumerate([(None, False), (False, False), (0, False), (True, True),
                                               (1, True), (2, False), ('true', False), ('1', False), ({}, False)]):
        meta = {'memory_excluded': value}
        await save(store, row(str(index), meta=meta))
        assert scope.is_memory_excluded(meta) is dream.is_memory_excluded(meta) is expected
        assert await Chats.get_memory_excluded(str(index)) is expected
    for meta in (None, {}, []):
        assert scope.is_memory_excluded(meta) is dream.is_memory_excluded(meta) is False


@pytest.fixture
async def api(store, monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)
    app.state.redis = None
    user = SimpleNamespace(id='owner', role='admin', name='Owner')
    app.dependency_overrides[routes.get_verified_user] = lambda: user
    monkeypatch.setattr(routes, 'publish_event', AsyncMock())
    monkeypatch.setattr(routes, 'has_active_tasks', AsyncMock(return_value=False))
    monkeypatch.setattr('open_webui.models.users.Users.get_user_by_id', AsyncMock(return_value=user))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        yield client, user


async def test_create_toggle_and_permissions(api, store, monkeypatch):
    client, user = api
    new = await client.post('/new', json={'chat': {'title': 'source'}, 'memory_excluded': True})
    assert new.status_code == 200 and new.json()['meta']['memory_excluded'] is True
    source = new.json()['id']
    toggle = f'/{source}/memory-excluded'
    assert await history.mark_chat_scope(source, user.id, 'private')
    async with store.sessions() as db:
        await db.execute(update(Chat).where(Chat.id == source).values(updated_at=17, last_read_at=2))
        await db.commit()
    for flag in (True, False, False, True, True):
        response = await client.post(toggle, json={'excluded': flag})
        data = response.json()
        assert response.status_code == 200 and data['meta'] == {'memory_scope': 'private', **({'memory_excluded': True} if flag else {})}
        async with store.sessions() as db:
            assert (await db.execute(select(Chat.updated_at, Chat.last_read_at).where(Chat.id == source))).one() == (17, 2)
    assert (await client.post(toggle, json={'excluded': 'false'})).status_code == 422
    updated = await client.post(f'/{source}', json={'chat': {}, 'memory_excluded': False})
    assert updated.status_code == 200 and updated.json()['meta']['memory_excluded'] is True

    async def create(original=None):
        response = await client.post('/new', json={'chat': {'originalChatId': original}, 'memory_excluded': False})
        assert response.status_code == 200
        return response.json()['meta']

    assert 'memory_excluded' not in await create()
    assert (await create(source))['memory_excluded'] is True
    user.id = 'collaborator'
    for role in ('user', 'admin'):
        user.role = role
        for id in (source, 'missing', 'temporary:session', 'share-token'):
            assert (await client.post(f'/{id}/memory-excluded', json={'excluded': False})).status_code == 404
    assert 'memory_excluded' not in await create(source)
    monkeypatch.setattr('open_webui.models.users.Users.get_user_by_id', AsyncMock(return_value=None))
    assert (await client.post('/new', json={'chat': {}, 'memory_excluded': True})).status_code == 403


async def test_recent_cache_search_and_open(store):
    hidden = [row(f'h{i}', meta={'memory_excluded': True}, ts=200) for i in range(25)]
    await save(store, *hidden, row('old'), row('archived', archived=True), row('internal', meta={'internal': True}),
               row('foreign', owner='other'), *(message(id) for id in ['old', 'archived', 'internal', 'foreign', 'h0']))
    opts = {'scope': 'global', 'chat_scopes': {}}
    recent = await history.recent_conversations('owner', max_chats=1, now=300, **opts)
    assert [chat['id'] for chat in recent] == ['old']
    for id in ('h0', 'archived', 'internal', 'foreign'):
        assert await history.read_conversation('owner', id, **opts) is None
    assert (await history.read_conversation('owner', 'old', **opts))['messages'][0]['text'] == 'needle old'
    for visible, concealed in [('old', 'h0'), ('h0', 'old'), ('old', 'h0')]:
        hits, count = await history.search_conversations('owner', keywords=['needle'], **opts)
        assert count == 1 and [hit['chat_id'] for hit in hits] == [visible]
        messages, titles = await history.load_corpus('owner')
        assert set(titles) == {visible} and [msg[1] for msg in messages] == [visible]
        # A different worker swaps two flags without touching timestamps or this worker's cache.
        async with store.sessions() as db:
            await db.execute(update(Chat).where(Chat.id == visible).values(meta={'memory_excluded': True}))
            await db.execute(update(Chat).where(Chat.id == concealed).values(meta={}))
            await db.commit()


async def test_current_folder_comes_first_in_recent_content_and_search(store, monkeypatch):
    opts = {'scope': 'global', 'chat_scopes': {}}
    filed = [row(f'f{i}', folder_id='work', ts=10 + i) for i in range(4)]
    await save(store, *filed, row('current', folder_id='work', ts=290), row('new', ts=280), row('newer', ts=285),
               row('elsewhere', folder_id='other', ts=20), row('stale', ts=30),
               row('hidden', folder_id='work', ts=295, meta={'memory_excluded': True}),
               row('shelved', folder_id='work', ts=296, archived=True),
               row('theirs', folder_id='work', ts=297, owner='other'),
               row('private', folder_id='work', ts=298),
               *(message(id) for id in ['f0', 'f1', 'f2', 'f3', 'current', 'new', 'newer', 'elsewhere', 'stale',
                                        'hidden', 'shelved', 'private']))

    async def recent(**extra):
        chats = await history.recent_conversations(
            'owner', exclude_chat_id='current', days=1, now=86400 + 250, **{**opts, **extra})
        return [(chat['id'], chat['same_folder']) for chat in chats]

    # Without a folder: only what is inside the day limit, newest first.
    assert await recent(chat_scopes={'private': 'pastor'}) == [('newer', False), ('new', False)]
    # With one: its conversations first, newest first and however old, capped; the rest follows.
    assert await recent(chat_scopes={'private': 'pastor'}, folder_id='work', folder_max_chats=3) == [
        ('f3', True), ('f2', True), ('f1', True), ('newer', False), ('new', False)]
    # A conversation of a private scope stays out of a global model's view even when filed there...
    assert ('private', True) not in await recent(chat_scopes={'private': 'pastor'}, folder_id='work')
    # ...and is the only filed one a model of that scope sees.
    assert await recent(scope='pastor', chat_scopes={'private': 'pastor'}, folder_id='work') == [('private', True)]
    assert await recent(chat_scopes={'private': 'pastor'}, folder_id='empty') == [('newer', False), ('new', False)]

    async def search(folder_id=None):
        hits, _ = await history.search_conversations(
            'owner', keywords=['needle'], exclude_chat_id='current', count=20, folder_id=folder_id,
            **{**opts, 'chat_scopes': {'private': 'pastor'}})
        return [(hit['chat_id'], hit.get('same_folder', False)) for hit in hits]

    plain = await search()
    assert not any(flag for _, flag in plain) and {'f0', 'new', 'elsewhere', 'stale'} <= {id for id, _ in plain}
    boosted = await search('work')
    # Every message here matches equally, so the four filed ones lead; ties among them have no set order.
    assert sorted(boosted[:4]) == [('f0', True), ('f1', True), ('f2', True), ('f3', True)]
    assert {id for id, flag in boosted if not flag} == {'new', 'newer', 'elsewhere', 'stale'}
    # Moving a conversation changes no timestamp, so the corpus cache stays; the folder is read afresh.
    async with store.sessions() as db:
        await db.execute(update(Chat).where(Chat.id == 'f0').values(folder_id=None))
        await db.execute(update(Chat).where(Chat.id == 'stale').values(folder_id='work'))
        await db.commit()
    moved = dict(await search('work'))
    assert moved['f0'] is False and moved['stale'] is True

    assert await history.current_folder_id('current', 'owner') == 'work'
    assert await history.current_folder_id('new', 'owner', {'folder_id': 'work'}) == 'work'
    assert await history.current_folder_id('new', 'owner') is None
    assert await history.current_folder_id('theirs', 'owner') is None
    assert await history.current_folder_id('local:abc', 'owner', {'folder_id': 'work'}) == 'work'
    assert await history.current_folder_id(None, 'owner', {'folder_id': 7}) is None


async def test_search_tool_marks_the_current_folder(store, monkeypatch):
    from open_webui.utils.memory_system import tools

    await save(store, row('current', folder_id='work'), row('filed', folder_id='work'), row('loose'),
               *(message(id) for id in ['current', 'filed', 'loose']))
    monkeypatch.setattr(tools, 'private_model_scopes', AsyncMock(return_value={}))
    user = {'id': 'owner', 'name': 'U', 'email': 'u@example.com', 'role': 'admin', 'last_active_at': 0,
            'updated_at': 0, 'created_at': 0}

    async def search(enabled):
        monkeypatch.setattr(tools, 'folder_priority_enabled', AsyncMock(return_value=enabled))
        request = SimpleNamespace(state=SimpleNamespace(metadata={}))
        payload = json.loads(await tools.personal_context_search(
            'needle', keywords=['needle'], __request__=request, __user__=user, __chat_id__='current', __metadata__={}))
        return [(result['conversation_id'], result.get('same_folder', False)) for result in payload['results']]

    assert await search(True) == [('filed', True), ('loose', False)]
    assert sorted(await search(False)) == [('filed', False), ('loose', False)]


async def test_builtin_tools_not_sidebar(store):
    await save(store, row('visible'), row('excluded', meta={'memory_excluded': True}, ts=200),
               row('archived', archived=True), row('internal', meta={'internal': True}),
               *(message(id) for id in ('visible', 'excluded', 'archived', 'internal')))
    args = {'__request__': object(), '__user__': {'id': 'owner'}}
    for query in ('', 'needle', 'pinned:false', 'archived:true'):
        hits = json.loads(await builtin.search_chats(query, count=1, **args))
        assert [hit['id'] for hit in hits] == ([] if query == 'archived:true' else ['visible'])
    missing = await builtin.view_chat('missing', **args)
    for id in ('excluded', 'internal', 'archived'):
        assert await builtin.view_chat(id, **args) == missing
    assert json.loads(await builtin.view_chat('visible', **args))['id'] == 'visible'
    sidebar = await Chats.get_chats_by_user_id_and_search_text('owner', 'needle')
    assert {chat.id: chat.memory_excluded for chat in sidebar} == {'visible': False, 'excluded': True}


async def test_list_projections_are_batched(store):
    flag = {'memory_excluded': 1}
    await save(store, *(row(f'chat{i}', meta=flag) for i in range(30)), row('default'),
               row('pinned', pinned=True, meta=flag), row('folder', folder_id='f', meta=flag),
               row('archived', archived=True, meta=flag),
               ResourceTag(id='link', resource_id='chat0', resource_type='chat', tag_id='tag', user_id='owner', created_at=1))
    statements = []
    event.listen(store.engine.sync_engine, 'before_cursor_execute', lambda conn, cur, sql, *args: statements.append(sql))
    for call in (Chats.get_chat_title_id_list_by_user_id('owner'), Chats.get_chat_list_by_user_id('owner'),
                 Chats.get_pinned_chats_by_user_id('owner'), Chats.get_archived_chat_list_by_user_id('owner'),
                 Chats.get_chats_by_folder_id_and_user_id('f', 'owner'), Chats.get_chat_list_by_user_id_and_tag_name('owner', 'tag'),
                 Chats.get_all_chats_by_folder_id('f')):
        statements.clear()
        chats = await call
        assert chats and len(statements) == 1 and 'chat.chat,' not in statements[0]
        for item in chats:
            item = item if isinstance(item, dict) else item.model_dump()
            assert item['memory_excluded'] is (item['id'] != 'default')
    managed = await Chats.get_managed_chat_list('owner')
    assert all(item.memory_excluded == (item.id != 'default') for item in managed.items)


async def test_scope_and_exclusion_merge_under_lock(store):
    await save(store, row('source', meta={'keep': 7}))
    await asyncio.gather(history.mark_chat_scope('source', 'owner', 'private'),
                         Chats.set_memory_excluded('source', 'owner', True))
    chat = await Chats.get_chat_metadata_by_id('source')
    assert chat.meta == {'keep': 7, 'memory_scope': 'private', 'memory_excluded': True}


async def test_fork_clone_and_shared_snapshot_inheritance(api, store, monkeypatch):
    client, user = api
    def body(content):
        return {'history': {'currentId': 'm', 'messages': {'m': {
            'id': 'm', 'role': 'user', 'content': content, 'user_id': 'owner',
            'user': {'id': 'owner', 'name': 'Owner'}, 'childrenIds': [], 'parentId': None}}}}

    source = (await client.post('/new', json={'chat': body('live only')})).json()['id']
    await save(store, SharedChat(id='token', chat_id=source, user_id='owner', title='shared',
                                 chat=body('snapshot only'), created_at=1, updated_at=1))
    async with store.sessions() as db:
        await db.execute(update(Chat).where(Chat.id == source).values(meta={'private_key': 'secret'}))
        await db.commit()
    monkeypatch.setattr(routes, 'is_open_shared_chat', AsyncMock(return_value=True))
    monkeypatch.setattr(Chats, 'has_chat_access', AsyncMock(return_value=True))
    for flag in (True, False):
        user.id = 'owner'
        assert (await client.post(f'/{source}/memory-excluded', json={'excluded': flag})).status_code == 200
        for id, path, caller in [(source, 'clone', 'owner'), (source, 'fork', 'owner'), (source, 'fork', 'reader'),
                                 ('token', 'fork', 'reader'), ('token', 'clone/shared', 'reader')]:
            user.id = caller
            response = await client.post(f'/{id}/{path}', json={})
            assert response.status_code == 200, response.text
            data = response.json()
            assert data['user_id'] == caller and data['meta'].get('memory_excluded', False) is flag
            assert ('private_key' in data['meta']) is (caller == 'owner')
            assert data['chat']['history']['messages']['m']['content'] == ('snapshot only' if id == 'token' else 'live only')


@pytest.mark.parametrize('flag', [True, False])
async def test_subagent_inherits_source(store, monkeypatch, flag):
    await save(store, row('parent', meta={'memory_excluded': flag}))
    user = dict(id='owner', role='admin', email='owner@example.com', name='Owner', created_at=1, updated_at=2, last_active_at=2)
    monkeypatch.setattr(Chats, 'require_chat_creation_permission', AsyncMock())
    monkeypatch.setattr(subagents, '_background_active', set())

    async def no_dispatch(redis, coroutine, **kwargs):
        coroutine.close()
        return None, None

    monkeypatch.setattr(subagents, 'create_task', no_dispatch)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(redis=None)))
    result = await subagents.delegate('check', '', request=request, user_data=user, metadata={'model_id': 'model'},
                                      parent_chat_id='parent', parent_message_id='m')
    child = await Chats.get_chat_metadata_by_id(json.loads(result)['subagent_chat_id'])
    assert child.meta['internal'] is True and child.meta.get('memory_excluded', False) is flag


async def test_review_checks_both_before_scheduling_and_after_generation(store, monkeypatch):
    await save(store, row('source', meta={'memory_excluded': True}))
    config = {'memories.enable': True, 'memories.background_review.enable': True, 'memories.review_interval_turns': 1}
    monkeypatch.setattr(memory.Config, 'get_many', AsyncMock(return_value=config))
    monkeypatch.setattr(context, 'personal_context_enabled', AsyncMock(return_value=False))
    monkeypatch.setattr(memory.Memories, 'get_memories_by_user_id', AsyncMock(return_value=[]))
    kwargs = dict(request=None, user=SimpleNamespace(id='collaborator', role='admin'), model={'id': 'model'},
                  metadata={'chat_id': 'source', 'features': {'memory': True}}, form_data={},
                  assistant_message={'role': 'assistant', 'content': 'reply'}, messages=[{'role': 'user', 'content': 'turn'}])
    with monkeypatch.context() as patch:
        review = AsyncMock()
        patch.setattr(memory, '_review_memory', review)
        await memory.review_memory_after_turn(**kwargs)
        review.assert_not_called()

    await Chats.set_memory_excluded('source', 'owner', False)
    async def generate(**kwargs):
        await Chats.set_memory_excluded('source', 'owner', True)
        return [{'action': 'add', 'content': 'secret'}]

    write = AsyncMock()
    generate_mock = AsyncMock(side_effect=generate)
    monkeypatch.setattr(memory, '_generate_memory_operations', generate_mock)
    monkeypatch.setattr('open_webui.routers.memories.update_memories', write)
    await memory._review_memory(**kwargs)
    generate_mock.assert_awaited_once()
    write.assert_not_awaited()

"""Dreaming for accounts other than the admin's: who is worked on, with what credential, at what cost."""

import asyncio
import json
import os
import re
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from open_webui.internal import db as db_module
from open_webui.models.config import Config
from open_webui.models.groups import Group, GroupMember
from open_webui.models.memories import Memory
from open_webui.models.users import User
from open_webui.models.memories import Memories, MemoryConflict
from open_webui import events
from open_webui.routers import memories
from open_webui.routers import openai as provider
from open_webui.utils import chat as chat_utils
from open_webui.utils.memory_system import dream, dreaming
from open_webui.utils.memory_system.settings import DREAM_DEFAULTS, DREAM_KEYS, system_config_updates

CONFIG = {**DREAM_DEFAULTS, 'dream_model': 'fold-model', 'dream_digest_model': 'digest-model',
          'dream_fallback_model': 'fallback-model', 'schedule_user_max_calls': 3}
MODELS = {name: {'id': name, 'owned_by': 'openai', 'urlIdx': 0}
          for name in ('fold-model', 'digest-model', 'fallback-model', 'other-model')}
SECRETS = {'WEBUI_SECRET_KEY': 'signing-key', 'OPENAI_API_KEY': 'provider-key', 'GOOGLE_CLIENT_SECRET': 'oauth',
           'OWUI_API_KEY': 'must-not-be-inherited', 'DATABASE_URL': 'sqlite:///x'}
DATE = '2026-12-20'
STATE = {'v': 2, 'gone': ['no-such-memory']}  # the smallest expectation a task write may carry


# ---------------------------------------------------------------------------------------------
# Settings and the child's environment
# ---------------------------------------------------------------------------------------------


def test_settings_keys_and_limits():
    assert DREAM_DEFAULTS['schedule_all_users'] is False and DREAM_DEFAULTS['schedule_user_max_calls'] == 6
    assert DREAM_KEYS['schedule_all_users'] == 'memories.dreaming.schedule.all_users'
    assert DREAM_KEYS['schedule_user_max_calls'] == 'memories.dreaming.schedule.user_max_calls'
    updates = system_config_updates({'schedule_all_users': True, 'schedule_user_max_calls': 99})
    assert updates == {'memories.dreaming.schedule.all_users': True, 'memories.dreaming.schedule.user_max_calls': 50}
    assert system_config_updates({'schedule_user_max_calls': 0}) == {'memories.dreaming.schedule.user_max_calls': 1}
    for field, value in [('schedule_all_users', 'yes'), ('schedule_all_users', 1), ('schedule_user_max_calls', '6'),
                         ('schedule_user_max_calls', True), ('schedule_user_max_calls', 2.5)]:
        with pytest.raises(ValueError):
            system_config_updates({field: value})


def test_child_environment_is_a_whitelist(monkeypatch):
    for name, value in {**SECRETS, 'PATH': '/usr/bin', 'TZ': 'Asia/Singapore', 'LANG': 'C.UTF-8'}.items():
        monkeypatch.setenv(name, value)
    env = dreaming.child_env(OWUI_DB='db', OWUI_DREAM_LOCK_FD='7')
    assert env == {'PATH': '/usr/bin', 'TZ': 'Asia/Singapore', 'LANG': 'C.UTF-8', 'OWUI_DB': 'db', 'OWUI_DREAM_LOCK_FD': '7',
                   **{name: os.environ[name] for name in dreaming.CHILD_ENV if name in os.environ}}
    assert not set(SECRETS) & set(env)
    assert all('KEY' not in name and 'SECRET' not in name and 'TOKEN' not in name for name in dreaming.CHILD_ENV)


def test_arguments_for_another_account():
    args = dreaming.arguments('fixture.db', Path('state'), 9000, 'member', CONFIG, 'profile', 'global', max_calls=3,
                              auto_apply=True, fold_chunks=2, summary=Path('state/runs/1-summary.json'))
    parsed = dream.build_parser().parse_args(args[3:])
    assert (parsed.user_id, parsed.max_calls, parsed.fold_chunks, parsed.apply) == ('member', 3, 2, True)
    assert parsed.summary == 'state/runs/1-summary.json'
    plain = dreaming.arguments('fixture.db', Path('state'), 9000, 'admin', CONFIG, 'profile', 'global', auto_apply=True)
    assert '--fold-chunks' not in plain and '--summary' not in plain
    with pytest.raises(ValueError):
        dreaming.arguments('fixture.db', Path('state'), 9000, 'member', CONFIG, 'profile', 'global', fold_chunks=0)


# ---------------------------------------------------------------------------------------------
# A database with accounts
# ---------------------------------------------------------------------------------------------


@pytest.fixture
async def env(monkeypatch, tmp_path):
    path = tmp_path / 'webui.db'
    engine = create_async_engine(f'sqlite+aiosqlite:///{path}')
    async with engine.begin() as conn:
        for table in [User.__table__, Group.__table__, GroupMember.__table__, Memory.__table__]:
            await conn.run_sync(table.create)
    with sqlite3.connect(path) as raw:
        raw.executescript('''
            create table model(id, meta);
            create table chat(id, user_id, title, created_at, updated_at, meta, current_message_id, archived);
            create table chat_message(id, chat_id, parent_id, role, content, model_id, created_at);
            create table api_key(key, user_id, updated_at);
        ''')
    raw.close()
    # As internal/db.py makes them: no autoflush.
    maker = async_sessionmaker(engine, expire_on_commit=False, autoflush=False, autocommit=False)
    monkeypatch.setattr(db_module, 'AsyncSessionLocal', lambda: maker())
    store = {'memories.enable': True, 'user.permissions': {'features': {'memories': True}}}
    monkeypatch.setattr(Config, 'get_many', AsyncMock(side_effect=lambda *keys, db=None: {k: store[k] for k in keys if k in store}))
    monkeypatch.setattr(Config, 'get', AsyncMock(side_effect=lambda key, default=None, db=None: store.get(key, default)))

    async def add(*rows):
        async with maker() as session:
            for row in rows:
                session.add(row)
            await session.commit()

    def user(uid, role, created, settings=None):
        return User(id=uid, name=uid, email=f'{uid}@local.example', role=role, oauth={}, settings=settings,
                    created_at=created, updated_at=1, last_active_at=1)

    async def change(uid, **values):
        async with maker() as session:
            await session.execute(update(User).where(User.id == uid).values(**values))
            await session.commit()

    async def remove(uid):
        async with maker() as session:
            await session.delete(await session.get(User, uid))
            await session.commit()

    async def rows(uid):
        async with maker() as session:
            return list((await session.execute(select(Memory).where(Memory.user_id == uid))).scalars())

    def snapshot():
        """Every memory row of every account, as stored."""
        with sqlite3.connect(path) as db:
            return sorted(db.execute('select id, user_id, type, path, content, created_at, updated_at from memory'))

    await add(
        user('admin', 'admin', 1),
        user('u1', 'user', 2),
        user('off', 'user', 3, {'ui': {'memory': False}}),
        user('u2', 'user', 4, {'ui': {'memory': True}}),
        user('waiting', 'pending', 5),
        user('boss', 'admin', 6, {'ui': {}}),
    )
    service = dreaming.Dreaming(tmp_path / 'state', str(path), 8080)
    yield SimpleNamespace(add=add, user=user, change=change, remove=remove, rows=rows, store=store, service=service,
                          path=path, root=tmp_path / 'state', tmp=tmp_path, snapshot=snapshot, maker=maker)
    await service.shutdown()
    await engine.dispose()


@pytest.mark.anyio
async def test_who_is_worked_on(env):
    eligible = [uid for uid in ('admin', 'u1', 'off', 'u2', 'waiting', 'boss', 'nobody') if await dreaming.eligible_user(uid)]
    assert eligible == ['admin', 'u1', 'u2', 'boss']
    assert (await dreaming.eligible_user('u1')).id == 'u1'

    # The permission off for everyone: ordinary accounts are out, an admin stays, a group can give it back.
    env.store['user.permissions'] = {'features': {'memories': False}}
    assert await dreaming.eligible_user('u1') is None
    assert await dreaming.eligible_user('boss') is not None
    await env.add(
        Group(id='g', user_id='admin', name='g', description='', permissions={'features': {'memories': True}}, created_at=1, updated_at=1),
        GroupMember(id='m', group_id='g', user_id='u1', created_at=1, updated_at=1),
    )
    assert await dreaming.eligible_user('u1') is not None
    assert await dreaming.eligible_user('u2') is None
    env.store['user.permissions'] = {'features': {'memories': True}}

    # Memory off for the whole instance: nobody.
    env.store['memories.enable'] = False
    assert await dreaming.eligible_user('u2') is None and await dreaming.eligible_user('boss') is None
    assert await dreaming.eligible_user('u2', rollback=True) is None
    env.store['memories.enable'] = True

    # A rollback needs the account to exist and be active, not that memory is still on.
    assert (await dreaming.eligible_user('off', rollback=True)).id == 'off'
    assert await dreaming.eligible_user('waiting', rollback=True) is None
    assert await dreaming.eligible_user('nobody', rollback=True) is None

    await env.change('u2', settings={'ui': {'memory': False}})
    assert await dreaming.eligible_user('u2') is None
    await env.change('u2', settings=None, role='pending')
    assert await dreaming.eligible_user('u2') is None


@pytest.mark.anyio
async def test_other_accounts_in_order(env):
    assert env.service.other_accounts('admin') == ['u1', 'off', 'u2', 'boss']
    assert env.service.other_accounts('boss') == ['admin', 'u1', 'off', 'u2']


# ---------------------------------------------------------------------------------------------
# The task token
# ---------------------------------------------------------------------------------------------


def profile_task(user_id='u1', digest=2, fold=1, **extra):
    return dreaming.Task(user_id, ('model', 'update', 'reset'), budgets={'digest': digest, 'fold': fold},
                         models={'digest': {'digest-model', 'fallback-model', ''}, 'fold': {'fold-model'}}, **extra)


def call(service, token=None, host='127.0.0.1', models=MODELS):
    headers = {dreaming.TASK_HEADER: token} if token is not None else {}
    state = SimpleNamespace(dreaming=service, MODELS=models)
    return SimpleNamespace(app=SimpleNamespace(state=state), headers=headers, client=SimpleNamespace(host=host),
                           state=SimpleNamespace(), method='POST', url='http://127.0.0.1:8080/task')


def completion(model='digest-model', purpose='digest', **extra):
    return memories.DreamTaskCompletionForm(model=model, purpose=purpose, messages=[{'role': 'user', 'content': 'prompt'}], **extra)


async def refused(awaitable, code=403, reason='refused'):
    with pytest.raises(HTTPException) as caught:
        await awaitable
    assert caught.value.status_code == code
    assert caught.value.headers == {dreaming.TASK_HEADER: reason}


def test_token_registry(tmp_path):
    service = dreaming.Dreaming(tmp_path, 'fixture.db', 8080)
    task = profile_task()
    token = service.issue(task)
    assert len(token) >= 43 and token not in json.dumps(list(service.tasks))  # only the hash is kept
    assert service.task_for(token) is task
    for wrong in (None, '', 42, 'x', token[:-1], token + 'x'):
        assert service.task_for(wrong) is None
    other = service.issue(profile_task('u2'))
    assert service.task_for(other).user_id == 'u2' and service.task_for(token).user_id == 'u1'
    service.revoke(task)
    assert service.task_for(token) is None and service.task_for(other) is not None
    short = service.issue(profile_task('u3', ttl=-1))
    assert service.task_for(short) is None and len(service.tasks) == 1  # expired: gone from the registry too
    assert task.models == {'digest': {'digest-model', 'fallback-model'}, 'fold': {'fold-model'}}


@pytest.mark.anyio
async def test_model_calls_are_bound_and_charged(env, monkeypatch):
    service = env.service
    upstream = AsyncMock(return_value={'choices': [{'message': {'content': '{}'}}]})
    monkeypatch.setattr(provider, 'generate_chat_completion', upstream)
    # The chat dispatcher logs whole requests at debug level and can route to pipes: it is not used.
    for name in ('generate_chat_completion', 'dispatch_chat_completion'):
        monkeypatch.setattr(chat_utils, name, AsyncMock(side_effect=AssertionError('not through the dispatcher')))
    task = profile_task(digest=2, fold=1)
    token = service.issue(task)

    await refused(memories.dream_task_completion(call(service), completion()))  # no token
    await refused(memories.dream_task_completion(call(service, 'wrong'), completion()))
    await refused(memories.dream_task_completion(call(service, token, host='172.17.0.1'), completion()))
    await refused(memories.dream_task_completion(call(service, token), completion('other-model')), reason='model_not_allowed')
    await refused(memories.dream_task_completion(call(service, token), completion('fold-model')), reason='model_not_allowed')
    await refused(memories.dream_task_completion(call(service, token), completion('digest-model', 'fold')), reason='model_not_allowed')
    with pytest.raises(HTTPException) as missing:  # allowed, but not a shared model of this instance
        await memories.dream_task_completion(call(service, token, models={'fold-model': {}}), completion())
    assert missing.value.status_code == 404
    assert upstream.await_count == 0 and task.used == {'digest': 0, 'fold': 0}

    request = call(service, token)
    assert await memories.dream_task_completion(request, completion()) == upstream.return_value
    args = upstream.await_args
    assert args.kwargs['user'].id == 'u1' and args.kwargs['request'] is request
    assert (request.state.bypass_filter, request.state.bypass_system_prompt, request.state.internal_chat_dispatch) == (True, True, True)
    assert args.kwargs['form_data'] == {'model': 'digest-model', 'messages': [{'role': 'user', 'content': 'prompt'}],
                                        'stream': True, 'metadata': {'task': 'dreaming'}}
    await memories.dream_task_completion(call(service, token), completion('fallback-model', reasoning_effort='high'))
    assert upstream.await_args.kwargs['form_data']['reasoning_effort'] == 'high'

    # The digest budget is spent; the fold budget is its own.
    await refused(memories.dream_task_completion(call(service, token), completion()), 429, 'budget_spent')
    await memories.dream_task_completion(call(service, token), completion('fold-model', 'fold'))
    await refused(memories.dream_task_completion(call(service, token), completion('fold-model', 'fold')), 429, 'budget_spent')
    assert upstream.await_count == 3 and task.used == {'digest': 2, 'fold': 1}
    # A failed provider call is charged too: the budget counts requests, not answers.
    paid = service.issue(profile_task(digest=1))
    upstream.side_effect = RuntimeError('boom')
    with pytest.raises(HTTPException) as failed:
        await memories.dream_task_completion(call(service, paid), completion())
    assert failed.value.status_code == 400
    await refused(memories.dream_task_completion(call(service, paid), completion()), 429, 'budget_spent')


@pytest.mark.anyio
async def test_only_plain_provider_models_are_called(env, monkeypatch):
    upstream = AsyncMock(return_value={})
    monkeypatch.setattr(provider, 'generate_chat_completion', upstream)
    plain = {'id': 'm', 'owned_by': 'openai', 'urlIdx': 0}
    kinds = {
        'router': {'id': 'm', 'owned_by': 'router', 'router': True},
        'pipe': {**plain, 'pipe': {'type': 'pipe'}},
        'pipeline': {**plain, 'pipeline': {'type': 'filter'}},
        'preset': {**plain, 'preset': True, 'info': {'base_model_id': 'base'}},
        'base model id only': {**plain, 'info': {'base_model_id': 'base'}},
        'agent': {**plain, 'agent': {'machine_id': 'x'}},
        'arena': {'id': 'm', 'owned_by': 'arena', 'arena': True},
        'ollama': {'id': 'm', 'owned_by': 'ollama'},
        'own connection': {**plain, 'owner_id': 'u1'},
        'no connection': {'id': 'm', 'owned_by': 'openai'},
    }
    task = dreaming.Task('u1', ('model',), budgets={'digest': 99}, models={'digest': {'m'}})
    token = env.service.issue(task)
    for name, model in kinds.items():
        assert not dreaming.direct_model(model), name
        await refused(memories.dream_task_completion(call(env.service, token, models={'m': model}), completion('m')), reason='model_not_direct')
    assert upstream.await_count == 0 and task.used == {'digest': 0}  # refused before anything is charged or sent
    settings_only = {**plain, 'info': {'meta': {'capabilities': {'usage': True}}, 'params': {'reasoning_effort': 'high'}}}
    assert dreaming.direct_model(plain) and dreaming.direct_model(settings_only)
    await memories.dream_task_completion(call(env.service, token, models={'m': settings_only}), completion('m'))
    assert upstream.await_args.kwargs['form_data']['stream_options'] == {'include_usage': True}


def test_what_a_model_call_may_contain():
    for bad in (
        dict(model='m', purpose='digest', messages=[]),
        dict(model='m', purpose='other', messages=[{'role': 'user', 'content': 'x'}]),
        dict(model='m', purpose='digest', messages=[{'role': 'system', 'content': 'x'}]),
        dict(model='m', purpose='digest', messages=[{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'http://x'}}]}]),
        dict(model='m', purpose='digest', messages=[{'role': 'user', 'content': 'x'}], tools=[{}]),
        dict(model='m', purpose='digest', messages=[{'role': 'user', 'content': 'x'}], chat_id='c'),
        dict(model='m', purpose='digest', messages=[{'role': 'user', 'content': 'x'}], metadata={}),
        dict(model='m', purpose='digest', messages=[{'role': 'user', 'content': 'x'}], user_id='admin'),
        dict(model='m', purpose='digest', messages=[{'role': 'user', 'content': 'x'}], reasoning_effort='HIGH; x'),
    ):
        with pytest.raises(ValidationError):
            memories.DreamTaskCompletionForm(**bad)
    with pytest.raises(ValidationError):
        memories.DreamTaskMemoriesForm(operations=[], expect=STATE, user_id='admin')
    with pytest.raises(ValidationError):
        memories.DreamTaskMemoriesForm(operations=[], expect=STATE, source='tool')
    with pytest.raises(ValidationError):  # a write through a task always says what it was built on
        memories.DreamTaskMemoriesForm(operations=[])
    memories.DreamTaskMemoriesForm(operations=[], expect=STATE)
    for bad in (
        {}, {'v': 2}, {'v': 2, 'rows': {}, 'gone': []},  # says nothing
        {'gone': ['x']}, {'v': 1, 'gone': ['x']},  # the fingerprints of the first version, or none named
        {'v': 2, 'profile': {'scope': '../x', 'hash': '0' * 16}}, {'v': 2, 'profile': {'scope': 'global', 'hash': 'zz'}},
        {'v': 2, 'rows': {'a': 'not a fingerprint'}}, {'v': 2, 'rows': {'x' * 65: '0' * 16}}, {'v': 2, 'gone': ['']},
        {'v': 2, 'gone': ['x'] * 5001}, {'v': 2, 'rows': {str(number): '0' * 16 for number in range(5001)}},
        {'v': 2, 'gone': ['x'], 'user_id': 'admin'},
    ):
        with pytest.raises(ValidationError):
            memories.DreamTaskMemoriesForm(operations=[], expect=bad)
    for bad in ({'gone': ['x']}, {'v': 1, 'gone': ['x']}, {'v': 2, 'gone': ['x'] * 5001}):  # the ordinary route: same limits
        with pytest.raises(ValidationError):
            memories.UpdateMemoriesForm(operations=[], expect=bad)
    assert memories.UpdateMemoriesForm(operations=[]).expect is None


@pytest.mark.anyio
async def test_losing_eligibility_ends_the_task(env, monkeypatch):
    service = env.service
    upstream = AsyncMock(return_value={})
    monkeypatch.setattr(provider, 'generate_chat_completion', upstream)
    cases = {
        'u1': lambda: env.change('u1', settings={'ui': {'memory': False}}),
        'u2': lambda: env.change('u2', role='pending'),
        'boss': lambda: env.remove('boss'),
    }
    for uid, lose in cases.items():
        token = service.issue(profile_task(uid, digest=5))
        await memories.dream_task_completion(call(service, token), completion())
        await lose()
        await refused(memories.dream_task_completion(call(service, token), completion()))
        assert service.task_for(token) is None
    # Switching memory back on does not bring a refused task back.
    await env.change('u1', settings={'ui': {'memory': True}})
    assert await dreaming.eligible_user('u1') is not None
    assert upstream.await_count == 3
    env.store['user.permissions'] = {'features': {'memories': False}}
    token = service.issue(profile_task('u1'))
    await refused(memories.dream_task_update_memories(call(service, token), memories.DreamTaskMemoriesForm(operations=[], expect=STATE)))


@pytest.fixture
def vectors(monkeypatch):
    """The vector store and the embedding provider. ``down`` makes the provider fail that many times
    (or for good, with True): what happens after the database commit of a memory write."""
    client = MagicMock(upsert=AsyncMock(), delete=AsyncMock(), delete_collection=AsyncMock(), down=0)

    def embed(request, content, user):
        if client.down:
            client.down = client.down if client.down is True else client.down - 1
            raise RuntimeError('embedding provider down')
        return [[0.5]] * len(content) if isinstance(content, list) else [0.5]

    monkeypatch.setattr(memories, 'ASYNC_VECTOR_DB_CLIENT', client)
    monkeypatch.setattr(memories, 'embed_memory_content', AsyncMock(side_effect=embed))
    monkeypatch.setattr(memories, 'publish_event', AsyncMock())
    return client


@pytest.mark.anyio
async def test_memories_are_written_to_the_bound_account_only(env, vectors):
    service = env.service
    token = service.issue(profile_task('u1'))
    empty = {'v': 2, 'profile': {'scope': 'global', 'hash': dream.rows_fingerprint([])}}
    new_id = '11111111-2222-4333-8444-555555555555'
    form = memories.DreamTaskMemoriesForm(expect=empty, operations=[
        {'action': 'add', 'id': new_id, 'type': 'context', 'path': 'profile/01-基本情况', 'content': 'u1 profile SECRET-TEXT'}])
    result = await memories.dream_task_update_memories(call(service, token), form)
    assert [item['status'] for item in result] == ['created']
    rows = await env.rows('u1')
    assert [(row.id, row.content, row.path, row.meta['created_by']) for row in rows] == [
        (new_id, 'u1 profile SECRET-TEXT', 'profile/01-基本情况', 'dreaming')]
    # One event with counts; no text, title or path of a memory in it.
    (event,) = memories.publish_event.await_args_list
    assert event.args[1] is memories.EVENTS.MEMORY_UPDATED
    assert event.kwargs == {'actor': event.kwargs['actor'], 'subject_id': 'u1', 'subject_type': 'user',
                            'data': {'source': 'dreaming', 'created': 1, 'updated': 0, 'deleted': 0}}
    assert 'SECRET' not in repr(event) and '基本情况' not in repr(event)
    for other in ('admin', 'u2', 'boss'):
        assert await env.rows(other) == []
    assert vectors.upsert.await_args.kwargs['collection_name'] == 'user-memory-u1'
    assert memories.embed_memory_content.await_args.args[2].id == 'u1'

    # Another account's row cannot be replaced or removed through this task: ids are looked up per account.
    await env.add(Memory(id='theirs', user_id='u2', type='context', path='profile/01-x', content='u2 profile', created_at=1, updated_at=1))
    for operation in ({'action': 'remove', 'id': 'theirs'}, {'action': 'replace', 'id': 'theirs', 'content': 'taken'},
                      {'action': 'add', 'id': 'theirs', 'content': 'not a uuid'},
                      {'action': 'add', 'id': new_id, 'content': 'an id that is taken'}):
        with pytest.raises(HTTPException) as error:
            await memories.dream_task_update_memories(call(service, token), memories.DreamTaskMemoriesForm(operations=[operation], expect=STATE))
        assert error.value.status_code in (400, 404)
    assert [row.content for row in await env.rows('u2')] == ['u2 profile'] and len(await env.rows('u1')) == 1

    # A profile task cannot restore an archive, a rollback task can neither write nor call a model.
    await refused(memories.dream_task_rollback(call(service, token)))
    rollback = service.issue(dreaming.Task('off', ('rollback', 'reset'), rollback=True, archive='profile-global-20261220-050000-000009.json'))
    await refused(memories.dream_task_update_memories(call(service, rollback), form))
    await refused(memories.dream_task_completion(call(service, rollback), completion()))
    assert await memories.dream_task_reset_memories(call(service, rollback)) is True
    assert vectors.delete_collection.await_args.args == ('user-memory-off',)
    assert await env.rows('off') == []
    await refused(memories.dream_task_rollback(call(service, rollback)))  # no such archive for this account
    assert service.task_for(rollback) is not None
    await env.change('off', role='pending')
    await refused(memories.dream_task_reset_memories(call(service, rollback)))


@pytest.mark.anyio
async def test_stream_is_converted_and_usage_goes_to_the_account(env, monkeypatch):
    lines = [
        'event: response.created\n',
        'data: ' + json.dumps({'type': 'response.created', 'response': {'id': 'resp_1', 'model': 'digest-model'}}) + '\n',
        'data: ' + json.dumps({'type': 'response.output_text.delta', 'output_index': 0, 'delta': '{"conversations":[]}'}) + '\n',
        'data: ' + json.dumps({'type': 'response.completed', 'response': {'id': 'resp_1', 'usage': {'input_tokens': 7, 'output_tokens': 2, 'total_tokens': 9}}}) + '\n',
    ]

    async def body():
        for line in lines:
            yield line.encode()

    monkeypatch.setattr(provider, 'generate_chat_completion', AsyncMock(return_value=StreamingResponse(body(), media_type='text/event-stream')))
    logged = MagicMock()
    monkeypatch.setattr(memories, 'log_model_usage', logged)
    monkeypatch.setattr(memories, 'AUDIT_LOG_LEVEL', 'METADATA')
    token = env.service.issue(profile_task('u1'))
    request = call(env.service, token)
    response = await memories.dream_task_completion(request, completion())
    chunks = [chunk if isinstance(chunk, str) else chunk.decode() async for chunk in response.body_iterator]
    events = [json.loads(chunk[5:]) for chunk in chunks if chunk.startswith('data: {')]
    assert ''.join(event['choices'][0]['delta'].get('content') or '' for event in events) == '{"conversations":[]}'
    assert events[-1]['choices'][0]['finish_reason'] == 'stop' and chunks[-1].strip() == 'data: [DONE]'
    assert request.state.audit_level == 'METADATA'
    (_, user, model, usage), kwargs = logged.call_args
    assert (user.id, model, kwargs) == ('u1', 'digest-model', {'task': 'dreaming'}) and usage['total_tokens'] == 9


@pytest.mark.anyio
async def test_audit_never_captures_the_task_routes(monkeypatch):
    from open_webui.utils import audit

    async def app(scope, receive, send):
        await receive()
        await send({'type': 'http.response.start', 'status': 200, 'headers': []})
        await send({'type': 'http.response.body', 'body': b'ANSWER-BODY'})

    async def record(path, anonymous):
        middleware = audit.AuditLoggingMiddleware(app, audit_level=audit.AuditLevel.REQUEST_RESPONSE, audit_anonymous_requests=anonymous)
        entries = []
        monkeypatch.setattr(middleware.audit_logger, 'write', entries.append)
        scope = {'type': 'http', 'method': 'POST', 'path': path, 'query_string': b'', 'headers': [(b'x-dream-task', b'secret')],
                 'server': ('127.0.0.1', 8080), 'client': ('127.0.0.1', 1), 'scheme': 'http', 'state': {}}
        sent = False

        async def receive():
            nonlocal sent
            sent = True
            return {'type': 'http.request', 'body': b'CONVERSATION-BODY', 'more_body': False}

        async def send(message):
            pass

        await middleware(scope, receive, send)
        assert sent
        return entries

    monkeypatch.setattr(audit, 'AUDIT_LOG_LEVEL', 'REQUEST_RESPONSE')
    for route in ('completions', 'memories/update', 'memories/reset'):
        path = f'{dream.TASK_PATH}/{route}'
        # As deployed: the task token is no session, so the request is not audited at all.
        assert await record(path, anonymous=False) == []
        # With anonymous requests audited: an entry for the call, without either body.
        (entry,) = await record(path, anonymous=True)
        assert entry.request_object == '' and entry.response_object == '' and entry.user == {}
        assert 'secret' not in json.dumps(audit.asdict(entry))
    (entry,) = await record('/api/v1/memories/add', anonymous=True)  # the control: other routes are captured
    assert entry.request_object == 'CONVERSATION-BODY' and entry.response_object == 'ANSWER-BODY'
    # The token is not a session credential: the request stays anonymous to the audit middleware.
    assert dream.TaskApi('http://x', 'secret').headers() == {dream.TASK_HEADER: 'secret', 'Content-Type': 'application/json'}


# ---------------------------------------------------------------------------------------------
# The daily batch
# ---------------------------------------------------------------------------------------------

DONE = ('import json, os, sys; json.dump(dict(os.environ), open(sys.argv[1] + ".env", "w")); '
        'json.dump({"digested": int(sys.argv[2]), "applied": True, "proposal": None}, open(sys.argv[1], "w"))')
FAIL = 'import json, sys; json.dump({"digested": 1, "applied": False}, open(sys.argv[1], "w")); raise SystemExit(3)'
SLOW = 'import time; time.sleep(30)'


def children(monkeypatch, scripts, seen):
    def arguments(db, root, port, user_id, config, command, scope, **options):
        seen.append((user_id, command, scope, options))
        script = scripts.get(user_id, 'pass')
        if isinstance(script, Exception):
            raise script
        return [sys.executable, '-c', script, str(options.get('summary') or ''), str(len(seen))]

    monkeypatch.setattr(dreaming, 'arguments', arguments)


@pytest.mark.anyio
async def test_batch_order_isolation_and_one_date(env, monkeypatch):
    service, seen, issued = env.service, [], []
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    children(monkeypatch, {'admin': 'import time; time.sleep(0.8)', 'u1': DONE, 'u2': FAIL, 'boss': DONE}, seen)
    issue = service.issue
    monkeypatch.setattr(service, 'issue', lambda task: issued.append(task) or issue(task))
    jobs = [('profile', 'global', {'auto_apply': False}), ('profile', 'pastor', {'auto_apply': False})]

    started = await service.start('admin', jobs, CONFIG, scheduled_date=DATE, all_users=True)
    assert started['command'] == 'profile'
    assert not (env.root / 'schedule.json').exists()  # the day is not recorded while the batch runs
    with pytest.raises(BlockingIOError):
        await service.start('admin', jobs, CONFIG, scheduled_date=DATE, all_users=True)
    await asyncio.wait_for(service.task, 30)

    # The admin's own jobs first and unchanged, then every eligible account, oldest first.
    assert [(user, scope) for user, _, scope, _ in seen] == [('admin', 'global'), ('admin', 'pastor'), ('u1', 'global'), ('u2', 'global'), ('boss', 'global')]
    assert seen[0][3] == {'auto_apply': False}
    for _, command, _, options in seen[2:]:
        assert command == 'profile' and options['auto_apply'] is True and options['max_calls'] == 3
        assert options['fold_chunks'] == dreaming.FOLD_CHUNKS and 'memory_type' not in options
    schedule = json.loads((env.root / 'schedule.json').read_text())
    assert schedule['date'] == DATE
    assert [(entry['user_id'], entry['ok'], entry['chats'], entry['calls']) for entry in schedule['users']] == [
        ('u1', True, 3, 0), ('u2', False, 1, 0), ('boss', True, 5, 0)]
    assert schedule['users'][1]['exit_code'] == 3
    assert await service.start('admin', jobs, CONFIG, scheduled_date=DATE, all_users=True) is None  # once a day

    # One task per account: bound to it, to the configured models and budgets, and gone after its run.
    assert [task.user_id for task in issued] == ['u1', 'u2', 'boss']
    for task in issued:
        assert task.revoked and task.actions == {'model', 'update', 'reset'} and not task.rollback and task.archive is None
        assert task.budgets == {'digest': 3, 'fold': dreaming.FOLD_CALLS}
        assert task.models == {'digest': {'digest-model', 'fallback-model'}, 'fold': {'fold-model'}}
    assert service.tasks == {}
    child = json.loads(next((env.root / 'runs').glob('*.env')).read_text())
    assert service.task_for(child[dreaming.TASK_ENV]) is None
    assert not set(SECRETS) & set(child) and child['OWUI_DB'] == str(env.path)
    assert not list((env.root / 'runs').glob('*-summary.json'))

    # The admin page: counts only; the admin's own last run is still the one shown.
    monkeypatch.setattr(dreaming, 'configuration', AsyncMock(return_value=CONFIG))
    monkeypatch.setattr(service, 'scopes', lambda user_id: (['global'], set()))
    service.cache[('admin', None)] = (float('inf'), ['global'], {'global': {}})
    status = await service.status('admin')
    assert status['schedule_accounts'] == {'date': DATE, 'accounts': 3, 'ok': 2, 'chats': 9, 'calls': 0}
    assert status['last']['scope'] == 'pastor' and 'account' not in status['last']
    assert service.schedule_record() == {'date': DATE, 'users': schedule['users']}


@pytest.mark.anyio
async def test_batch_without_other_accounts_is_the_old_one(env, monkeypatch):
    service, seen = env.service, []
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    dump = 'import json, os; json.dump(dict(os.environ), open(os.environ["OWUI_DB"] + ".env", "w")); import time; time.sleep(0.5)'
    children(monkeypatch, {'admin': dump}, seen)
    monkeypatch.setattr(service, 'other_accounts', MagicMock(side_effect=AssertionError('not asked')))
    monkeypatch.setattr(dreaming, 'eligible_user', AsyncMock(side_effect=AssertionError('not asked')))
    await service.start('admin', [('profile', 'global', {'auto_apply': True})], CONFIG, scheduled_date=DATE)
    assert (env.root / 'schedule.json').read_text() == json.dumps({'date': DATE})  # written when the first job starts
    await asyncio.wait_for(service.task, 30)
    assert (env.root / 'schedule.json').read_text() == json.dumps({'date': DATE})
    assert [user for user, *_ in seen] == ['admin'] and service.tasks == {}
    child = json.loads(Path(str(env.path) + '.env').read_text())
    assert dreaming.TASK_ENV not in child and not set(SECRETS) & set(child)
    assert {'OWUI_DB', 'OWUI_DREAM_LOCK_FD'} <= set(child)
    last = json.loads((env.root / 'last.json').read_text())
    assert last['user_id'] == 'admin' and last['exit_code'] == 0 and 'account' not in last

    # A manual run never brings the other accounts in, whatever the flag says.
    await service.start('admin', [('profile', 'global', {})], CONFIG, all_users=True)
    await asyncio.wait_for(service.task, 30)
    assert (env.root / 'schedule.json').read_text() == json.dumps({'date': DATE})


@pytest.mark.anyio
async def test_one_account_failing_to_start_does_not_stop_the_next(env, monkeypatch):
    service, seen = env.service, []
    children(monkeypatch, {'u1': ValueError('bad arguments'), 'u2': DONE, 'boss': FAIL}, seen)
    await service.start('admin', [('profile', 'global', {})], CONFIG, scheduled_date=DATE, all_users=True)
    await asyncio.wait_for(service.task, 30)
    schedule = json.loads((env.root / 'schedule.json').read_text())
    assert [(entry['user_id'], entry['ok']) for entry in schedule['users']] == [('u1', False), ('u2', True), ('boss', False)]
    assert service.tasks == {} and service.process is None and not (env.root / 'active.json').exists()


@pytest.mark.anyio
async def test_account_that_stops_being_eligible_is_skipped(env, monkeypatch):
    service, seen = env.service, []
    children(monkeypatch, {'u1': DONE, 'u2': DONE, 'boss': DONE}, seen)
    await env.change('u2', settings={'ui': {'memory': False}})
    await env.remove('boss')
    await service.start('admin', [('profile', 'global', {})], CONFIG, scheduled_date=DATE, all_users=True)
    await asyncio.wait_for(service.task, 30)
    assert [user for user, *_ in seen] == ['admin', 'u1']
    assert [entry['user_id'] for entry in json.loads((env.root / 'schedule.json').read_text())['users']] == ['u1']


@pytest.mark.anyio
async def test_admin_sees_and_stops_the_batch_but_not_the_log(env, monkeypatch):
    service, seen = env.service, []
    children(monkeypatch, {'u1': 'print("line from the run"); ' + SLOW, 'u2': DONE}, seen)
    await service.start('admin', [('profile', 'global', {})], CONFIG, scheduled_date=DATE, all_users=True)
    for _ in range(100):
        active = dreaming.read_json(env.root / 'active.json', {})
        if active.get('account') == 'u1' and next((env.root / 'runs').glob('*-profile-global.log'), None):
            break
        await asyncio.sleep(0.1)
    await asyncio.sleep(0.5)
    running = service.running('admin')
    assert running['command'] == 'profile' and running['lines'] == [] and 'account' not in running
    assert service.running('u1') == {'external': True}  # not the account's own run to look at or stop
    with pytest.raises(ValueError):
        service.stop('u1')
    service.stop('admin')
    await asyncio.wait_for(service.task, 30)
    schedule = json.loads((env.root / 'schedule.json').read_text())
    assert [(entry['user_id'], entry['ok']) for entry in schedule['users']] == [('u1', False)]  # u2 was not started
    assert schedule['date'] == DATE and service.tasks == {}


@pytest.mark.anyio
async def test_shutdown_mid_batch_does_not_record_the_day(env, monkeypatch):
    service, seen = env.service, []
    children(monkeypatch, {'u1': SLOW}, seen)
    await service.start('admin', [('profile', 'global', {})], CONFIG, scheduled_date=DATE, all_users=True)
    for _ in range(100):
        if dreaming.read_json(env.root / 'active.json', {}).get('account') == 'u1':
            break
        await asyncio.sleep(0.1)
    await service.shutdown()
    assert not (env.root / 'schedule.json').exists() and service.tasks == {} and service.process is None


@pytest.mark.anyio
async def test_scheduler_passes_the_switch(env, monkeypatch):
    service = env.service
    for flag in (False, True):
        config = {**CONFIG, 'schedule_enable': True, 'schedule_time': '00:00', 'schedule_all_users': flag, 'schedule_auto_apply': True}
        monkeypatch.setattr(dreaming, 'configuration', AsyncMock(return_value=config))
        monkeypatch.setattr(service, 'scopes', lambda user_id: (['global'], set()))
        start = AsyncMock()
        monkeypatch.setattr(service, 'start', start)
        with monkeypatch.context() as patch:
            patch.setattr(dreaming.asyncio, 'sleep', AsyncMock(side_effect=asyncio.CancelledError))
            with pytest.raises(asyncio.CancelledError):
                await service.scheduler()
        assert start.await_args.args[:2] == ('admin', [('profile', 'global', {'auto_apply': True})])
        assert start.await_args.kwargs['all_users'] is flag and start.await_args.kwargs['scheduled_date']


# ---------------------------------------------------------------------------------------------
# Rollback of another account
# ---------------------------------------------------------------------------------------------


def archive(root, user_id, name='profile-global-20261220-050000-000001.json', **extra):
    (root / 'archive').mkdir(parents=True, exist_ok=True)
    (root / 'archive' / name).write_text(json.dumps({'kind': 'profile', 'scope': 'global', 'user_id': user_id, 'archived_at': 1,
                                                      'rows': [], 'created_ids': [], 'chat_ids': [], **extra}))
    return name


@pytest.mark.anyio
async def test_admin_rolls_back_another_account(env, monkeypatch):
    service, seen, issued = env.service, [], []
    dump = ('import json, os, sys; json.dump(dict(os.environ), open(os.environ["OWUI_DB"] + ".env", "w")); print("restored 0 rows"); '
            'sys.argv[1] and json.dump({"restored": 2, "removed": 1, "state": "done"}, open(sys.argv[1], "w"))')
    children(monkeypatch, {'u1': dump, 'admin': dump}, seen)
    issue = service.issue
    monkeypatch.setattr(service, 'issue', lambda task: issued.append(task) or issue(task))
    name = archive(env.root, 'u1', status='done', after={'v': 2, 'rows': {}, 'gone': []})

    listed = service.artifacts('u1', 'archive')
    assert [(item['name'], item['status'], item['rollback'], item['checked']) for item in listed] == [(name, 'done', None, True)]
    # An archive from before archives recorded the state they left: its own account only.
    # The same for one that recorded the text of its rows only (the first version of that record).
    for number, extra in enumerate(({}, {'status': 'done', 'after': {'rows': {}, 'gone': []}}), 1):
        old = archive(env.root, 'u1', f'profile-global-20261219-050000-00000{number}.json', **extra)
        assert service.artifacts('u1', 'archive', old)['checked'] is False
        with pytest.raises(ValueError, match='only its own account'):
            await service.start('u1', [('rollback', None, {'name': old})], CONFIG, owner='admin')
        (env.root / 'archive' / old).unlink()
    assert service.artifacts('admin', 'archive') == []
    with pytest.raises(FileNotFoundError):  # not the admin's own archive
        await service.start('admin', [('rollback', None, {'name': name})], CONFIG)
    for jobs in ([('profile', 'global', {})], [('apply', None, {'name': name})], [('rollback', None, {'name': name})] * 2):
        with pytest.raises(ValueError):
            await service.start('u1', jobs, CONFIG, owner='admin')
    with pytest.raises(ValueError):  # no such account, or not an active one
        await service.start('waiting', [('rollback', None, {'name': name})], CONFIG, owner='admin')

    started = await service.start('u1', [('rollback', None, {'name': name})], CONFIG, owner='admin')
    assert started['command'] == 'rollback' and started['scope'] == 'global'
    await asyncio.wait_for(service.task, 30)
    ((user, command, scope, options),) = seen
    assert (user, command, scope, options['name']) == ('u1', 'rollback', 'global', name) and str(options['summary']).endswith('-summary.json')
    (task,) = issued
    assert (task.user_id, task.actions, task.rollback, task.archive) == ('u1', {'rollback', 'reset'}, True, name)
    assert (task.budgets, task.models, task.revoked) == ({}, {}, True)
    child = json.loads(Path(str(env.path) + '.env').read_text())
    assert service.task_for(child[dreaming.TASK_ENV]) is None and service.tasks == {}
    # The admin gets counts and one word about the rollback, not the log of a run on someone else's account.
    last = json.loads((env.root / 'last.json').read_text())
    assert (last['user_id'], last['account'], last['exit_code'], last['lines']) == ('admin', 'u1', 0, [])
    assert last['outcome'] == {'restored': 2, 'removed': 1, 'state': 'done'}
    assert 'restored 0 rows' in next((env.root / 'runs').glob('*-rollback-global.log')).read_text()
    assert not list((env.root / 'runs').glob('*-summary.json'))
    with dream.run_lock(env.root):  # and while it runs: that it runs, without lines
        dreaming.write_json(env.root / 'active.json', {**last, 'log': next((env.root / 'runs').glob('*-rollback-global.log')).name})
        assert service.running('admin')['lines'] == [] and service.running('u1') == {'external': True}

    # The admin's own rollback is what it was: no task, the API-key path.
    own = archive(env.root, 'admin', 'profile-global-20261220-050000-000002.json')
    await service.start('admin', [('rollback', None, {'name': own})], CONFIG)
    await asyncio.wait_for(service.task, 30)
    assert dreaming.TASK_ENV not in json.loads(Path(str(env.path) + '.env').read_text()) and len(issued) == 1
    assert seen[-1] == ('admin', 'rollback', 'global', {'name': own})
    last = json.loads((env.root / 'last.json').read_text())
    assert last['lines'] == ['restored 0 rows'] and 'outcome' not in last and 'account' not in last


@pytest.mark.anyio
async def test_admin_routes_take_an_account(monkeypatch):
    start = AsyncMock(return_value={'id': 'x'})
    listing = MagicMock(return_value=[])
    service = SimpleNamespace(start=start, artifacts=listing, schedule_record=lambda: {'date': DATE, 'users': []})
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(dreaming=service)))
    admin = SimpleNamespace(id='admin', role='admin')
    monkeypatch.setattr(dreaming, 'configuration', AsyncMock(return_value=CONFIG))
    for user_id, target, owner in ((None, 'admin', None), ('admin', 'admin', None), ('u1', 'u1', 'admin')):
        await memories.dream_rollback(request, 'name.json', user_id=user_id, user=admin)
        assert start.await_args.args[:2] == (target, [('rollback', None, {'name': 'name.json'})])
        assert start.await_args.kwargs == {'owner': owner}
        await memories.dream_archives(request, user_id=user_id, user=admin)
        assert listing.call_args.args == (target, 'archive')
    assert await memories.dream_schedule(request, user=admin) == {'date': DATE, 'users': []}
    routes = {route.path: route for route in memories.router.routes}
    for path in ('/system/dream/archives', '/system/dream/archives/{name}/rollback', '/system/dream/schedule'):
        assert any(dependency.call is memories.get_admin_user for dependency in routes[path].dependant.dependencies)
    for path in ('/system/dream/task/completions', '/system/dream/task/memories/update', '/system/dream/task/memories/reset'):
        assert routes[path].methods == {'POST'} and not routes[path].dependant.dependencies


# ---------------------------------------------------------------------------------------------
# dream.py against the task routes: budgets
# ---------------------------------------------------------------------------------------------


def answer(body):
    prompt = body['messages'][0]['content']
    if '【新事实】' in prompt:
        facts = prompt.split('【新事实】')[1]
        return json.dumps({'sections': [{'title': '基本情况', 'content': ' '.join(sorted(set(re.findall(r'FACT-\w+', facts))))}]})
    blocks = re.findall(r'### 对话 id=(c\d+)[^\n]*\n(.*?)(?=\n\n### 对话|\Z)', prompt.split('对话：\n')[-1], re.S)
    return json.dumps({'conversations': [{'id': key, 'facts': [{'text': f'用户 {word}', 'kind': 'stated'} for word in re.findall(r'FACT-\w+', text)]}
                                         for key, text in blocks]})


class TaskServer:
    """Stands in for the task routes. The budget is a real dreaming.Task, charged as the server charges it."""

    def __init__(self, task, reply=answer):
        self.task, self.reply, self.token = task, reply, 'task-token'
        self.calls, self.updates, self.expects, self.resets, self.rollbacks, self.refuse = [], [], [], 0, 0, False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, data, kind='application/json', reason=None):
                self.send_response(status)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
                if reason:
                    self.send_header(dream.TASK_HEADER, reason)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send(200, b'{}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
                assert 'Authorization' not in self.headers
                if self.headers.get(dream.TASK_HEADER) != outer.token or outer.refuse:
                    return self.send(403, b'{"detail":"dream_task_refused"}', reason='refused')
                if self.path == dream.TASK_PATH + '/completions':
                    assert set(body) <= {'model', 'messages', 'purpose', 'reasoning_effort'}
                    if not outer.task.spend(body['purpose']):
                        return self.send(429, b'{"detail":"dream_task_budget_spent"}', reason='budget_spent')
                    outer.calls.append(body)
                    text = outer.reply(body)
                    if isinstance(text, int):
                        return self.send(text, b'{"error":"provider said no"}')
                    chunks = [{'choices': [{'delta': {'content': text}, 'finish_reason': None}]}, {'choices': [{'delta': {}, 'finish_reason': 'stop'}]}]
                    data = ''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n'
                    return self.send(200, data.encode(), 'text/event-stream')
                if self.path == dream.TASK_PATH + '/memories/update':
                    assert set(body) == {'operations', 'expect'}
                    outer.updates.append(body['operations'])
                    outer.expects.append(body['expect'])
                    created = [{'status': 'created', 'memory': {'id': op['id']}} for op in body['operations'] if op['action'] == 'add']
                    return self.send(200, json.dumps(created).encode())
                if self.path == dream.TASK_PATH + '/memories/rollback':
                    assert body == {}
                    outer.rollbacks += 1
                    return self.send(200, b'{"restored": 1, "removed": 1}')
                if self.path == dream.TASK_PATH + '/memories/reset':
                    outer.resets += 1
                    return self.send(200, b'true')
                self.send(404, b'{}')

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """A database with one account and five conversations, and dream.py started the way the server starts it."""
    path = tmp_path / 'webui.db'
    with sqlite3.connect(path) as db:
        db.executescript('''
            create table user(id, role, timezone, settings, created_at);
            insert into user values ('member', 'user', 'UTC', '{}', 2), ('admin', 'admin', 'UTC', '{}', 1);
            create table model(id, meta);
            create table memory(id, user_id, type, path, content, meta, created_at, updated_at);
            create table chat(id, user_id, title, created_at, updated_at, meta, current_message_id, archived);
            create table chat_message(id, chat_id, parent_id, role, content, model_id, created_at);
            create table api_key(key, user_id, updated_at);
            insert into api_key values ('sk-admin', 'admin', 1);
        ''')
        for number in range(1, 6):
            db.execute('insert into chat values (?, ?, ?, ?, ?, ?, ?, 0)', (f'chat{number}', 'member', f't{number}', number * 86400, number * 86400, '{}', 'm1'))
            db.execute('insert into chat_message values (?, ?, null, ?, ?, null, ?)',
                       (f'chat{number}-m1', f'chat{number}', 'user', json.dumps(f'I like FACT-{number}'), number))
    monkeypatch.setattr(dream.time, 'sleep', lambda seconds: None)
    monkeypatch.delenv('OWUI_DREAM_LOCK_FD', raising=False)
    monkeypatch.delenv('OWUI_API_KEY', raising=False)
    servers = []

    def serve(digest, fold, reply=answer):
        servers.append(TaskServer(dreaming.Task('member', ('model', 'update'), budgets={'digest': digest, 'fold': fold}), reply))
        return servers[-1]

    def run(server, *extra, command='profile'):
        monkeypatch.setenv(dream.TASK_ENV, server.token)
        summary = tmp_path / 'summary.json'
        summary.unlink(missing_ok=True)
        argv = [command, '--db', str(path), '--state-dir', str(tmp_path / 'state'), '--user-id', 'member', '--base-url', server.url,
                '--model', 'fold-model', '--digest-model', 'digest-model', '--batch-chats', '1', *extra]
        if command == 'profile':
            argv += ['--apply', '--reject-stale', '--summary', str(summary)]
        try:
            dream.main(argv)
        finally:
            assert dream.TASK_ENV not in os.environ  # taken out of the environment once read
        return json.loads(summary.read_text()) if summary.exists() else None

    def digests():
        with sqlite3.connect(tmp_path / 'state' / 'dream.db') as db:
            return {row[0]: row[1] for row in db.execute('select chat_id, folded_at from digest')}

    yield SimpleNamespace(serve=serve, run=run, digests=digests, tmp=tmp_path, path=path)
    for server in servers:
        server.close()


def test_digest_budget_spent_midway_keeps_what_is_done_and_still_folds(cli):
    server = cli.serve(digest=2, fold=dreaming.FOLD_CALLS)
    summary = cli.run(server, '--max-calls', '5', '--fold-chunks', '2')
    # Newest first: two conversations digested, the third call was refused, three stay pending.
    assert [call['purpose'] for call in server.calls] == ['digest', 'digest', 'fold']
    assert [call['model'] for call in server.calls] == ['digest-model', 'digest-model', 'fold-model']
    assert set(cli.digests()) == {'chat5', 'chat4'} and all(cli.digests().values())  # folded
    assert summary == {'digested': 2, 'pending': 3, 'folded': 2, 'applied': True, 'proposal': summary['proposal']}
    (operations,) = server.updates
    assert [(op['action'], op['content']) for op in operations] == [('add', 'FACT-4 FACT-5')]
    assert server.task.used == {'digest': 2, 'fold': 1}
    # The write names the profile it was built on, and the archive written before it names the row it adds.
    assert server.expects == [{'v': 2, 'profile': {'scope': 'global', 'hash': dream.rows_fingerprint([])}}]
    (record,) = [json.loads(path.read_text()) for path in (cli.tmp / 'state' / 'archive').glob('*.json')]
    assert record['created_ids'] == [operations[0]['id']] and record['status'] == 'done' and record['rows'] == []
    written = {'id': operations[0]['id'], 'type': 'context', 'path': 'profile/01-基本情况', 'content': 'FACT-4 FACT-5'}
    assert operations[0]['path'] == written['path']
    assert record['after'] == {'v': 2, 'profile': {'scope': 'global', 'hash': dream.rows_fingerprint([written])},
                               'rows': {written['id']: dream.row_hash(written)}, 'gone': []}

    # The next day's task: the rest is digested and folded; nothing is digested twice.
    later = cli.serve(digest=5, fold=dreaming.FOLD_CALLS)
    summary = cli.run(later, '--max-calls', '5', '--fold-chunks', '2')
    assert (summary['digested'], summary['pending'], summary['folded'], summary['applied']) == (3, 0, 3, True)
    assert later.task.used == {'digest': 3, 'fold': 1} and len(cli.digests()) == 5 and all(cli.digests().values())
    assert 'FACT-1 FACT-2 FACT-3' in later.updates[0][0]['content']


def test_retries_are_charged_and_stop_at_the_budget(cli):
    answers = iter(['not json', 502, 'still not json'])
    server = cli.serve(digest=3, fold=dreaming.FOLD_CALLS, reply=lambda body: next(answers) if body['purpose'] == 'digest' else answer(body))
    summary = cli.run(server, '--max-calls', '5', '--fold-chunks', '2')
    # One conversation, three attempts, each one a charged request; the fourth is refused and not retried.
    assert len(server.calls) == 3 and server.task.used == {'digest': 3, 'fold': 0}
    assert cli.digests() == {} and server.updates == []
    assert summary == {'digested': 0, 'pending': 5, 'folded': 0, 'applied': False, 'proposal': None}


def test_fold_budget_spent_applies_nothing(cli):
    server = cli.serve(digest=5, fold=0)
    with pytest.raises(dream.BudgetSpent):
        cli.run(server, '--max-calls', '5', '--fold-chunks', '2')
    assert len(server.calls) == 5 and server.updates == []
    assert len(cli.digests()) == 5 and not any(cli.digests().values())  # digested, none folded
    assert not list((cli.tmp / 'state' / 'proposals').iterdir()) and not list((cli.tmp / 'state' / 'archive').iterdir())
    assert json.loads((cli.tmp / 'summary.json').read_text()) == {'digested': 5, 'pending': 0, 'folded': 0, 'applied': False, 'proposal': None}

    # A fold that keeps failing spends its few calls and stops; the digests wait for the next day.
    failing = cli.serve(digest=5, fold=dreaming.FOLD_CALLS, reply=lambda body: 'not json')
    with pytest.raises(dream.BudgetSpent):
        cli.run(failing, '--max-calls', '5', '--fold-chunks', '2')
    assert failing.task.used == {'digest': 0, 'fold': dreaming.FOLD_CALLS} and failing.updates == []
    assert not any(cli.digests().values())

    working = cli.serve(digest=5, fold=dreaming.FOLD_CALLS)
    summary = cli.run(working, '--max-calls', '5', '--fold-chunks', '2')
    assert working.task.used == {'digest': 0, 'fold': 1} and summary['applied'] and all(cli.digests().values())


def test_fold_takes_only_as_many_chunks_as_it_may(cli):
    server = cli.serve(digest=5, fold=dreaming.FOLD_CALLS)
    # Each fact line is longer than --fold-chars, so every conversation is a chunk of its own.
    summary = cli.run(server, '--max-calls', '5', '--fold-chunks', '2', '--fold-chars', '10')
    assert server.task.used == {'digest': 5, 'fold': 2} and summary['folded'] == 2
    folded = {chat for chat, at in cli.digests().items() if at}
    assert folded == {'chat1', 'chat2'}  # oldest first; the newer ones are folded by later runs
    later = cli.serve(digest=5, fold=dreaming.FOLD_CALLS)
    cli.run(later, '--max-calls', '5', '--fold-chunks', '2', '--fold-chars', '10')
    assert {chat for chat, at in cli.digests().items() if at} == {'chat1', 'chat2', 'chat3', 'chat4'}
    assert later.task.used == {'digest': 0, 'fold': 2}

    rows = [{'chat_id': name, 'chat_date': date, 'facts': json.dumps([{'text': 'x' * 30, 'kind': 'stated'}] * count)}
            for name, date, count in (('new', '2026-03-01', 1), ('old', '2026-01-01', 1), ('empty', '2026-02-01', 0), ('mid', '2026-02-02', 2))]
    assert [row['chat_id'] for row in dream.rows_within(rows, 1, 60)] == ['old', 'empty']
    assert [row['chat_id'] for row in dream.rows_within(rows, 3, 60)] == ['old', 'empty', 'mid']
    assert [row['chat_id'] for row in dream.rows_within(rows, 9, 60)] == ['old', 'empty', 'mid', 'new']
    assert [row['chat_id'] for row in dream.rows_within(rows[3:], 1, 60)] == ['mid']  # one conversation is never split


def test_refused_task_ends_the_run_without_retries(cli):
    server = cli.serve(digest=5, fold=dreaming.FOLD_CALLS)
    server.refuse = True
    with pytest.raises(dream.TaskRefused):
        cli.run(server, '--max-calls', '5')
    assert server.calls == [] and server.updates == [] and cli.digests() == {}

    # Refused between the fold and the write: nothing is applied and the digests stay unfolded.
    def reply(body):
        server.refuse = body['purpose'] == 'fold'
        return answer(body)

    server.refuse, server.reply = False, reply
    with pytest.raises(dream.TaskRefused):
        cli.run(server, '--max-calls', '5')
    assert server.updates == [] and len(cli.digests()) == 5 and not any(cli.digests().values())
    assert json.loads((cli.tmp / 'summary.json').read_text())['applied'] is False

    # Refused in the middle of digesting: the run fails, and the record still counts what was digested.
    with sqlite3.connect(cli.path) as db:
        db.execute("update chat set updated_at = updated_at + 1 where id in ('chat1', 'chat2', 'chat3')")

    def refuse_second(body):
        server.refuse = True
        return answer(body)

    server.refuse, server.reply, server.task = False, refuse_second, dreaming.Task('member', ('model',), budgets={'digest': 5, 'fold': 4})
    with pytest.raises(dream.TaskRefused):
        cli.run(server, '--max-calls', '5')
    assert json.loads((cli.tmp / 'summary.json').read_text()) == {'digested': 1, 'pending': 2, 'folded': 0, 'applied': False, 'proposal': None}


def test_rollback_rebuilds_the_index_through_the_task(cli):
    server = cli.serve(digest=0, fold=0)
    state = cli.tmp / 'state' / 'archive'
    state.mkdir(parents=True)
    row = {'id': 'old', 'type': 'context', 'path': 'profile/01-x', 'content': 'before', 'meta': None, 'created_at': 1, 'updated_at': 1}
    with sqlite3.connect(cli.path) as db:
        db.execute("insert into memory values ('new', 'member', 'context', 'profile/01-x', 'after', null, 2, 2)")
        db.execute("insert into memory values ('kept', 'admin', 'context', 'profile/01-x', 'admin profile', null, 2, 2)")
    (state / 'a.json').write_text(json.dumps({'kind': 'profile', 'scope': 'global', 'user_id': 'member', 'rows': [row], 'created_ids': ['new'], 'chat_ids': []}))
    before = sqlite3.connect(cli.path).execute('select id, user_id, content from memory order by id').fetchall()
    cli.run(server, '--archive', str(state / 'a.json'), '--yes', '--summary', str(cli.tmp / 'r.json'), command='rollback')
    # With a task the child asks the server to restore; it does not write the database itself.
    assert sqlite3.connect(cli.path).execute('select id, user_id, content from memory order by id').fetchall() == before
    assert (server.rollbacks, server.resets, server.calls, server.updates) == (1, 1, [], [])
    assert json.loads((state / 'a.json').read_text())['rollback'] == 'done'
    assert json.loads((cli.tmp / 'r.json').read_text()) == {'restored': 1, 'removed': 1, 'state': 'done'}

    server.refuse = True  # refused: the run fails loudly and the archive is not marked
    (state / 'b.json').write_text(json.dumps({'kind': 'profile', 'scope': 'global', 'user_id': 'member', 'rows': [row], 'created_ids': ['new'], 'chat_ids': []}))
    with pytest.raises(dream.TaskRefused):
        cli.run(server, '--archive', str(state / 'b.json'), '--yes', '--summary', str(cli.tmp / 'r.json'), command='rollback')
    assert 'rollback' not in json.loads((state / 'b.json').read_text())
    assert json.loads((cli.tmp / 'r.json').read_text())['state'] == 'failed'


def test_own_account_reads_only_its_own_rows(cli):
    with sqlite3.connect(cli.path) as db:
        db.execute("insert into model values ('pastor-model', ?)", (json.dumps({'memory_system': {'scope': 'pastor'}}),))
        db.execute("insert into chat values ('theirs', 'admin', 't', 1, 1, '{}', 'm1', 0)")
        for chat in ('theirs', 'chat1'):
            db.execute('insert into chat_message values (?, ?, null, ?, ?, ?, 1)', (f'{chat}-a1', chat, 'assistant', json.dumps('reply'), 'pastor-model'))
    statements = []
    source = dream.Source(str(cli.path), 'member')
    source.db.set_trace_callback(statements.append)
    assert source.chat_scopes() == {'chat1': 'pastor'}  # the admin's conversation with the same model is not looked at
    assert [chat['id'] for chat in source.chats('pastor')] == ['chat1']
    assert all('user_id' in statement or 'from model' in statement for statement in statements), statements
    assert dream.Source(str(cli.path), 'admin').user_id == 'admin' and dream.Source(str(cli.path)).user_id == 'admin'
    with pytest.raises(SystemExit):
        dream.Source(str(cli.path), 'missing')


def test_api_key_path_is_untouched():
    api = dream.Api('http://127.0.0.1:1', 'sk-admin')
    assert api.headers() == {'Authorization': 'Bearer sk-admin', 'Content-Type': 'application/json'}
    assert api.completion({'model': 'm', 'messages': []}) == ('/api/chat/completions', {'model': 'm', 'messages': [], 'stream': True})
    assert api.refusal(SimpleNamespace(headers={dream.TASK_HEADER: 'budget_spent'}, code=429)) is None
    requests = []
    api.request = lambda method, path, payload=None: requests.append((method, path, payload))
    api.reset_index()
    api.update_memories([{'action': 'remove', 'id': 'x'}])
    assert requests == [('POST', '/api/v1/memories/reset', None),
                        ('POST', '/api/v1/memories/update', {'operations': [{'action': 'remove', 'id': 'x'}], 'source': 'dreaming'})]


# ---------------------------------------------------------------------------------------------
# Writes that fail half way: dream.py against the real routes and a real database
# ---------------------------------------------------------------------------------------------


class RouteApi(dream.TaskApi):
    """dream.py's task API, wired to the route functions of this process instead of HTTP.

    dream.py runs in a worker thread, as a child process would run beside the server; each call
    is handed to the event loop the routes live on. ``before`` runs just before a memory write
    reaches the server: the moment at which somebody else changes the account's memories.
    """

    def __init__(self, service, token, loop):
        super().__init__('http://127.0.0.1:0', token)
        self.service, self.loop, self.before, self.paths = service, loop, None, []

    def request(self, method, path, payload=None):
        name = path.removeprefix(dream.TASK_PATH)
        self.paths.append(name)

        async def route():
            if name == '/memories/update':
                if self.before:
                    await self.before()
                return await memories.dream_task_update_memories(call(self.service, self.token), memories.DreamTaskMemoriesForm(**payload))
            if name == '/memories/reset':
                return await memories.dream_task_reset_memories(call(self.service, self.token))
            if name == '/memories/rollback':
                return await memories.dream_task_rollback(call(self.service, self.token))
            raise AssertionError(path)

        try:
            return asyncio.run_coroutine_threadsafe(route(), self.loop).result(30)
        except HTTPException as failure:
            error = self.refusal(SimpleNamespace(headers=failure.headers or {})) or RuntimeError(f'HTTP {failure.status_code} {failure.detail}')
            error.code = failure.status_code
            raise error from None
        except Exception as failure:  # what the server turns into a 500
            error = RuntimeError(f'HTTP 500 {type(failure).__name__}')
            error.code = 500
            raise error from None


ARGS = SimpleNamespace(force=False, reject_stale=True, yes=True, summary=None)
OLD = [('old-1', 'profile/01-基本情况', 'lives in Singapore'), ('old-2', 'profile/02-工作', 'works on compilers')]


@pytest.fixture
async def bench(env, vectors):
    """u1 with a two-section profile and a saved memory, u2 with a profile of its own, and dream.py's view of u1."""
    await env.add(
        *[Memory(id=key, user_id='u1', type='context', path=path, content=text, meta={'created_by': 'dreaming'}, created_at=5, updated_at=6)
          for key, path, text in OLD],
        Memory(id='note', user_id='u1', type='user', path=None, content='prefers short answers', meta=None, created_at=3, updated_at=3),
        Memory(id='theirs', user_id='u2', type='context', path='profile/01-基本情况', content='u2 profile', meta=None, created_at=4, updated_at=4),
    )
    loop = asyncio.get_running_loop()
    source = dream.Source(str(env.path), 'u1')
    state = dream.State(str(env.root), 'u1')
    # dream.py runs in worker threads here, one call at a time; its connections must follow it.
    source.db.close()
    state.db.close()
    source.db = sqlite3.connect(f'file:{env.path}?mode=ro', uri=True, timeout=30, check_same_thread=False)
    state.db = sqlite3.connect(env.root / 'dream.db', check_same_thread=False)
    source.db.row_factory = state.db.row_factory = sqlite3.Row

    def api(task=None):
        return RouteApi(env.service, env.service.issue(task or profile_task('u1')), loop)

    def proposal(*texts):
        rows = dream.profile_rows(source, 'global')
        return {'kind': 'profile', 'scope': 'global', 'user_id': 'u1', 'base': dream.rows_hash(rows),
                'base2': dream.rows_fingerprint(rows), 'chat_ids': list(proposal.chat_ids),
                'sections': [{'title': f'节{index}', 'content': text} for index, text in enumerate(texts, 1)]}

    proposal.chat_ids = []

    def archives():
        return [json.loads(path.read_text()) | {'name': path.name} for path in sorted((env.root / 'archive').glob('*.json'))]

    async def apply(api, *texts):
        await asyncio.to_thread(dream.apply_proposal, source, api, state, proposal(*texts), ARGS)

    async def rollback(name, summary=None, task=None):
        api_ = api(task or dreaming.Task('u1', ('rollback', 'reset'), rollback=True, archive=name))
        args = SimpleNamespace(archive=str(env.root / 'archive' / name), yes=True, force=False, summary=summary)
        try:
            await asyncio.to_thread(dream.command_rollback, source, api_, state, args)
        finally:
            rollback.paths = api_.paths
        return api_

    async def alter(memory_id, **values):
        async with env.maker() as session:
            await session.execute(update(Memory).where(Memory.id == memory_id).values(**values))
            await session.commit()

    async def edit(memory_id, text):
        await alter(memory_id, content=text)

    def profile_now():
        return sorted((row['path'], row['content']) for row in dream.profile_rows(source, 'global'))

    yield SimpleNamespace(env=env, vectors=vectors, source=source, state=state, api=api, proposal=proposal, archives=archives,
                          apply=apply, rollback=rollback, edit=edit, alter=alter, profile=profile_now, start=env.snapshot())
    source.db.close()
    state.db.close()


def indexed(vectors):
    """Ids in the last full rebuild of a vector collection."""
    return sorted(item['id'] for item in vectors.upsert.await_args.kwargs['items'])


@pytest.mark.anyio
async def test_embedding_failure_after_the_commit_can_be_undone_completely(bench):
    env, vectors = bench.env, bench.vectors
    vectors.down = True  # the provider fails from here on: the write commits, nothing is indexed
    with pytest.raises(dream.IndexPending):
        await bench.apply(bench.api(), 'new one', 'new two', 'new three')

    # The database holds the new profile. The archive, written before the request, already says
    # which rows to put back and which to remove, and that the index is what is missing.
    (record,) = bench.archives()
    assert bench.profile() == [('profile/01-节1', 'new one'), ('profile/02-节2', 'new two'), ('profile/03-节3', 'new three')]
    created = sorted(row['id'] for row in dream.profile_rows(bench.source, 'global'))
    assert sorted(record['created_ids']) == created and len(created) == 3
    assert (record['status'], sorted(row['id'] for row in record['rows'])) == ('committed', ['old-1', 'old-2'])
    assert record['after']['gone'] == ['old-1', 'old-2'] and sorted(record['after']['rows']) == created
    assert vectors.upsert.await_count == 0

    # Rolled back by the admin while the provider is still down: the rows are back exactly, the
    # archive says the index is due, and the run reports that.
    summary = env.tmp / 'rollback.json'
    with pytest.raises(RuntimeError):
        await bench.rollback(record['name'], str(summary))
    assert env.snapshot() == bench.start  # ids, text, dates: every row of every account as before
    assert bench.archives()[0]['rollback'] == 'restored'
    assert json.loads(summary.read_text()) == {'restored': 2, 'removed': 3, 'state': 'index_pending'}
    assert vectors.upsert.await_count == 0

    # The provider is back: the same rollback again only rebuilds the index. Nothing is restored twice.
    vectors.down = 0
    await bench.rollback(record['name'], str(summary))
    assert env.snapshot() == bench.start and bench.archives()[0]['rollback'] == 'done'
    assert '/memories/rollback' not in bench.rollback.paths and bench.rollback.paths.count('/memories/reset') == 1
    assert indexed(vectors) == ['note', 'old-1', 'old-2'] and vectors.delete_collection.await_args.args == ('user-memory-u1',)
    assert json.loads(summary.read_text())['state'] == 'done'
    # And once more: nothing left to do, nothing touched.
    await bench.rollback(record['name'])
    assert bench.rollback.paths == [] and env.snapshot() == bench.start


@pytest.mark.anyio
async def test_index_failure_is_repaired_by_rebuilding(bench):
    env, vectors = bench.env, bench.vectors
    # The provider fails once: the write is committed, the index is rebuilt in the same run.
    vectors.down = 1
    api = bench.api()
    await bench.apply(api, 'first')
    assert api.paths == ['/memories/update', '/memories/reset'] and bench.profile() == [('profile/01-节1', 'first')]
    (record,) = bench.archives()
    assert record['status'] == 'done'
    assert indexed(vectors) == sorted(['note', *record['created_ids']])

    # It stays down for the whole run: the run fails, the archive says what is missing, and the
    # next run of the account starts by rebuilding the index.
    vectors.down = True
    with pytest.raises(dream.IndexPending):
        await bench.apply(bench.api(), 'second')
    assert [item['status'] for item in bench.archives()] == ['done', 'committed'] and bench.profile() == [('profile/01-节1', 'second')]
    api = bench.api()
    with pytest.raises(RuntimeError):
        await asyncio.to_thread(dream.recover, bench.source, api, bench.state)  # still down: nothing changes
    assert [item['status'] for item in bench.archives()] == ['done', 'committed']
    vectors.down = 0
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == ['/memories/reset'] and [item['status'] for item in bench.archives()] == ['done', 'done']
    assert indexed(vectors) == sorted(['note', *bench.archives()[1]['created_ids']])
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == []  # nothing waits any more

    # A run that died between sending the write and recording its outcome: the archive is still
    # 'pending'. The rows it names are in the database, so the next run finishes it.
    record = bench.archives()[1]
    (env.root / 'archive' / record['name']).write_text(json.dumps({**record, 'status': 'pending'}))
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == ['/memories/reset'] and bench.archives()[1]['status'] == 'done'
    # A pending archive whose rows are not in the database: nobody can tell from here whether its
    # write never happened. It is kept, however old, and says that its outcome is not known.
    for name, age in (('profile-global-20261201-000000-000001.json', 86400 * 30), ('profile-global-20261201-000000-000002.json', 5)):
        ghost = {**record, 'status': 'pending', 'archived_at': int(dream.time.time()) - age, 'created_ids': ['never'],
                 'after': {'v': 2, 'rows': {'never': '0' * 16}, 'gone': []}}
        ghost.pop('name')
        (env.root / 'archive' / name).write_text(json.dumps(ghost))
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == []
    ghosts = [item for item in bench.archives() if item['name'].startswith('profile-global-20261201')]
    assert [(item['status'], len(item['rows'])) for item in ghosts] == [('uncertain', 1), ('uncertain', 1)]


@pytest.mark.anyio
async def test_a_profile_that_changed_under_the_write_is_refused_whole(bench):
    env, vectors = bench.env, bench.vectors
    api = bench.api()

    async def user_edits():  # after dream.py read the profile, before its write reaches the server
        await bench.edit('old-2', 'works on databases now')

    api.before = user_edits
    with pytest.raises(dream.StaleMemories):
        await bench.apply(api, 'built on the old profile')
    edited = [row if row[0] != 'old-2' else (*row[:4], 'works on databases now', *row[5:]) for row in bench.start]
    assert env.snapshot() == edited  # the edit is there; no row removed, none added
    assert bench.archives() == [] and api.paths == ['/memories/update']
    assert vectors.upsert.await_count == 0 and memories.embed_memory_content.await_count == 0
    assert memories.publish_event.await_count == 0

    # A new profile row counts as a change too, and so does one that went away.
    for change in (lambda: env.add(Memory(id='extra', user_id='u1', type='context', path='profile/03-x', content='x', created_at=9, updated_at=9)),
                   lambda: Memories.delete_memory_by_id('old-1')):
        api = bench.api()
        api.before = change
        with pytest.raises(dream.StaleMemories):
            await bench.apply(api, 'built on what was there')
        assert bench.archives() == [] and vectors.upsert.await_count == 0
        assert not [row for row in env.snapshot() if 'built on' in row[4]]
    # What does not belong to the profile may change freely: the write goes through.
    api = bench.api()
    api.before = lambda: bench.edit('note', 'prefers long answers')
    await bench.apply(api, 'fresh')
    assert bench.profile() == [('profile/01-节1', 'fresh')] and [item['status'] for item in bench.archives()] == ['done']
    assert ('note', 'u1', 'user', None, 'prefers long answers', 3, 3) in env.snapshot()
    assert ('theirs', 'u2', 'context', 'profile/01-基本情况', 'u2 profile', 4, 4) in env.snapshot()


@pytest.mark.anyio
async def test_the_check_and_the_write_are_one_transaction(bench):
    env = bench.env
    seen = {}

    async def check(db, rows):
        seen['rows'] = sorted(row.id for row in rows)
        other = sqlite3.connect(env.path, timeout=0)
        try:  # while the check looks, nobody else can write: not this account's rows, not anyone's
            other.execute("update memory set content = 'raced' where id = 'old-1'")
            other.commit()
            seen['raced'] = True
        except sqlite3.OperationalError as error:
            seen['raced'] = str(error)
        finally:
            other.close()
        if seen.get('refuse'):
            raise MemoryConflict('no')

    operations = [{'action': 'remove', 'id': 'old-1'}, {'action': 'add', 'type': 'context', 'path': 'profile/01-a', 'content': 'a'}]
    seen['refuse'] = True
    with pytest.raises(MemoryConflict):
        await Memories.apply_memory_operations('u1', operations, check=check)
    assert seen['raced'] == 'database is locked' and seen['rows'] == ['note', 'old-1', 'old-2'] and env.snapshot() == bench.start
    seen['refuse'] = False
    await Memories.apply_memory_operations('u1', operations, check=check)
    assert seen['raced'] == 'database is locked' and 'old-1' not in {row[0] for row in env.snapshot()}
    with pytest.raises(MemoryConflict):
        seen['refuse'] = True
        await Memories.restore_memories('u1', [], ['old-2'], check=check)
    assert 'old-2' in {row[0] for row in env.snapshot()}
    # An id of another account among the rows to restore or remove: nothing is changed.
    seen['refuse'] = False
    before = env.snapshot()
    for rows, remove in (([{'id': 'theirs', 'type': 'context', 'path': None, 'content': 'taken', 'meta': None, 'created_at': 1, 'updated_at': 1}], ['old-2']),
                         ([], ['old-2', 'theirs'])):
        with pytest.raises(MemoryConflict):
            await Memories.restore_memories('u1', rows, remove, check=check)
        assert env.snapshot() == before


@pytest.mark.anyio
async def test_removing_and_adding_the_same_text_keeps_it(bench):
    # A profile section the model left as it was: removed and added again in one batch.
    key, path, text = OLD[0]
    results = await Memories.apply_memory_operations('u1', [
        {'action': 'remove', 'id': 'old-1'}, {'action': 'remove', 'id': 'old-2'},
        {'action': 'add', 'type': 'context', 'path': path, 'content': text}])
    assert [result['status'] for result in results] == ['deleted', 'deleted', 'created']
    assert bench.profile() == [(path, text)]


@pytest.mark.anyio
async def test_stale_rollback_of_another_account_is_refused(bench):
    env, vectors = bench.env, bench.vectors
    await bench.apply(bench.api(), 'first apply')
    (first,) = bench.archives()
    applied = env.snapshot()

    # The account changed its profile after the apply: the rollback would undo that too. Refused.
    new_id = first['created_ids'][0]
    await bench.edit(new_id, 'edited by its owner')
    edited = env.snapshot()
    summary = env.tmp / 'rollback.json'
    with pytest.raises(dream.StaleMemories):
        await bench.rollback(first['name'], str(summary))
    assert env.snapshot() == edited and bench.archives()[0].get('rollback') is None  # the noted intent is taken back
    assert bench.rollback.paths == ['/memories/rollback'] and json.loads(summary.read_text())['state'] == 'stale'
    await bench.edit(new_id, 'first apply')
    assert env.snapshot() == applied

    # A later apply replaced what the first one wrote: the first cannot be rolled back on its own.
    await bench.apply(bench.api(), 'second apply')
    first, second = bench.archives()
    latest = env.snapshot()
    with pytest.raises(dream.StaleMemories):
        await bench.rollback(first['name'])
    assert env.snapshot() == latest
    # Newest first, they both can: back to the state before either.
    await bench.rollback(second['name'])
    assert env.snapshot() == applied
    await bench.rollback(first['name'])
    assert env.snapshot() == bench.start and [item['rollback'] for item in bench.archives()] == ['done', 'done']
    assert indexed(vectors) == ['note', 'old-1', 'old-2']
    # Rolled back once is rolled back: the server refuses to restore it again.
    task = dreaming.Task('u1', ('rollback', 'reset'), rollback=True, archive=first['name'])
    await refused(memories.dream_task_rollback(call(env.service, env.service.issue(task))), 409, 'stale')

    # An archive without the state its apply left (from before this) is not restored through a task.
    old = archive(env.root, 'u1', 'profile-global-20261101-050000-000001.json', rows=[{'id': 'old-1', 'type': 'context', 'path': 'p', 'content': 'older', 'meta': None, 'created_at': 1, 'updated_at': 1}])
    task = dreaming.Task('u1', ('rollback', 'reset'), rollback=True, archive=old)
    await refused(memories.dream_task_rollback(call(env.service, env.service.issue(task))), 409, 'stale')
    # Nor an archive of another account, whatever the task says.
    theirs = archive(env.root, 'u2', 'profile-global-20261101-050000-000002.json', after={'v': 2, 'rows': {}, 'gone': []})
    task = dreaming.Task('u1', ('rollback', 'reset'), rollback=True, archive=theirs)
    await refused(memories.dream_task_rollback(call(env.service, env.service.issue(task))))
    assert env.snapshot() == bench.start


@pytest.mark.anyio
async def test_rollback_looks_at_the_account_inside_the_transaction(bench, monkeypatch):
    env = bench.env
    await bench.apply(bench.api(), 'applied')
    (record,) = bench.archives()
    applied = env.snapshot()
    # The account is set to pending between the check at the door and the transaction: the door
    # check (stubbed here to its earlier answer) passes, the look inside the transaction does not.
    user = await dreaming.eligible_user('u1', rollback=True)
    await env.change('u1', role='pending')
    monkeypatch.setattr(dreaming, 'eligible_user', AsyncMock(return_value=user))
    task = dreaming.Task('u1', ('rollback', 'reset'), rollback=True, archive=record['name'])
    token = env.service.issue(task)
    await refused(memories.dream_task_rollback(call(env.service, token)))
    assert env.snapshot() == applied and env.service.task_for(token) is None and bench.archives()[0].get('rollback') is None
    # The same for an apply: memory switched off a moment ago.
    await env.change('u1', role='user', settings={'ui': {'memory': False}})
    token = env.service.issue(profile_task('u1'))
    form = memories.DreamTaskMemoriesForm(expect=STATE, operations=[{'action': 'add', 'content': 'late'}])
    await refused(memories.dream_task_update_memories(call(env.service, token), form))
    assert env.snapshot() == applied and env.service.task_for(token) is None
    assert memories.publish_event.await_count == 1  # the apply at the top, nothing since


@pytest.mark.anyio
async def test_own_account_rollback_checks_new_archives_and_keeps_old_ones_as_they_were(bench):
    env = bench.env
    await bench.apply(bench.api(), 'applied')
    (record,) = bench.archives()
    applied = env.snapshot()
    own = dream.Api('http://127.0.0.1:1', 'sk-own')  # the API-key path: the child writes the database itself
    own.reset_index = lambda: None

    await bench.edit(record['created_ids'][0], 'edited since')
    edited = env.snapshot()
    with pytest.raises(dream.StaleMemories):
        own.restore(bench.source, record)
    assert env.snapshot() == edited
    own.restore(bench.source, record, force=True)  # --force: the owner's own decision
    assert env.snapshot() == bench.start

    # An archive from before archives recorded the state they left: restored without that check, as before.
    old = {key: value for key, value in record.items() if key not in ('after', 'status', 'name')}
    old['rows'] = [{**row, 'content': 'from an old archive'} for row in old['rows']]
    old['created_ids'] = []
    path = env.root / 'archive' / 'profile-global-20261101-050000-000001.json'
    path.write_text(json.dumps(old))
    args = SimpleNamespace(archive=str(path), yes=True, force=False, summary=None)
    dream.command_rollback(bench.source, own, bench.state, args)
    assert sorted(row['content'] for row in dream.profile_rows(bench.source, 'global')) == ['from an old archive'] * 2
    assert json.loads(path.read_text())['rollback'] == 'done'
    dream.command_rollback(bench.source, own, bench.state, args)  # and again, as it always could be


@pytest.mark.anyio
async def test_expectation_and_ids_on_the_ordinary_route(bench):
    env = bench.env
    request = call(env.service)
    rows = [{'id': key, 'type': 'context', 'path': path, 'content': text} for key, path, text in OLD]
    note = {'id': 'note', 'type': 'user', 'path': None, 'content': 'prefers short answers'}
    new_id = '99999999-8888-4777-8666-555555555555'
    form = lambda source, expect, **operation: memories.UpdateMemoriesForm(source=source, expect=expect, operations=[operation])
    u1, admin = await dreaming.eligible_user('u1'), await dreaming.eligible_user('admin')

    # Built on a state that is not there (any more): 409, nothing written. Anybody may say what they expect.
    for expect in ({'v': 2, 'profile': {'scope': 'global', 'hash': dream.rows_fingerprint(rows[:1])}},
                   {'v': 2, 'rows': {'old-1': dream.row_hash({**rows[0], 'content': 'other text'})}},
                   {'v': 2, 'rows': {'old-1': dream.row_hash({**rows[0], 'path': 'profile/01-other'})}},
                   {'v': 2, 'rows': {'old-1': dream.row_hash({**rows[0], 'type': 'user'})}},
                   {'v': 2, 'rows': {'missing': '0' * 16}}, {'v': 2, 'gone': ['old-2']}):
        with pytest.raises(HTTPException) as conflict:
            await memories.update_memories(request, form('tool', expect, action='add', content='x'), user=u1)
        assert conflict.value.status_code == 409 and env.snapshot() == bench.start
    expect = {'v': 2, 'profile': {'scope': 'global', 'hash': dream.rows_fingerprint(rows)}, 'rows': {'note': dream.row_hash(note)}, 'gone': ['nope']}
    (result,) = await memories.update_memories(request, form('tool', expect, action='add', content='x', path='notes/x'), user=u1)
    assert result['status'] == 'created'
    # Events of the ordinary route are what they were: one per memory.
    assert memories.publish_event.await_args.kwargs['data']['content_preview'] == 'x'

    # The id of an added row. A memory id is a key of the whole table, so naming one is not for
    # everybody: an ordinary account's id is ignored whatever source it claims, as it always was
    # (a model's tool call may carry one), and so is an admin's unless the write is its dreaming run's.
    for user, source in ((u1, 'dreaming'), (u1, 'tool'), (u1, 'bio'), (u1, None), (admin, 'tool'), (admin, None)):
        for wanted in (new_id, 'old-1', 'theirs', 'not-a-uuid'):
            (result,) = await memories.update_memories(request, form(source, None, action='add', id=wanted, content=f'{user.id} {source} {wanted}'), user=user)
            assert result['status'] == 'created' and result['memory']['id'] not in (new_id, 'old-1', 'theirs', 'not-a-uuid')
    assert ('old-1', 'u1', 'context', 'profile/01-基本情况', 'lives in Singapore', 5, 6) in env.snapshot()
    assert ('theirs', 'u2', 'context', 'profile/01-基本情况', 'u2 profile', 4, 4) in env.snapshot()
    assert new_id not in {row[0] for row in env.snapshot()}
    # The admin's own dreaming run: honoured, checked as a UUID, refused when taken (by anyone).
    (result,) = await memories.update_memories(request, form('dreaming', None, action='add', id=new_id, content='by the admin run'), user=admin)
    assert result['memory']['id'] == new_id and (new_id, 'admin') in {row[:2] for row in env.snapshot()}
    before = env.snapshot()
    for wanted, code in (('not-a-uuid', 400), (new_id, 404), ('old-1', 400)):
        with pytest.raises(HTTPException) as failure:
            await memories.update_memories(request, form('dreaming', None, action='add', id=wanted, content='again'), user=admin)
        assert failure.value.status_code == code and env.snapshot() == before


@pytest.mark.anyio
async def test_consolidation_is_guarded_the_same_way(bench):
    env, vectors = bench.env, bench.vectors
    await env.add(*[Memory(id=key, user_id='u1', type='context', path=None, content=text, meta=None, created_at=at, updated_at=at)
                    for key, text, at in (('c1', 'likes tea', 10), ('c2', 'likes green tea', 11), ('c3', 'has a cat', 12))])
    start = env.snapshot()
    proposal = {'kind': 'consolidate', 'scope': 'global', 'memory_type': 'context', 'user_id': 'u1',
                'groups': [{'ids': ['c1', 'c2'], 'content': 'likes tea, green most of all',
                            'sources': {'c1': dream.content_hash('likes tea'), 'c2': dream.content_hash('likes green tea')}}]}
    api = bench.api()
    api.before = lambda: bench.edit('c2', 'likes black tea')  # between dream.py's look and the write
    with pytest.raises(dream.StaleMemories):
        await asyncio.to_thread(dream.apply_proposal, bench.source, api, bench.state, proposal, ARGS)
    await bench.edit('c2', 'likes green tea')
    assert env.snapshot() == start and bench.archives() == []

    vectors.down = True  # committed, not indexed
    with pytest.raises(dream.IndexPending):
        await asyncio.to_thread(dream.apply_proposal, bench.source, bench.api(), bench.state, proposal, ARGS)
    (record,) = bench.archives()
    merged = {'type': 'context', 'path': None, 'content': 'likes tea, green most of all'}
    assert record['status'] == 'committed' and record['after'] == {'v': 2, 'rows': {'c1': dream.row_hash(merged)}, 'gone': ['c2']}
    assert {row[0]: row[4] for row in env.snapshot() if row[0] in ('c1', 'c2', 'c3')} == {'c1': 'likes tea, green most of all', 'c3': 'has a cat'}
    vectors.down = 0
    await bench.rollback(record['name'])
    assert env.snapshot() == start and bench.archives()[0]['rollback'] == 'done'


@pytest.mark.anyio
async def test_no_text_leaves_through_logs_or_events(bench, monkeypatch, caplog):
    env = bench.env
    seen = []

    async def answer_from_provider(request, form_data, user):
        seen.append(form_data)
        return {'choices': [{'message': {'content': 'PROFILE-TEXT-FROM-MODEL'}}], 'usage': {'prompt_tokens': 3, 'completion_tokens': 2}}

    monkeypatch.setattr(provider, 'generate_chat_completion', answer_from_provider)
    for name in ('generate_chat_completion', 'dispatch_chat_completion'):
        monkeypatch.setattr(chat_utils, name, AsyncMock(side_effect=AssertionError('not through the dispatcher')))
    logged = MagicMock()
    monkeypatch.setattr(memories, 'log_model_usage', logged)
    caplog.set_level('DEBUG')
    token = env.service.issue(profile_task('u1'))
    form = memories.DreamTaskCompletionForm(model='digest-model', purpose='digest', messages=[{'role': 'user', 'content': 'CONVERSATION-TEXT-OF-U1'}])
    await memories.dream_task_completion(call(env.service, token), form)
    assert seen[0]['messages'][0]['content'] == 'CONVERSATION-TEXT-OF-U1'
    assert logged.call_args.args[1].id == 'u1' and logged.call_args.kwargs == {'task': 'dreaming'}  # usage: numbers, under the account

    await bench.apply(bench.api(), 'PROFILE-TEXT-FROM-MODEL about u1')
    (record,) = bench.archives()
    await bench.rollback(record['name'])
    events = memories.publish_event.await_args_list
    assert [event.kwargs['data'] for event in events] == [
        {'source': 'dreaming', 'created': 1, 'updated': 0, 'deleted': 2},
        {'source': 'dreaming', 'operation': 'rollback', 'restored': 2, 'deleted': 1},
        {'count': 3, 'reindex': True},
    ]
    assert all(event.kwargs['subject_id'] == 'u1' and event.kwargs['subject_type'] == 'user' for event in events)
    # The application's own loggers, at debug level. (The SQLite driver's debug log prints every
    # statement of every request with its values; that is not this path's doing and not checked here.)
    written = '\n'.join(record.getMessage() for record in caplog.records if not record.name.startswith('aiosqlite'))
    assert any(record.name.startswith('aiosqlite') for record in caplog.records)  # debug logging was on
    for text in ('CONVERSATION-TEXT', 'PROFILE-TEXT', 'lives in Singapore', '基本情况', '节1'):
        assert text not in written and text not in repr(events), text


# ---------------------------------------------------------------------------------------------
# Second review: what cannot be told is kept, the whole row counts, rollbacks that stop half way,
# provider errors that quote the request
# ---------------------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_an_archive_is_dropped_only_when_the_server_refused(bench):
    env, vectors = bench.env, bench.vectors

    # 1. Committed, then the run ended before recording it (the archive is still 'pending'), then
    # the account edited one of the new rows. The next run cannot recognise the write, and must not
    # conclude that it never happened: the archive holds the only copy of the old sections.
    await bench.apply(bench.api(), 'new one', 'new two')
    (record,) = bench.archives()
    path = env.root / 'archive' / record['name']
    path.write_text(json.dumps({**record, 'status': 'pending', 'archived_at': 1}))  # long ago, too
    await bench.edit(record['created_ids'][0], 'edited by its owner the day after')
    edited = env.snapshot()
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    (kept,) = bench.archives()
    assert api.paths == [] and env.snapshot() == edited
    assert kept['status'] == 'uncertain' and sorted(row['content'] for row in kept['rows']) == ['lives in Singapore', 'works on compilers']
    await asyncio.to_thread(dream.recover, bench.source, bench.api(), bench.state)  # and stays, run after run
    assert bench.archives()[0]['status'] == 'uncertain'
    # Its owner can still put the old sections back with it.
    with pytest.raises(dream.StaleMemories):
        dream.Api('http://127.0.0.1:1', 'sk').restore(bench.source, {**kept, 'path': str(path)})
    dream.Api('http://127.0.0.1:1', 'sk').restore(bench.source, {**kept, 'path': str(path)}, force=True)
    assert env.snapshot() == bench.start
    path.unlink()

    # 2. The call fails without an answer and the database shows the old state. That is not proof
    # either: the request may be on its way. Kept, marked; and when the write does land, the next
    # run sees it, rebuilds the index and the archive can undo it.
    api = bench.api()
    sent = {}

    def lost(method, path_, payload=None):
        sent.update(payload or {})
        raise RuntimeError('connection reset')  # no status code: nobody answered

    api.request = lost
    with pytest.raises(RuntimeError, match='connection reset'):
        await bench.apply(api, 'late one')
    (record,) = bench.archives()
    assert record['status'] == 'uncertain' and env.snapshot() == bench.start and len(record['rows']) == 2
    await asyncio.to_thread(dream.recover, bench.source, bench.api(), bench.state)
    assert bench.archives()[0]['status'] == 'uncertain' and env.snapshot() == bench.start
    form = memories.DreamTaskMemoriesForm(**sent)  # the request arrives after all
    await memories.dream_task_update_memories(call(env.service, env.service.issue(profile_task('u1'))), form)
    assert bench.profile() == [('profile/01-节1', 'late one')]
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == ['/memories/reset'] and bench.archives()[0]['status'] == 'done'
    await bench.rollback(record['name'])
    assert env.snapshot() == bench.start

    # 3. The server answered and refused: only then is it certain that nothing was written.
    before = len(bench.archives())
    api = bench.api()
    with pytest.raises(RuntimeError) as refused_:
        await asyncio.to_thread(dream.apply_proposal, bench.source, api, bench.state,
                                {**bench.proposal('x'), 'sections': [{'title': 'bad\x01title', 'content': 'x'}]}, ARGS)
    assert refused_.value.code == 400 and len(bench.archives()) == before and env.snapshot() == bench.start
    vectors.down = True  # an answer that is no refusal (500), rows written: kept as committed
    with pytest.raises(dream.IndexPending):
        await bench.apply(bench.api(), 'kept')
    assert bench.archives()[-1]['status'] == 'committed'


@pytest.mark.anyio
async def test_path_and_kind_of_a_row_are_part_of_the_state(bench):
    env = bench.env
    rows = dream.profile_rows(bench.source, 'global')
    moved = [{**rows[0], 'path': 'profile/01-renamed'}, rows[1]]
    assert dream.rows_hash(rows) == dream.rows_hash(moved)  # the old fingerprint does not see it
    assert dream.rows_fingerprint(rows) != dream.rows_fingerprint(moved)
    assert dream.row_hash(rows[0]) != dream.row_hash({**rows[0], 'type': 'user'}) != dream.row_hash(moved[0])
    old_style = {'profile': {'scope': 'global', 'hash': dream.rows_hash(rows)}, 'rows': {'old-1': dream.content_hash('lives in Singapore')}}
    new_style = {'v': 2, 'profile': {'scope': 'global', 'hash': dream.rows_fingerprint(rows)}, 'rows': {'old-1': dream.row_hash(rows[0])}}
    assert dream.state_matches(moved, old_style) and dream.state_matches(rows, new_style) and not dream.state_matches(moved, new_style)
    # Proposals: a new one notices, one from before compares the text as it did.
    assert dream.profile_stale(moved, bench.proposal('x')) and not dream.profile_stale(moved, {'base': dream.rows_hash(rows)})
    group = {'ids': ['old-1'], 'content': 'merged', 'sources': {'old-1': dream.content_hash('lives in Singapore')}}
    by_id = {'old-1': moved[0]}
    assert dream.consolidation_groups(by_id, {'groups': [group]}) == ([group], 0)
    assert dream.consolidation_groups(by_id, {'groups': [{**group, 'fingerprints': {'old-1': dream.row_hash(rows[0])}}]}) == ([], 1)

    # An apply: the account renames a section, or changes its kind, between dream.py's look and the write.
    for change in ({'path': 'profile/02-改名'}, {'type': 'user'}, {'path': '@pastor/profile/02-工作'}):
        api = bench.api()
        api.before = lambda change=change: bench.alter('old-2', **change)
        with pytest.raises(dream.StaleMemories):
            await bench.apply(api, 'built on the profile as it was')
        assert bench.archives() == [] and not [row for row in env.snapshot() if 'built on' in row[4]]
        await bench.alter('old-2', path='profile/02-工作', type='context')
    assert env.snapshot() == bench.start

    # A rollback: the same edits to a row the apply wrote, and a section added beside them.
    await bench.apply(bench.api(), 'applied one', 'applied two')
    (record,) = bench.archives()
    applied = env.snapshot()
    first = record['created_ids'][0]
    for change in ({'path': 'profile/01-renamed'}, {'type': 'user'}, {'path': '@pastor/profile/01-节1'}, {'path': 'notes/moved out of the profile'}):
        await bench.alter(first, **change)
        changed = env.snapshot()
        with pytest.raises(dream.StaleMemories):
            await bench.rollback(record['name'])
        assert env.snapshot() == changed and bench.archives()[0].get('rollback') is None
        await bench.alter(first, path='profile/01-节1', type='context')
    await env.add(Memory(id='extra', user_id='u1', type='context', path='profile/09-own section', content='added by the account', created_at=9, updated_at=9))
    with pytest.raises(dream.StaleMemories):  # the whole profile of the scope, not only the rows the apply wrote
        await bench.rollback(record['name'])
    assert len(env.snapshot()) == len(applied) + 1
    await Memories.delete_memory_by_id('extra')
    await env.add(Memory(id='elsewhere', user_id='u1', type='context', path='@pastor/profile/01-x', content='another scope', created_at=9, updated_at=9),
                  Memory(id='plain', user_id='u1', type='context', path=None, content='not a profile row', created_at=9, updated_at=9))
    await bench.rollback(record['name'])  # what is not this scope's profile does not stand in the way
    assert [row for row in env.snapshot() if row[0] not in ('elsewhere', 'plain')] == bench.start

    # An archive that recorded text only is no protection for someone else's account.
    weak = archive(env.root, 'u1', 'profile-global-20261101-050000-000003.json', status='done', after={'rows': {}, 'gone': []})
    task = dreaming.Task('u1', ('rollback', 'reset'), rollback=True, archive=weak)
    await refused(memories.dream_task_rollback(call(env.service, env.service.issue(task))), 409, 'stale')


@pytest.mark.anyio
async def test_rollback_that_stopped_between_the_commit_and_the_note(bench, monkeypatch):
    env, vectors = bench.env, bench.vectors
    real = env.service.mark_archive
    stops = []

    def stopping(name, **changes):
        if changes.get('rollback') == 'restored' and stops:
            stops.pop()
            raise RuntimeError('the server stopped here')
        return real(name, **changes)

    monkeypatch.setattr(env.service, 'mark_archive', stopping)

    # 1. The transaction commits, the server stops before noting it. Asked again: the rows are
    # found restored, nothing is written a second time, the index is rebuilt.
    await bench.apply(bench.api(), 'applied')
    (record,) = bench.archives()
    events_before = memories.publish_event.await_count
    stops.append(1)
    with pytest.raises(RuntimeError):
        await bench.rollback(record['name'])
    assert env.snapshot() == bench.start and bench.archives()[0]['rollback'] == 'restoring'
    assert vectors.delete_collection.await_count == 0  # the index was not touched yet
    await bench.rollback(record['name'])
    assert bench.rollback.paths == ['/memories/rollback', '/memories/reset']
    assert env.snapshot() == bench.start and bench.archives()[0]['rollback'] == 'done' and indexed(vectors) == ['note', 'old-1', 'old-2']
    assert memories.publish_event.await_count == events_before + 1  # the index rebuild; no second "restored"

    # 2. The same stop, and nobody asks again: the account's next run finishes it.
    await bench.apply(bench.api(), 'applied again')
    record = bench.archives()[1]
    stops.append(1)
    with pytest.raises(RuntimeError):
        await bench.rollback(record['name'])
    assert env.snapshot() == bench.start and bench.archives()[1]['rollback'] == 'restoring'
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == ['/memories/reset'] and bench.archives()[1]['rollback'] == 'done' and env.snapshot() == bench.start

    # 3. It stopped before the transaction: the intent is noted, the rows are still what the apply
    # left. Asked again, the rollback is done; the next run alone does not do it for the admin.
    await bench.apply(bench.api(), 'applied a third time')
    record = bench.archives()[2]
    applied = env.snapshot()
    real(record['name'], rollback='restoring')
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == [] and env.snapshot() == applied and bench.archives()[2]['rollback'] == 'restoring'
    # ... unless the memories changed in the meantime: refused, and the note stays as it was.
    await bench.edit(record['created_ids'][0], 'edited')
    with pytest.raises(dream.StaleMemories):
        await bench.rollback(record['name'])
    assert bench.archives()[2]['rollback'] == 'restoring'
    await bench.edit(record['created_ids'][0], 'applied a third time')
    await bench.rollback(record['name'])
    assert env.snapshot() == bench.start and bench.archives()[2]['rollback'] == 'done'

    # 4. One's own account (the child writes the database itself): the same window, the same way out.
    await bench.apply(bench.api(), 'applied a fourth time')
    record = bench.archives()[3]
    path = str(env.root / 'archive' / record['name'])
    own = dream.Api('http://127.0.0.1:1', 'sk-own')
    resets = []
    own.reset_index = lambda: resets.append(1)
    own.restore(bench.source, {**record, 'path': path})  # committed; the run ends before noting 'restored'
    assert env.snapshot() == bench.start and bench.archives()[3]['rollback'] == 'restoring'
    args = SimpleNamespace(archive=path, yes=True, force=False, summary=None)
    dream.command_rollback(bench.source, own, bench.state, args)
    assert env.snapshot() == bench.start and bench.archives()[3]['rollback'] == 'done' and resets == [1]
    # A first attempt that is refused leaves no intent behind.
    await bench.apply(bench.api(), 'applied a fifth time')
    record = bench.archives()[4]
    await bench.edit(record['created_ids'][0], 'edited')
    with pytest.raises(dream.StaleMemories):
        own.restore(bench.source, {**record, 'path': str(env.root / 'archive' / record['name'])})
    assert bench.archives()[4].get('rollback') is None


@pytest.mark.anyio
async def test_index_rebuilt_later_marks_the_conversations_folded(bench):
    env = bench.env
    with sqlite3.connect(env.path) as db:
        for chat in ('chat-a', 'chat-b'):
            db.execute('insert into chat values (?, ?, ?, 1, 1, ?, null, 0)', (chat, 'u1', chat, '{}'))
    bench.proposal.chat_ids = ['chat-a', 'chat-b']
    await bench.apply(bench.api(), 'folded')
    (record,) = bench.archives()
    # As a run would leave it that was killed right after the commit: no outcome noted, digests not marked.
    (env.root / 'archive' / record['name']).write_text(json.dumps({**record, 'status': 'pending', 'archived_at': 1000}))
    with sqlite3.connect(env.root / 'dream.db') as db:
        db.execute('delete from digest')
        db.executemany("insert into digest values (?, 'u1', 'global', 1, '2026-01-01', ?, 'm', '[]', null)", [('chat-a', 900), ('chat-b', 1100)])
    api = bench.api()
    await asyncio.to_thread(dream.recover, bench.source, api, bench.state)
    assert api.paths == ['/memories/reset'] and bench.archives()[0]['status'] == 'done'
    with sqlite3.connect(env.root / 'dream.db') as db:
        folded = dict(db.execute('select chat_id, folded_at is not null from digest'))
    # chat-b was digested again after that apply was prepared: its new facts are still to be folded.
    assert folded == {'chat-a': 1, 'chat-b': 0}


@pytest.mark.anyio
async def test_provider_errors_do_not_carry_the_request(bench, monkeypatch, caplog):
    env = bench.env
    caplog.set_level('DEBUG')
    token = env.service.issue(profile_task('u1', digest=20))
    quoted = {'error': {'message': 'cannot process: CONVERSATION-TEXT-OF-U1 ...', 'code': 'invalid_prompt CONVERSATION-TEXT'}}

    # What the provider route hands back for a failed call is not passed on to the child.
    from fastapi.responses import JSONResponse, PlainTextResponse

    for answer, code in ((JSONResponse(quoted, status_code=400), 400), (PlainTextResponse('CONVERSATION-TEXT-OF-U1', status_code=503, headers={'Retry-After': '7'}), 503),
                         (PlainTextResponse('CONVERSATION-TEXT-OF-U1', status_code=200), 502)):
        monkeypatch.setattr(provider, 'generate_chat_completion', AsyncMock(return_value=answer))
        request = call(env.service, token)
        response = await memories.dream_task_completion(request, completion())
        assert request.state.content_private is True
        assert (response.status_code, json.loads(response.body)) == (code, {'detail': 'upstream_error', 'status': code})
        assert response.headers.get('retry-after') == ('7' if code == 503 else None)
    monkeypatch.setattr(provider, 'generate_chat_completion', AsyncMock(side_effect=RuntimeError('CONVERSATION-TEXT-OF-U1')))
    with pytest.raises(HTTPException) as failure:
        await memories.dream_task_completion(call(env.service, token), completion())
    assert failure.value.detail == 'RuntimeError'

    # Nor an error inside the stream.
    async def body():
        yield b'data: {"choices": [{"delta": {"content": "fine so far"}}]}\n\n'
        yield 'data: ' + json.dumps(quoted) + '\n\n'
        yield b'data: [DONE]\n\n'

    monkeypatch.setattr(provider, 'generate_chat_completion', AsyncMock(return_value=StreamingResponse(body(), media_type='text/event-stream')))
    response = await memories.dream_task_completion(call(env.service, token), completion())
    chunks = [chunk if isinstance(chunk, str) else chunk.decode() async for chunk in response.body_iterator]
    assert 'fine so far' in chunks[0] and json.loads(chunks[1][5:]) == {'error': {'type': 'upstream_error'}} and len(chunks) == 3

    # What the provider route logs and publishes about the failure: its class and status, for a
    # request of a task; everything, as before, for any other.
    published = AsyncMock()
    monkeypatch.setattr(events, 'publish_event', published)
    private, ordinary = call(env.service, token), call(env.service)
    private.state.content_private = True
    for request in (private, ordinary):
        await events.publish_model_provider_request_failed(request, actor=None, provider='openai-compatible', base_url='http://provider', status=400,
                                                           requested_model='digest-model', api_key='sk-123456', upstream_error=quoted)
    assert published.await_args_list[0].kwargs['data'] == {'error_type': 'upstream_error', 'status': 400, 'provider': 'openai-compatible',
                                                           'base_url': 'http://provider', 'requested_model': 'digest-model', 'api_key_suffix': '...3456'}
    assert 'CONVERSATION-TEXT' in published.await_args_list[1].kwargs['data']['upstream_message']
    lines = [record.getMessage() for record in caplog.records if record.name == 'open_webui.events']
    assert len(lines) == 2 and 'CONVERSATION-TEXT' not in lines[0] and 'CONVERSATION-TEXT' in lines[1] and 'HTTP 400 (upstream_error)' in lines[0]
    assert events.upstream_text(private, 'CONVERSATION-TEXT') == '(withheld)' and events.upstream_text(ordinary, 'x') == 'x'
    assert 'upstream_text(request, error_body[:1000])' in Path(provider.__file__).read_text()  # the one log line of that route with a provider's text

    # An event function gets the app and nothing of a task's request: not its body, not its token.
    from open_webui.models.functions import Functions
    from open_webui.utils import plugin

    got = []

    async def handler(event, __request__):
        got.append(__request__)

    monkeypatch.setattr(events, 'ENABLE_FUNCTIONS', True)
    monkeypatch.setattr(Functions, 'get_functions_by_type', AsyncMock(return_value=[SimpleNamespace(id='f', type='event')]))
    monkeypatch.setattr(plugin, 'get_function_module_from_cache', AsyncMock(return_value=(SimpleNamespace(event=handler), None, None)))
    event = events.build_event(None, events.EVENTS.MEMORY_UPDATED, subject_id='u1', subject_type='user', data={})
    for request in (private, ordinary):
        await events.dispatch_event_functions(request, event)
    detached, same = got
    assert same is ordinary and detached is not private and detached.app is private.app
    assert dict(detached.headers) == {} and not hasattr(detached.state, 'content_private') and private.headers[dreaming.TASK_HEADER] == token
    with pytest.raises(RuntimeError):
        await detached.body()
    quoting = [record.name for record in caplog.records if not record.name.startswith('aiosqlite') and 'CONVERSATION-TEXT' in record.getMessage()]
    assert quoting == ['open_webui.events']  # the ordinary request's log line above, and nothing else

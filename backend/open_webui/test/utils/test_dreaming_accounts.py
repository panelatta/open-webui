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
from open_webui.routers import memories
from open_webui.utils import chat as chat_utils
from open_webui.utils.memory_system import dream, dreaming
from open_webui.utils.memory_system.settings import DREAM_DEFAULTS, DREAM_KEYS, system_config_updates

CONFIG = {**DREAM_DEFAULTS, 'dream_model': 'fold-model', 'dream_digest_model': 'digest-model',
          'dream_fallback_model': 'fallback-model', 'schedule_user_max_calls': 3}
MODELS = {name: {'id': name} for name in ('fold-model', 'digest-model', 'fallback-model', 'other-model')}
SECRETS = {'WEBUI_SECRET_KEY': 'signing-key', 'OPENAI_API_KEY': 'provider-key', 'GOOGLE_CLIENT_SECRET': 'oauth',
           'OWUI_API_KEY': 'must-not-be-inherited', 'DATABASE_URL': 'sqlite:///x'}
DATE = '2026-12-20'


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
    maker = async_sessionmaker(engine, expire_on_commit=False)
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
                          path=path, root=tmp_path / 'state', tmp=tmp_path)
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
    return dreaming.Task(user_id, ('model', 'update'), budgets={'digest': digest, 'fold': fold},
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
    monkeypatch.setattr(chat_utils, 'generate_chat_completion', upstream)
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

    assert await memories.dream_task_completion(call(service, token), completion()) == upstream.return_value
    args = upstream.await_args
    assert args.kwargs['user'].id == 'u1' and args.kwargs['bypass_filter'] is True and args.kwargs['bypass_system_prompt'] is True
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
        memories.DreamTaskMemoriesForm(operations=[], user_id='admin')
    with pytest.raises(ValidationError):
        memories.DreamTaskMemoriesForm(operations=[], source='tool')


@pytest.mark.anyio
async def test_losing_eligibility_ends_the_task(env, monkeypatch):
    service = env.service
    upstream = AsyncMock(return_value={})
    monkeypatch.setattr(chat_utils, 'generate_chat_completion', upstream)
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
    await refused(memories.dream_task_update_memories(call(service, token), memories.DreamTaskMemoriesForm(operations=[])))


@pytest.fixture
def vectors(monkeypatch):
    client = MagicMock(upsert=AsyncMock(), delete=AsyncMock(), delete_collection=AsyncMock())
    monkeypatch.setattr(memories, 'ASYNC_VECTOR_DB_CLIENT', client)
    monkeypatch.setattr(memories, 'embed_memory_content',
                        AsyncMock(side_effect=lambda request, content, user: [[0.5]] * len(content) if isinstance(content, list) else [0.5]))
    monkeypatch.setattr(memories, 'publish_event', AsyncMock())
    return client


@pytest.mark.anyio
async def test_memories_are_written_to_the_bound_account_only(env, vectors):
    service = env.service
    token = service.issue(profile_task('u1'))
    form = memories.DreamTaskMemoriesForm(operations=[{'action': 'add', 'type': 'context', 'path': 'profile/01-基本情况', 'content': 'u1 profile'}])
    result = await memories.dream_task_update_memories(call(service, token), form)
    assert [item['status'] for item in result] == ['created']
    rows = await env.rows('u1')
    assert [(row.content, row.path, row.meta['created_by']) for row in rows] == [('u1 profile', 'profile/01-基本情况', 'dreaming')]
    for other in ('admin', 'u2', 'boss'):
        assert await env.rows(other) == []
    assert vectors.upsert.await_args.kwargs['collection_name'] == 'user-memory-u1'
    assert memories.embed_memory_content.await_args.args[2].id == 'u1'

    # Another account's row cannot be replaced or removed through this task: ids are looked up per account.
    await env.add(Memory(id='theirs', user_id='u2', type='context', path='profile/01-x', content='u2 profile', created_at=1, updated_at=1))
    for operation in ({'action': 'remove', 'id': 'theirs'}, {'action': 'replace', 'id': 'theirs', 'content': 'taken'}):
        try:
            await memories.dream_task_update_memories(call(service, token), memories.DreamTaskMemoriesForm(operations=[operation]))
        except HTTPException as error:
            assert error.status_code == 404
    assert [row.content for row in await env.rows('u2')] == ['u2 profile']

    # A profile task cannot rebuild an index, a rollback task can do nothing else.
    await refused(memories.dream_task_reset_memories(call(service, token)))
    rollback = service.issue(dreaming.Task('off', ('reset',), rollback=True))
    await refused(memories.dream_task_update_memories(call(service, rollback), form))
    await refused(memories.dream_task_completion(call(service, rollback), completion()))
    assert await memories.dream_task_reset_memories(call(service, rollback)) is True
    assert vectors.delete_collection.await_args.args == ('user-memory-off',)
    assert await env.rows('off') == []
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

    monkeypatch.setattr(chat_utils, 'generate_chat_completion', AsyncMock(return_value=StreamingResponse(body(), media_type='text/event-stream')))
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
        assert task.revoked and task.actions == {'model', 'update'} and not task.rollback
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


def archive(root, user_id, name='profile-global-20261220-050000-000001.json'):
    (root / 'archive').mkdir(parents=True, exist_ok=True)
    (root / 'archive' / name).write_text(json.dumps({'kind': 'profile', 'scope': 'global', 'user_id': user_id,
                                                      'archived_at': 1, 'rows': [], 'created_ids': [], 'chat_ids': []}))
    return name


@pytest.mark.anyio
async def test_admin_rolls_back_another_account(env, monkeypatch):
    service, seen, issued = env.service, [], []
    dump = 'import json, os; json.dump(dict(os.environ), open(os.environ["OWUI_DB"] + ".env", "w")); print("restored 0 rows")'
    children(monkeypatch, {'u1': dump, 'admin': dump}, seen)
    issue = service.issue
    monkeypatch.setattr(service, 'issue', lambda task: issued.append(task) or issue(task))
    name = archive(env.root, 'u1')

    assert [item['name'] for item in service.artifacts('u1', 'archive')] == [name]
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
    assert seen == [('u1', 'rollback', 'global', {'name': name})]
    (task,) = issued
    assert (task.user_id, task.actions, task.rollback, task.budgets, task.models, task.revoked) == ('u1', {'reset'}, True, {}, {}, True)
    child = json.loads(Path(str(env.path) + '.env').read_text())
    assert service.task_for(child[dreaming.TASK_ENV]) is None and service.tasks == {}
    last = json.loads((env.root / 'last.json').read_text())
    assert (last['user_id'], last['account'], last['exit_code'], last['lines']) == ('admin', 'u1', 0, ['restored 0 rows'])

    # The admin's own rollback is what it was: no task, the API-key path.
    own = archive(env.root, 'admin', 'profile-global-20261220-050000-000002.json')
    await service.start('admin', [('rollback', None, {'name': own})], CONFIG)
    await asyncio.wait_for(service.task, 30)
    assert dreaming.TASK_ENV not in json.loads(Path(str(env.path) + '.env').read_text()) and len(issued) == 1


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
        self.calls, self.updates, self.resets, self.refuse = [], [], 0, False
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
                    assert set(body) == {'operations'}
                    outer.updates.append(body['operations'])
                    created = [{'status': 'created', 'memory': {'id': f'new-{index}'}} for index, op in enumerate(body['operations']) if op['action'] == 'add']
                    return self.send(200, json.dumps(created).encode())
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
    cli.run(server, '--archive', str(state / 'a.json'), '--yes', command='rollback')
    with sqlite3.connect(cli.path) as db:
        assert sorted(db.execute('select id, user_id, content from memory')) == [('kept', 'admin', 'admin profile'), ('old', 'member', 'before')]
    assert server.resets == 1 and server.calls == [] and server.updates == []

    server.refuse = True  # the index could not be rebuilt: the run fails loudly
    with pytest.raises(dream.TaskRefused):
        cli.run(server, '--archive', str(state / 'a.json'), '--yes', command='rollback')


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

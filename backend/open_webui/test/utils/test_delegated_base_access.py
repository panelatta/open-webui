"""A preset an admin vouches for is usable by those it is shared with; nothing else about access changes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from open_webui.internal import db as db_module
from open_webui.models.config import Config
from open_webui.models.models import Model
from open_webui.models.users import User
from open_webui.routers import tasks
from open_webui.utils import access_control
from open_webui.utils.memory_system import context


def info(model_id='public', base='gpt-astra', **extra):
    return SimpleNamespace(id=model_id, base_model_id=base, user_id='admin', **extra)


@pytest.fixture
async def env(monkeypatch, tmp_path):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "webui.db"}')
    async with engine.begin() as conn:
        for table in [User.__table__, Model.__table__]:
            await conn.run_sync(table.create)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(db_module, 'AsyncSessionLocal', lambda: maker())
    mapping = SimpleNamespace(value={'public': 'gpt-astra'})
    monkeypatch.setattr(Config, 'get', AsyncMock(side_effect=lambda key, default=None, db=None: mapping.value))

    async def add(*rows):
        async with maker() as session:
            for row in rows:
                session.add(row)
            await session.commit()

    def model(model_id, base, owner='admin', active=True):
        return Model(id=model_id, user_id=owner, base_model_id=base, name=model_id, params={}, meta={}, is_active=active, created_at=1, updated_at=1)

    def user(uid, role):
        return User(id=uid, name=uid, email=f'{uid}@local.example', role=role, oauth={}, created_at=1, updated_at=1, last_active_at=1)

    await add(user('admin', 'admin'), user('member', 'user'))
    yield SimpleNamespace(add=add, model=model, user=user, mapping=mapping, maker=maker)
    await engine.dispose()


@pytest.mark.anyio
async def test_vouched_preset_on_its_bare_base(env):
    await env.add(env.model('public', 'gpt-astra'))
    assert await access_control.has_delegated_base_access(info()) is True
    assert await access_control.has_base_model_access('member', info(), user_role='user', user_group_ids=set()) is True


@pytest.mark.anyio
@pytest.mark.parametrize('case', ['unlisted', 'other-base', 'swapped-copy', 'inactive', 'stored-base-changed', 'chained-base', 'owner-not-admin', 'owner-gone', 'no-row', 'bad-config'])
async def test_anything_else_is_not_vouched_for(env, case):
    asked = info()
    if case == 'unlisted':
        await env.add(env.model('private', 'gpt-astra'))
        asked = info('private')
    elif case == 'other-base':
        await env.add(env.model('public', 'gpt-astra'))
        env.mapping.value = {'public': 'gpt-sol'}
    elif case == 'swapped-copy':  # what a fallback's base swap asks about
        await env.add(env.model('public', 'gpt-astra'))
        asked = info(base='claude-opus')
    elif case == 'inactive':
        await env.add(env.model('public', 'gpt-astra', active=False))
    elif case == 'stored-base-changed':
        await env.add(env.model('public', 'claude-opus'))
    elif case == 'chained-base':
        await env.add(env.model('public', 'gpt-astra'), env.model('gpt-astra', 'something-else'))
    elif case == 'owner-not-admin':
        await env.add(env.model('public', 'gpt-astra', owner='member'))
    elif case == 'owner-gone':
        await env.add(env.model('public', 'gpt-astra', owner='deleted'))
    elif case == 'bad-config':
        await env.add(env.model('public', 'gpt-astra'))
        env.mapping.value = ['public']
    assert await access_control.has_delegated_base_access(asked) is False
    assert await access_control.has_base_model_access('member', asked, user_role='user', user_group_ids=set()) is False


@pytest.mark.anyio
async def test_a_database_error_denies(env, monkeypatch):
    await env.add(env.model('public', 'gpt-astra'))
    monkeypatch.setattr(Config, 'get', AsyncMock(side_effect=RuntimeError('database is locked')))
    assert await access_control.has_delegated_base_access(info()) is False


@pytest.mark.anyio
async def test_title_task_may_use_only_the_vouched_base_of_a_preset_the_user_may_use(env, monkeypatch):
    await env.add(env.model('public', 'gpt-astra'), env.model('private', 'gpt-astra'))
    member = SimpleNamespace(id='member', role='user')
    models = {
        'public': {'id': 'public', 'info': {'base_model_id': 'gpt-astra'}},
        'private': {'id': 'private', 'info': {'base_model_id': 'gpt-astra'}},
        'gpt-astra': {'id': 'gpt-astra', 'owned_by': 'openai'},
        'gpt-sol': {'id': 'gpt-sol', 'owned_by': 'openai'},
        'router': {'id': 'router', 'owned_by': 'router'},
    }
    allowed = AsyncMock()
    monkeypatch.setattr(tasks, 'check_model_access', allowed)
    stored = {'public': info(), 'private': info('private')}
    monkeypatch.setattr(tasks.Models, 'get_model_by_id', AsyncMock(side_effect=lambda model_id: stored.get(model_id)))

    assert await tasks.title_runs_on_delegated_base(member, 'public', 'gpt-astra', models) is True
    # A filter sent the request elsewhere, the preset itself runs it, or the preset is not vouched for.
    assert await tasks.title_runs_on_delegated_base(member, 'public', 'gpt-sol', models) is False
    assert await tasks.title_runs_on_delegated_base(member, 'public', 'public', models) is False
    assert await tasks.title_runs_on_delegated_base(member, 'private', 'gpt-astra', models) is False
    assert await tasks.title_runs_on_delegated_base(SimpleNamespace(id='admin', role='admin'), 'public', 'gpt-astra', models) is False
    # The user may not use the preset at all.
    allowed.side_effect = Exception('Model not found')
    assert await tasks.title_runs_on_delegated_base(member, 'public', 'gpt-astra', models) is False


ADMIN, MEMBER = SimpleNamespace(role='admin'), SimpleNamespace(role='user')


@pytest.mark.parametrize(
    'stored, admin_gets, member_gets',
    [
        ('- style\n- characters', '- style\n- characters', '- style\n- characters'),
        ('- style\n<!-- admin-only -->\n- characters', '- style\n- characters', '- style'),
        ('<!-- admin-only -->\n- characters', '- characters', ''),
        ('- style\n<!-- admin-only -->', '- style\n', '- style'),
        ('', '', ''),
        (None, '', ''),
    ],
)
def test_guidance_below_the_marker_reaches_admins_only(stored, admin_gets, member_gets):
    assert context.guidance_for(ADMIN, stored) == admin_gets
    assert context.guidance_for(MEMBER, stored) == member_gets
    assert context.guidance_for(SimpleNamespace(role='pending'), stored) == member_gets
    # Accounts with settings but no guidance of their own are on the same rule.
    assert context.guidance_for(SimpleNamespace(role='admin', settings={'ui': {'memory': True}}), stored) == admin_gets
    assert context.guidance_for(SimpleNamespace(role='user', settings={'ui': {'memoryGuidance': ' '}}), stored) == member_gets

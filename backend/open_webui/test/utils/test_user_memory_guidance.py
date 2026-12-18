"""Each account's own memory guidance: what is stored, and whose model receives which text."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from open_webui.internal import db as db_module
from open_webui.models.users import User, UserModel, Users, UserSettings
from open_webui.routers import users as users_router
from open_webui.utils.memory_system import context
from open_webui.utils.memory_system.settings import GUIDANCE_CHAR_LIMIT, USER_GUIDANCE_KEY, user_guidance_update

INSTANCE = '- style\n<!-- admin-only -->\n- characters'
OWN = '- my own rule\n- another one'
LONG = '字' * (GUIDANCE_CHAR_LIMIT + 5)


def person(role, settings):
    return SimpleNamespace(role=role, settings=settings)


def as_model(ui):
    return UserSettings(ui=ui)


@pytest.mark.parametrize('role, default', [('admin', '- style\n- characters'), ('user', '- style'), ('pending', '- style')])
@pytest.mark.parametrize(
    'settings, own',
    [
        # Guidance of their own: the stored text, whatever shape the settings arrive in.
        (as_model({USER_GUIDANCE_KEY: OWN}), OWN),
        ({'ui': {USER_GUIDANCE_KEY: OWN}}, OWN),
        (SimpleNamespace(ui={USER_GUIDANCE_KEY: OWN}), OWN),
        # Stored text is not rewritten: outer whitespace and a marker line of their own stay as written.
        ({'ui': {USER_GUIDANCE_KEY: '  padded \n'}}, '  padded \n'),
        ({'ui': {USER_GUIDANCE_KEY: 'a\n<!-- admin-only -->\nb'}}, 'a\n<!-- admin-only -->\nb'),
        # A text longer than the limit, written past the endpoint, is cut and never fails the turn.
        ({'ui': {USER_GUIDANCE_KEY: LONG}}, LONG[:GUIDANCE_CHAR_LIMIT]),
        # None of their own: the instance text, with its marker rule.
        (None, None),
        ({}, None),
        (as_model({}), None),
        (as_model(None), None),
        ({'ui': None}, None),
        ({'ui': 'not a dict'}, None),
        ({'ui': [USER_GUIDANCE_KEY]}, None),
        ('not settings', None),
        ({'ui': {'memory': True}}, None),
        ({'ui': {USER_GUIDANCE_KEY: ''}}, None),
        ({'ui': {USER_GUIDANCE_KEY: ' \n\t '}}, None),
        ({'ui': {USER_GUIDANCE_KEY: None}}, None),
        ({'ui': {USER_GUIDANCE_KEY: 7}}, None),
        ({'ui': {USER_GUIDANCE_KEY: ['- style']}}, None),
        ({'ui': {USER_GUIDANCE_KEY: {'text': '- style'}}}, None),
        # Only settings.ui counts, not a key of the same name elsewhere.
        ({USER_GUIDANCE_KEY: OWN, 'ui': {}}, None),
    ],
)
def test_own_guidance_replaces_the_instance_text(role, default, settings, own):
    expected = default if own is None else own
    assert context.guidance_for(person(role, settings), INSTANCE) == expected


@pytest.mark.parametrize('role', ['admin', 'user'])
def test_own_guidance_does_not_depend_on_the_instance_text(role):
    user = person(role, {'ui': {USER_GUIDANCE_KEY: OWN}})
    for instance in ('', None, '- style', INSTANCE, '<!-- admin-only -->\n- characters'):
        assert context.guidance_for(user, instance) == OWN


def test_accounts_without_their_own_guidance_and_no_marker_get_the_instance_text_unchanged():
    for user in (person('admin', None), person('user', as_model({'memory': True})), SimpleNamespace(role='user'), None):
        assert context.guidance_for(user, '- style\n- characters') == '- style\n- characters'
        assert context.guidance_for(user, '') == ''
        assert context.guidance_for(user, None) == ''


def test_what_the_endpoint_stores():
    assert user_guidance_update(None) is None
    assert user_guidance_update(OWN) == OWN
    assert user_guidance_update('  padded \n') == '  padded \n'
    assert user_guidance_update('') is None
    assert user_guidance_update(' \n\t ') is None
    assert user_guidance_update(LONG[:GUIDANCE_CHAR_LIMIT]) == LONG[:GUIDANCE_CHAR_LIMIT]
    for value in (LONG, LONG[: GUIDANCE_CHAR_LIMIT + 1], 7, True, 1.5, ['- style'], {'text': '- style'}):
        with pytest.raises(ValueError):
            user_guidance_update(value)


@pytest.fixture
async def accounts(monkeypatch, tmp_path):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "webui.db"}')
    async with engine.begin() as conn:
        await conn.run_sync(User.__table__.create)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(db_module, 'AsyncSessionLocal', lambda: maker())
    monkeypatch.setattr(users_router.Config, 'get', AsyncMock(return_value={}))
    monkeypatch.setattr(users_router, 'has_permission', AsyncMock(return_value=True))
    monkeypatch.setattr(users_router, 'publish_event', AsyncMock())
    async with maker() as session:
        for uid, role in (('admin', 'admin'), ('member', 'user'), ('other', 'user')):
            session.add(User(id=uid, name=uid, email=f'{uid}@local.example', role=role, oauth={}, created_at=1, updated_at=1, last_active_at=1))
        await session.commit()

    async def save(uid, ui):
        return await users_router.update_user_settings_by_session_user(
            SimpleNamespace(), UserSettings(ui=ui), await Users.get_user_by_id(uid), None
        )

    async def stored(uid):
        return ((await Users.get_user_by_id(uid)).settings or UserSettings()).ui or {}

    yield SimpleNamespace(save=save, stored=stored)
    await engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize('uid', ['admin', 'member'])
async def test_endpoint_keeps_the_text_as_written_and_null_or_blank_clears_it(accounts, uid):
    saved = await accounts.save(uid, {'memory': True, USER_GUIDANCE_KEY: OWN})
    assert saved.ui == {'memory': True, USER_GUIDANCE_KEY: OWN}
    # Another setting saved later leaves it alone.
    await accounts.save(uid, {'models': ['m']})
    assert (await accounts.stored(uid))[USER_GUIDANCE_KEY] == OWN

    for clearing in (None, '', '  \n '):
        await accounts.save(uid, {USER_GUIDANCE_KEY: OWN})
        await accounts.save(uid, {USER_GUIDANCE_KEY: clearing})
        assert await accounts.stored(uid) == {'memory': True, 'models': ['m']}

    exact = '字' * GUIDANCE_CHAR_LIMIT
    await accounts.save(uid, {USER_GUIDANCE_KEY: exact})
    assert (await accounts.stored(uid))[USER_GUIDANCE_KEY] == exact


@pytest.mark.anyio
@pytest.mark.parametrize('bad', [LONG, '字' * (GUIDANCE_CHAR_LIMIT + 1), 7, True, 1.5, ['- style'], {'text': '- style'}])
async def test_endpoint_refuses_other_shapes_and_changes_nothing(accounts, bad):
    await accounts.save('member', {USER_GUIDANCE_KEY: OWN})
    with pytest.raises(HTTPException) as refused:
        await accounts.save('member', {'memory': False, USER_GUIDANCE_KEY: bad})
    assert refused.value.status_code == 400 and 'guidance' in refused.value.detail.lower()
    assert await accounts.stored('member') == {USER_GUIDANCE_KEY: OWN}


@pytest.mark.anyio
async def test_each_account_reads_its_own_guidance_only(accounts):
    await accounts.save('member', {USER_GUIDANCE_KEY: OWN})
    await accounts.save('admin', {USER_GUIDANCE_KEY: '- characters of mine'})

    member, other, admin = [await Users.get_user_by_id(uid) for uid in ('member', 'other', 'admin')]
    assert context.guidance_for(member, INSTANCE) == OWN
    assert context.guidance_for(other, INSTANCE) == '- style'
    assert context.guidance_for(admin, INSTANCE) == '- characters of mine'
    # Tools, subagents and timers rebuild the user from the dumped model; the guidance travels with it.
    assert context.guidance_for(UserModel(**member.model_dump()), INSTANCE) == OWN

    await accounts.save('admin', {USER_GUIDANCE_KEY: None})
    assert context.guidance_for(await Users.get_user_by_id('admin'), INSTANCE) == '- style\n- characters'
    assert context.guidance_for(await Users.get_user_by_id('member'), INSTANCE) == OWN

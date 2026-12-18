"""Optional authenticator for ordinary users: who must verify, which sessions stay valid, and self-service."""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pyotp
import pytest
from fastapi import HTTPException
from sqlalchemy import update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from open_webui.internal import db as db_module
from open_webui.models import security
from open_webui.models.auths import Auth, MfaData, MfaResetTicket
from open_webui.models.security import RevokedSession, SessionLineage
from open_webui.models.users import User
from open_webui.utils import auth as auth_utils
from open_webui.utils import mfa

Config = mfa.MfaConfigForm
ON = Config(ENABLE_MFA=True)
OPTIONAL = Config(ENABLE_MFA=True, MFA_OPTIONAL_FOR_USERS=True)
ENROLLED = MfaData(secret='encrypted')
RESET = MfaData(reset_required=True)


@pytest.mark.parametrize(
    'config, method, role, state, required',
    [
        (Config(), 'password', 'user', None, False),
        (Config(MFA_OPTIONAL_FOR_USERS=True), 'password', 'admin', ENROLLED, False),  # MFA itself is off
        (ON, 'password', 'user', None, True),
        (ON, 'password', 'admin', None, True),
        (OPTIONAL, 'password', 'user', None, False),
        (OPTIONAL, 'password', 'user', MfaData(), False),
        (OPTIONAL, 'password', 'user', ENROLLED, True),
        (OPTIONAL, 'password', 'user', RESET, True),
        (OPTIONAL, 'password', 'admin', None, True),
        (OPTIONAL, 'password', 'admin', ENROLLED, True),
        (OPTIONAL, 'password', 'pending', None, True),
        (OPTIONAL, 'password', None, None, True),
        (OPTIONAL, 'ldap', 'user', None, False),
        (Config(ENABLE_MFA=True, MFA_ALLOW_OAUTH_BYPASS=True), 'oauth', 'admin', ENROLLED, False),
        (Config(ENABLE_MFA=True, MFA_OPTIONAL_FOR_USERS=True), 'oauth', 'user', ENROLLED, True),
    ],
)
def test_who_must_verify(config, method, role, state, required):
    assert mfa.mfa_required_for(method, config, role, state) is required


@pytest.mark.parametrize(
    'config, role, state, allowed',
    [
        (OPTIONAL, 'user', None, True),
        (OPTIONAL, 'user', ENROLLED, True),
        (OPTIONAL, 'user', RESET, False),
        (OPTIONAL, 'admin', ENROLLED, False),
        (OPTIONAL, 'pending', None, False),
        (ON, 'user', ENROLLED, False),
        (Config(MFA_OPTIONAL_FOR_USERS=True), 'user', None, False),
    ],
)
def test_who_may_manage_their_own(config, role, state, allowed):
    assert mfa.may_self_manage(config, role, state) is allowed


@pytest.fixture
async def env(monkeypatch, tmp_path):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "webui.db"}')
    async with engine.begin() as conn:
        for table in [User.__table__, Auth.__table__, RevokedSession.__table__, SessionLineage.__table__]:
            await conn.run_sync(table.create)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(db_module, 'AsyncSessionLocal', lambda: maker())
    config = SimpleNamespace(value=OPTIONAL)
    monkeypatch.setattr(mfa, 'get_mfa_config', AsyncMock(side_effect=lambda: config.value))
    monkeypatch.setattr(mfa, 'record_mfa_event', AsyncMock())
    async with maker() as session:
        for uid, role in [('user', 'user'), ('admin', 'admin'), ('pending', 'pending')]:
            session.add(User(id=uid, name=uid, email=f'{uid}@local.example', role=role, oauth={}, created_at=1, updated_at=1, last_active_at=1))
            session.add(Auth(id=uid, email=f'{uid}@local.example', password='x', active=True, session_stamp=f'stamp-{uid}'))
        await session.commit()

    async def set_mfa(uid, state):
        async with maker() as session:
            await session.execute(update(Auth).where(Auth.id == uid).values(mfa=state.model_dump(mode='json') if state else None))
            await session.commit()

    async def set_role(uid, role):
        async with maker() as session:
            await session.execute(update(User).where(User.id == uid).values(role=role))
            await session.commit()

    yield SimpleNamespace(config=config, set_mfa=set_mfa, set_role=set_role)
    await engine.dispose()


def claims(uid='user', *, verified=False, method='password', age=0, **extra):
    data = {
        'id': uid,
        'typ': 'session',
        'auth_method': method,
        'auth_time': int(time.time()) - age,
        'session_stamp': f'stamp-{uid}',
        'mfa_verified': verified,
        **extra,
    }
    return {key: value for key, value in data.items() if value is not None}


async def enroll(uid='user'):
    """Voluntary setup from a signed-in session, through the ordinary enrollment steps."""
    challenge = await mfa.start_optional_enrollment(uid, claims(uid))
    assert challenge['next_step'] == 'enroll'
    token = challenge['challenge_token']
    secret = (await mfa.start_mfa_enrollment(token))['manual_key']
    return token, secret


@pytest.mark.anyio
async def test_session_without_authenticator_is_valid_only_for_an_ordinary_user_under_the_optional_policy(env):
    assert await auth_utils.is_valid_token(claims('user')) is True
    assert await auth_utils.is_valid_token(claims('admin')) is False
    assert await auth_utils.is_valid_token(claims('pending')) is False
    # A token that does not state how and when it was issued is not taken for an opted-out session.
    assert await auth_utils.is_valid_token(claims('user', verified=None)) is False
    assert await auth_utils.is_valid_token(claims('user', auth_time=None)) is False
    assert await auth_utils.is_valid_token(claims('user', method=None)) is False
    assert await auth_utils.is_valid_token(claims('user', verified=True)) is False
    assert await auth_utils.is_valid_token(claims('user', session_stamp='other')) is False

    env.config.value = ON
    assert await auth_utils.is_valid_token(claims('user')) is False


@pytest.mark.anyio
async def test_account_with_authenticator_or_reset_in_progress_is_held_to_it(env):
    await env.set_mfa('user', ENROLLED)
    assert await auth_utils.is_valid_token(claims('user')) is False
    assert await auth_utils.is_valid_token(claims('user', verified=True)) is True
    await env.set_mfa('user', RESET)
    assert await auth_utils.is_valid_token(claims('user')) is False
    assert await auth_utils.is_valid_token(claims('user', verified=True)) is False


@pytest.mark.anyio
async def test_promotion_ends_a_session_issued_without_authenticator(env):
    token = claims('user')
    assert await auth_utils.is_valid_token(token) is True
    await env.set_role('user', 'admin')
    assert await auth_utils.is_valid_token(token) is False


@pytest.mark.anyio
async def test_sign_in_asks_for_a_code_only_when_the_account_must_verify(env, monkeypatch):
    started = AsyncMock(return_value={'next_step': 'verify'})
    issued = AsyncMock(return_value={'token': 't'})
    monkeypatch.setattr(mfa, 'start_mfa_login', started)
    monkeypatch.setattr(auth_utils, 'create_session_response', issued)

    async def sign_in(uid, role):
        return await auth_utils.create_signin_response(None, SimpleNamespace(id=uid, role=role))

    assert await sign_in('user', 'user') == {'token': 't'}
    assert await sign_in('admin', 'admin') == {'next_step': 'verify'}
    assert await sign_in('pending', 'pending') == {'next_step': 'pending'}
    await env.set_mfa('user', ENROLLED)
    assert await sign_in('user', 'user') == {'next_step': 'verify'}
    env.config.value = ON
    await env.set_mfa('user', None)
    assert await sign_in('user', 'user') == {'next_step': 'verify'}


@pytest.mark.anyio
async def test_a_session_is_not_issued_unverified_to_an_account_that_must_verify(env, monkeypatch):
    monkeypatch.setattr(auth_utils, 'Config', SimpleNamespace(get=AsyncMock(return_value='24h')))
    request = SimpleNamespace(state=SimpleNamespace())
    for uid, role in [('admin', 'admin')]:
        with pytest.raises(HTTPException) as error:
            await auth_utils.create_session_response(
                request, SimpleNamespace(id=uid, role=role), auth=await mfa.get_auth(uid)
            )
        assert error.value.status_code == 401
    await env.set_mfa('user', ENROLLED)
    with pytest.raises(HTTPException) as error:
        await auth_utils.create_session_response(
            request, SimpleNamespace(id='user', role='user'), auth=await mfa.get_auth('user')
        )
    assert error.value.status_code == 401


@pytest.mark.anyio
async def test_voluntary_setup_signs_out_every_device_and_sign_in_then_needs_a_code(env):
    old_session = claims('user')
    token, secret = await enroll()
    code = pyotp.TOTP(secret).now()
    user, auth, challenge, recovery = await mfa.confirm_mfa_enrollment(token, code)
    assert challenge.type == 'optin' and len(recovery) == 10
    assert auth.mfa.secret and auth.session_stamp != 'stamp-user'
    assert auth.mfa.manage_challenge is None
    assert await auth_utils.is_valid_token(old_session) is False
    # A fresh password session without a code is not valid either.
    assert await auth_utils.is_valid_token(claims('user', session_stamp=auth.session_stamp)) is False
    assert await auth_utils.is_valid_token(claims('user', session_stamp=auth.session_stamp, verified=True)) is True
    assert mfa.mfa_required_for('password', env.config.value, 'user', auth.mfa) is True


@pytest.mark.anyio
@pytest.mark.parametrize('case', ['admin', 'pending', 'policy-off', 'mfa-off', 'reset', 'reset-ticket', 'enrolled', 'stale', 'stamp'])
async def test_voluntary_setup_is_refused(env, case):
    uid, session = 'user', None
    if case in ('admin', 'pending'):
        uid = case
    elif case == 'policy-off':
        env.config.value = ON
    elif case == 'mfa-off':
        env.config.value = Config(MFA_OPTIONAL_FOR_USERS=True)
    elif case == 'reset':
        await env.set_mfa('user', RESET)
    elif case == 'reset-ticket':
        await env.set_mfa('user', MfaData(reset_ticket=MfaResetTicket(token_hash='h', expires_at=int(time.time()) + 60)))
    elif case == 'enrolled':
        await env.set_mfa('user', ENROLLED)
    elif case == 'stale':
        session = claims('user', age=mfa.CHALLENGE_SECONDS + 5)
    elif case == 'stamp':
        session = claims('user', session_stamp='other')
    with pytest.raises(HTTPException) as error:
        await mfa.start_optional_enrollment(uid, session or claims(uid))
    assert error.value.status_code == {'enrolled': 409, 'stamp': 401}.get(case, 403)
    assert (await mfa.get_auth(uid)).mfa is None or (await mfa.get_auth(uid)).mfa.manage_challenge is None


@pytest.mark.anyio
@pytest.mark.parametrize('change', ['promoted', 'policy-off', 'reset'])
async def test_a_started_setup_stops_when_it_is_no_longer_allowed(env, change):
    token, secret = await enroll()
    if change == 'promoted':
        await env.set_role('user', 'admin')
    elif change == 'policy-off':
        env.config.value = ON
    else:
        state = (await mfa.get_auth('user')).mfa
        await env.set_mfa('user', state.model_copy(update={'reset_required': True}))
    with pytest.raises(HTTPException) as error:
        await mfa.confirm_mfa_enrollment(token, pyotp.TOTP(secret).now())
    assert error.value.status_code == 403
    assert not (await mfa.get_auth('user')).mfa.secret


@pytest.mark.anyio
async def test_setup_challenge_cannot_be_used_as_a_sign_in(env):
    token, _ = await enroll()
    with pytest.raises(HTTPException) as error:
        await mfa.verify_mfa_challenge(token, '000000', False)
    assert error.value.status_code == 401


async def enrolled_user():
    token, secret = await enroll()
    _, auth, _, recovery = await mfa.confirm_mfa_enrollment(token, pyotp.TOTP(secret).now())
    return auth, secret, recovery


def next_code(secret):
    """A code of the following time step: the step used for setup cannot be used twice."""
    return pyotp.TOTP(secret).at(int(time.time()) + 30)


@pytest.mark.anyio
async def test_turning_it_off_needs_a_current_code_and_signs_out_every_device(env):
    auth, secret, _ = await enrolled_user()
    session = claims('user', verified=True, session_stamp=auth.session_stamp)
    assert await auth_utils.is_valid_token(session) is True

    with pytest.raises(HTTPException) as error:
        await mfa.disable_mfa('user', session, '000000', False)
    assert error.value.status_code == 401
    assert (await mfa.get_auth('user')).mfa.secret

    await mfa.disable_mfa('user', session, next_code(secret), False)
    after = await mfa.get_auth('user')
    assert after.mfa.secret is None and after.mfa.recovery_hashes == [] and after.session_stamp != auth.session_stamp
    assert after.mfa.limits  # the attempt counters are kept
    assert await auth_utils.is_valid_token(session) is False
    assert await auth_utils.is_valid_token(claims('user', session_stamp=after.session_stamp)) is True


@pytest.mark.anyio
async def test_a_recovery_code_turns_it_off_too(env):
    auth, _, recovery = await enrolled_user()
    await mfa.disable_mfa('user', claims('user', verified=True, session_stamp=auth.session_stamp), recovery[0], True)
    assert (await mfa.get_auth('user')).mfa.secret is None


@pytest.mark.anyio
@pytest.mark.parametrize('case', ['admin', 'policy-off', 'reset', 'none', 'stale', 'promoted'])
async def test_turning_it_off_is_refused(env, case):
    auth, secret, _ = await enrolled_user()
    uid, session, code = 'user', claims('user', verified=True, session_stamp=auth.session_stamp), next_code(secret)
    if case == 'admin':
        uid = 'admin'
        await env.set_mfa('admin', (await mfa.get_auth('user')).mfa)
        session = claims('admin', verified=True)
    elif case == 'policy-off':
        env.config.value = ON
    elif case == 'reset':
        await env.set_mfa('user', auth.mfa.model_copy(update={'secret': None, 'reset_required': True}))
    elif case == 'none':
        await env.set_mfa('user', MfaData())
    elif case == 'stale':
        session = {**session, 'auth_time': int(time.time()) - mfa.CHALLENGE_SECONDS - 5}
    elif case == 'promoted':
        await env.set_role('user', 'admin')
    with pytest.raises(HTTPException) as error:
        await mfa.disable_mfa(uid, session, code, False)
    assert error.value.status_code == (409 if case == 'none' else 403)
    if case in ('admin', 'policy-off', 'stale', 'promoted'):
        assert (await mfa.get_auth(uid)).mfa.secret


@pytest.mark.anyio
async def test_switching_the_optional_policy_off_concerns_only_ordinary_accounts_without_an_authenticator(env):
    from open_webui.internal.db import get_async_db

    await env.set_mfa('admin', ENROLLED)
    async with get_async_db() as db:
        assert await mfa.accounts_without_factor(db) == ['user']
    await env.set_mfa('user', MfaData(limits={}))
    async with get_async_db() as db:
        assert await mfa.accounts_without_factor(db) == ['user']
    for state in (ENROLLED, RESET):
        await env.set_mfa('user', state)
        async with get_async_db() as db:
            assert await mfa.accounts_without_factor(db) == []


def test_a_policy_key_without_a_stored_value_reads_as_its_default():
    assert mfa.mfa_config_from_values({'auth.mfa.enable': True, 'auth.mfa.optional_for_users': None}) == ON
    assert mfa.mfa_config_from_values({'auth.mfa.enable': True, 'auth.mfa.optional_for_users': True}) == OPTIONAL
    assert 'auth.mfa.optional_for_users' in mfa.MFA_CONFIG_KEYS.values()

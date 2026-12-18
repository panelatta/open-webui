"""Admin orchestration for the standalone dream CLI. No model or vector clients live here."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import sys
import time
from contextlib import closing, contextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from . import dream
from .scope import model_extractor_config, model_scope
from .settings import DREAM_DEFAULTS, DREAM_KEYS, SCOPE_PATTERN

log = logging.getLogger(__name__)
NAME = re.compile(rf'(profile|consolidate)-({SCOPE_PATTERN})-[0-9]{{8}}-[0-9]{{6}}(?:-[0-9]{{6}})?\.json')

# Fork: a child process gets these variables and what a run adds, nothing else. It used to inherit the
# whole environment of the server: the signing key, provider keys, OAuth secrets.
CHILD_ENV = ('PATH', 'HOME', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_CTYPE', 'TZ', 'TMPDIR', 'LD_LIBRARY_PATH',
             'PYTHONUTF8', 'PYTHONIOENCODING', 'PYTHONDONTWRITEBYTECODE', 'NO_PROXY', 'no_proxy')
TASK_ENV, TASK_HEADER = dream.TASK_ENV, dream.TASK_HEADER
# How long a task token can live at most. A run normally ends, and its token with it, long before.
TASK_TTL = 2 * 3600
# A run on another account folds at most this many chunks of facts (one model call each) and may retry
# twice; newer facts wait for the next day. Digesting has its own budget, schedule_user_max_calls.
FOLD_CHUNKS = 2
FOLD_CALLS = FOLD_CHUNKS + 2


def child_env(**extra):
    return {**{name: os.environ[name] for name in CHILD_ENV if name in os.environ}, **extra}


class Task:
    """Fork: what one run on another account may do. The child holds the token, this process the rest.

    A task names one account, the model ids each purpose may call, how many calls each purpose may
    make, and when it ends. Nothing in it is a general identity: no session, no API key.
    """

    def __init__(self, user_id, actions, *, models=None, budgets=None, rollback=False, archive=None, ttl=TASK_TTL):
        self.user_id, self.actions, self.rollback = user_id, frozenset(actions), rollback
        # A rollback task is good for one archive, named here by the server, never by the child.
        self.archive = archive
        self.models = {purpose: frozenset(ids) - {''} for purpose, ids in (models or {}).items()}
        self.budgets = dict(budgets or {})
        self.used = dict.fromkeys(self.budgets, 0)
        self.expires_at = time.monotonic() + ttl
        self.revoked = False

    def spend(self, purpose):
        if self.used.get(purpose, 0) >= self.budgets.get(purpose, 0):
            return False
        self.used[purpose] += 1
        return True


async def eligible_user(user_id, *, rollback=False):
    """Fork: the account, if a run for it may go on right now; else None.

    Asked before a run starts and again on every call the run makes, so that deleting the account,
    setting it to pending, taking its memory permission away or its owner switching memory off stops
    the run at its next step. A rollback only needs the account to exist and be active: it puts back
    what an earlier run changed, also for someone who has switched memory off since.
    """
    from open_webui.models.config import Config
    from open_webui.models.users import Users
    from open_webui.utils.access_control import has_permission

    user = await Users.get_user_by_id(user_id)
    if not user or user.role not in ('user', 'admin'):
        return None
    config = await Config.get_many('memories.enable', 'user.permissions')
    if not config.get('memories.enable'):
        return None
    if rollback:
        return user
    if user.role != 'admin' and not await has_permission(user.id, 'features.memories', config.get('user.permissions')):
        return None
    if ((user.settings.ui or {}) if user.settings else {}).get('memory') is False:
        return None
    return user


def account_active(user, *, rollback=False):
    """Fork: the part of eligible_user that is read from the account's own row. The memory routes of
    a task look at the row again with this, inside the transaction that writes."""
    if not user or user.role not in ('user', 'admin'):
        return False
    settings = user.settings.model_dump() if hasattr(user.settings, 'model_dump') else user.settings
    return rollback or ((settings or {}).get('ui') or {}).get('memory') is not False


def direct_model(model):
    """Fork: a model of the shared list that is one provider connection and nothing more.

    A run on another account may call only these. A router picks another model, a pipe or an
    agent runs code, a pipeline is somebody's server that is also sent who the user is, a preset
    brings its own tools and parameters, and a connection an account added itself is not the
    instance's: none of them is a call whose content stays where the admin put it.
    """
    return (isinstance(model, dict) and model.get('owned_by') == 'openai' and model.get('urlIdx') is not None
            and not any(model.get(key) for key in ('pipe', 'pipeline', 'preset', 'router', 'arena', 'agent', 'owner_id'))
            and not (model.get('info') or {}).get('base_model_id'))


def account_summary(schedule):
    """Counts of the last daily run over the other accounts, for the admin page. No ids, no content."""
    users = schedule.get('users')
    if users is None:
        return None
    return {'date': schedule.get('date'), 'accounts': len(users), 'ok': sum(bool(entry.get('ok')) for entry in users),
            'chats': sum(entry.get('chats') or 0 for entry in users), 'calls': sum(entry.get('calls') or 0 for entry in users)}


async def configuration():
    from open_webui.models.config import Config

    stored = await Config.get_many(*DREAM_KEYS.values())
    return {field: stored.get(key, DREAM_DEFAULTS[field]) for field, key in DREAM_KEYS.items()}


def artifact_path(root, directory, name):
    if directory not in ('proposals', 'archive') or not NAME.fullmatch(name):
        raise ValueError('Invalid dreaming artifact name')
    folder = root / directory
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or path.resolve().parent != root.resolve() / directory:
        raise ValueError('Invalid dreaming artifact path')
    return path


def arguments(db, root, port, user_id, config, command, scope, *, memory_type='context', since_days=None,
              max_calls=None, name=None, auto_apply=False, fold_chunks=None, summary=None):
    if command not in ('plan', 'profile', 'consolidate', 'apply', 'rollback') or not re.fullmatch(SCOPE_PATTERN, scope):
        raise ValueError('Invalid dreaming command or scope')
    args = [sys.executable, '-u', dream.__file__, command, '--scope', scope, '--db', str(db),
            '--state-dir', str(root), '--user-id', user_id, '--base-url', f'http://127.0.0.1:{int(port)}']
    if command in ('apply', 'rollback'):
        directory = 'proposals' if command == 'apply' else 'archive'
        args += (['--proposal', str(artifact_path(root, directory, name)), '--reject-stale'] if command == 'apply'
                 else ['--archive', str(artifact_path(root, directory, name)), '--yes'])
        return args + (['--summary', str(summary)] if summary is not None and command == 'rollback' else [])
    if command != 'plan':
        args += ['--model', config['dream_model'], '--digest-model', config['dream_digest_model'],
                 '--fallback-model', config['dream_fallback_model'], '--profile-chars', str(config['dream_profile_chars'])]
        if config['dream_no_sensitive']:
            args.append('--no-sensitive')
        if auto_apply:
            args += ['--apply', '--reject-stale']
    if command == 'consolidate':
        if memory_type not in ('context', 'user'):
            raise ValueError('Invalid memory type')
        args += ['--type', memory_type]
    for flag, value in (('--since-days', since_days), ('--max-calls', max_calls), ('--fold-chunks', fold_chunks)):
        if value is not None:
            if type(value) is not int or value < 1:
                raise ValueError(f'Invalid {flag}')
            args += [flag, str(value)]
    if summary is not None:
        args += ['--summary', str(summary)]
    return args


def schedule_window(config, last_date, now):
    if not config['schedule_enable']:
        return False, None
    local = now.astimezone(ZoneInfo(config['schedule_timezone']))
    hour, minute = map(int, config['schedule_time'].split(':'))
    target = local.replace(hour=hour, minute=minute, second=0, microsecond=0, fold=0)
    today = local.date().isoformat()
    due = (not last_date or last_date < today) and (local >= target or now.timestamp() >= target.timestamp())
    if last_date and last_date >= today:
        target += timedelta(days=1)
    return due, (now if due else target).timestamp()


def proposal_summary(name, data, source, detail=False):
    result = {key: data.get(key) for key in ('kind', 'scope', 'memory_type', 'created_at', 'model', 'digest_model')}
    result['name'] = name
    if data['kind'] == 'profile':
        sections = data['sections']
        result['stale'] = dream.profile_stale(dream.profile_rows(source, data['scope']), data)
        result['summary'] = {'sections': len(sections), 'facts': data['facts'], 'chats': len(data['chat_ids'])}
        if detail:
            result['sections'] = sections
    else:
        result['memory_type'] = data.get('memory_type') or 'context'
        rows = dream.scope_context_rows(source, data['scope'], result['memory_type'])
        by_id = {row['id']: row for row in rows}
        _, stale = dream.consolidation_groups(by_id, data)
        result['stale'] = bool(stale)
        result['summary'] = {key: data[key] for key in ('memories_before', 'memories_after')}
        result['summary']['groups'] = len(data['groups'])
        if detail:
            result['groups'] = [
                {'sources': [{'id': entry, 'content': by_id.get(entry, {}).get('content')} for entry in group['ids']],
                 'content': group['content']} for group in data['groups']
            ]
    return result


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def log_tail(path):
    with path.open('rb') as handle:
        handle.seek(max(0, handle.seek(0, 2) - 32768))
        return handle.read().decode(errors='replace').splitlines()[-40:]


class Dreaming:
    def __init__(self, root, db, port):
        self.root, self.db, self.port = Path(root), db, port
        self.process = self.task = None
        self.cache = {}
        self.plan_lock = asyncio.Lock()
        # Fork: sha256 of a task token -> Task, for the runs on other accounts that are going on now.
        self.tasks = {}

    def issue(self, task):
        token = secrets.token_urlsafe(32)
        self.tasks[hashlib.sha256(token.encode()).hexdigest()] = task
        return token

    def revoke(self, task):
        task.revoked = True
        self.tasks = {key: item for key, item in self.tasks.items() if item is not task}

    def task_for(self, token):
        if not token or not isinstance(token, str):
            return None
        digest = hashlib.sha256(token.encode()).hexdigest()
        task = next((item for key, item in self.tasks.items() if hmac.compare_digest(key, digest)), None)
        if task is not None and (task.revoked or time.monotonic() >= task.expires_at):
            self.revoke(task)
            return None
        return task

    @classmethod
    def from_app(cls):
        from open_webui.env import DATABASE_URL, DATA_DIR
        from sqlalchemy.engine import make_url

        url = make_url(DATABASE_URL)
        db = url.database if url.drivername in ('sqlite', 'sqlite+aiosqlite') else None
        return cls(Path(DATA_DIR) / 'memory_system', db, os.getenv('PORT', '8080'))

    @contextmanager
    def source(self, user_id):
        if not self.db:
            raise ValueError('Dreaming requires a local SQLite database')
        try:
            source = dream.Source(self.db, user_id)
        except SystemExit as exc:
            raise ValueError(str(exc)) from None
        with closing(source.db):
            yield source

    def scopes(self, user_id):
        with self.source(user_id) as source:
            scopes = {dream.GLOBAL_SCOPE}
            scopes.update(dream.split_memory_path(row['path'])[0] for row in source.memories())
            extractors = set()
            for row in source.db.execute('select meta from model'):
                model = {'info': {'meta': json.loads(row['meta'] or '{}')}}
                scopes.add(model_scope(model))
                if model_extractor_config(model) is not None:
                    extractors.add(model_scope(model))
            return sorted(scope for scope in scopes if re.fullmatch(SCOPE_PATTERN, scope)), extractors

    def artifacts(self, user_id, directory, name=None, discard=False):
        folder = self.root / directory
        paths = [artifact_path(self.root, directory, name)] if name else folder.glob('*.json')
        results = []
        with self.source(user_id) as source:
            for entry in paths:
                if not NAME.fullmatch(entry.name):
                    continue
                path = artifact_path(self.root, directory, entry.name)
                data = read_json(path)
                if not data or data.get('user_id') != user_id:
                    if name:
                        raise FileNotFoundError('Artifact not found')
                    continue
                if discard:
                    path.unlink()
                    path.with_suffix('.md').unlink(missing_ok=True)
                    return {'discarded': name}
                if directory == 'proposals':
                    result = proposal_summary(path.name, data, source, detail=bool(name))
                else:
                    result = {key: data[key] for key in ('kind', 'scope', 'archived_at')}
                    result.update(name=path.name, rows=len(data['rows']))
                    # Fork: how far the apply and a rollback of it got, and whether the archive
                    # records the state its apply left with kind, path and text of every row (older
                    # archives record nothing, or the text only).
                    result.update(status=data.get('status'), rollback=data.get('rollback'),
                                  checked=(data.get('after') or {}).get('v') == 2)
                if name:
                    return result
                results.append(result)
        return sorted(results, key=lambda item: (item.get('created_at') or item.get('archived_at'), item['name']), reverse=True)

    def archive_record(self, user_id, name):
        data = read_json(artifact_path(self.root, 'archive', name))
        if not data or data.get('user_id') != user_id:
            raise FileNotFoundError('Artifact not found')
        return data

    def mark_archive(self, name, **changes):
        path = artifact_path(self.root, 'archive', name)
        dream.mark_archive({**read_json(path), 'path': str(path)}, **changes)

    def discard(self, user_id, name):
        with dream.run_lock(self.root):
            return self.artifacts(user_id, 'proposals', name, discard=True)

    def running(self, user_id):
        try:
            with dream.run_lock(self.root):
                return None
        except BlockingIOError:
            active = read_json(self.root / 'active.json', {})
            if active.get('user_id') != user_id:
                return {'external': True}
            public = {key: active[key] for key in ('command', 'scope', 'started_at', 'id')}
            # Fork: the admin sees that a run on another account is going on, not its log.
            public['lines'] = [] if active.get('account') else log_tail(self.root / 'runs' / active['log'])
            return public

    async def status(self, user_id, since_days=None):
        config = await configuration()
        key = (user_id, since_days)
        async with self.plan_lock:
            now = time.monotonic()
            self.cache = {key: item for key, item in self.cache.items() if item[0] > now}
            if key not in self.cache:
                scopes, _ = await asyncio.to_thread(self.scopes, user_id)
                plans = {}
                for scope in scopes:
                    args = arguments(self.db, self.root, self.port, user_id, config, 'plan', scope, since_days=since_days)
                    process = await asyncio.create_subprocess_exec(
                        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                        env=child_env(OWUI_DB=str(self.db)),
                    )
                    try:
                        output, errors = await process.communicate()
                    finally:
                        if process.returncode is None:
                            with suppress(ProcessLookupError):
                                process.kill()
                            await process.wait()
                    if process.returncode:
                        raise ValueError(errors.decode(errors='replace')[-500:])
                    plans[scope] = json.loads(output)
                self.cache[key] = (time.monotonic() + 60, scopes, plans)
            _, scopes, plans = self.cache[key]
        last = read_json(self.root / 'last.json', {})
        if last.pop('user_id', None) != user_id:
            last = None
        schedule = read_json(self.root / 'schedule.json', {})
        _, upcoming = schedule_window(config, schedule.get('date'), datetime.now(timezone.utc))
        return {'running': self.running(user_id), 'last': last,
                'scopes': scopes, 'plans': plans, 'next_scheduled_at': upcoming,
                'schedule_accounts': account_summary(schedule)}

    def schedule_record(self):
        """Fork: the last daily run account by account (ids and counts), to find what can be rolled back."""
        schedule = read_json(self.root / 'schedule.json', {})
        return {'date': schedule.get('date'), 'users': schedule.get('users') or []}

    async def start(self, user_id, jobs, config, *, scheduled_date=None, all_users=False, owner=None):
        """Fork: ``all_users`` adds the other accounts to a scheduled batch. ``owner`` is the admin who
        asked for a rollback of ``user_id``, an account that is not their own."""
        if not self.db:
            raise ValueError('Dreaming requires a local SQLite database')
        lock = dream.run_lock(self.root)
        try:
            if scheduled_date and read_json(self.root / 'schedule.json', {}).get('date', '') >= scheduled_date:
                lock.close()
                return
            command, scope, options = jobs[0]
            if owner and (len(jobs) != 1 or command != 'rollback' or not await eligible_user(user_id, rollback=True)):
                raise ValueError('Only a rollback can be run for another account, and only while it is active')
            if command in ('apply', 'rollback'):
                artifact = await asyncio.to_thread(self.artifacts, user_id, 'proposals' if command == 'apply' else 'archive', options['name'])
                if artifact.get('stale'):
                    raise ValueError('Proposal is stale')
                if owner and not artifact.get('checked'):
                    # Without the state its apply left, nothing can tell whether the memories are still
                    # what that apply made them. Such an archive is rolled back by its own account only.
                    raise ValueError('This archive does not record the state it left; only its own account can roll it back')
                jobs = [(command, artifact['scope'], options)]
            ready = asyncio.get_running_loop().create_future()
            self.task = asyncio.create_task(self.batch(lock, user_id, jobs, config, scheduled_date, ready,
                                                       all_users=bool(all_users and scheduled_date), owner=owner))
        except BaseException:
            lock.close()
            raise
        return await asyncio.shield(ready)

    async def batch(self, lock, user_id, jobs, config, scheduled_date, ready, *, all_users=False, owner=None):
        active_path = self.root / 'active.json'
        # Fork: with the other accounts in the batch, the day is recorded once, when the batch is over,
        # together with how each account went. `over` stays False when the server is shutting down.
        results, over, stopped, task = [], False, False, None
        try:
            runs = self.root / 'runs'
            runs.mkdir(mode=0o700, exist_ok=True)
            for command, scope, options in jobs:
                # Fork: counts of a rollback of another account, in place of its log (owner only).
                outcome = runs / f'{time.time_ns()}-summary.json' if owner else None
                args = arguments(self.db, self.root, self.port, user_id, config, command, scope, **options,
                                 **({'summary': outcome} if owner else {}))
                token = uuid4().hex
                filename = f'{time.time_ns()}-{command}-{scope}.log'
                record = dict(command=command, scope=scope, started_at=time.time(), id=token, log=filename, user_id=user_id)
                env = child_env(OWUI_DREAM_LOCK_FD=str(lock.fileno()), OWUI_DB=str(self.db))
                if owner:
                    # Fork: a rollback of someone else's account. The admin sees and can stop it. The
                    # child may ask the server to restore this one archive and to rebuild that
                    # account's vector index, and nothing else.
                    record.update(user_id=owner, account=user_id)
                    task = Task(user_id, ('rollback', 'reset'), rollback=True, archive=options['name'])
                    env[TASK_ENV] = self.issue(task)
                with (runs / filename).open('ab') as output:
                    self.process = await asyncio.create_subprocess_exec(*args, env=env, pass_fds=(lock.fileno(),),
                                                                        stdout=output, stderr=asyncio.subprocess.STDOUT)
                write_json(active_path, record)
                if not ready.done():
                    if scheduled_date and not all_users:
                        write_json(self.root / 'schedule.json', {'date': scheduled_date})
                    ready.set_result({'id': token, 'command': command, 'scope': scope, 'started_at': record['started_at']})
                stop = self.root / f'stop-{token}'
                while self.process.returncode is None:
                    if stop.exists():
                        with suppress(ProcessLookupError):
                            self.process.terminate()
                    try:
                        await asyncio.wait_for(self.process.wait(), 0.5)
                    except asyncio.TimeoutError:
                        continue
                last = {**record, 'exit_code': self.process.returncode, 'finished_at': time.time(),
                        'lines': log_tail(runs / filename)}
                if owner:
                    last.update(lines=[], outcome=read_json(outcome, {}) or {})
                    outcome.unlink(missing_ok=True)
                write_json(self.root / 'last.json', last)
                if command == 'apply' and self.process.returncode == 0:
                    # An applied proposal is spent: its record is the archive it left behind.
                    applied = artifact_path(self.root, 'proposals', options['name'])
                    applied.unlink(missing_ok=True)
                    applied.with_suffix('.md').unlink(missing_ok=True)
                self.cache.clear()
                if stop.exists():
                    stop.unlink(missing_ok=True)
                    stopped = True
                    break
            if all_users and not stopped:
                await self.others(lock, user_id, config, runs, results)
            over = True
        except Exception as exc:
            over = ready.done()
            if not ready.done():
                ready.set_exception(exc)
            log.exception('Dreaming job failed')
        finally:
            if task is not None:
                self.revoke(task)
            if self.process and self.process.returncode is None:
                with suppress(ProcessLookupError):
                    self.process.terminate()
                await self.process.wait()
            self.process = None
            active_path.unlink(missing_ok=True)
            if all_users and over:
                write_json(self.root / 'schedule.json', {'date': scheduled_date, 'users': results})
            lock.close()

    def other_accounts(self, excluded):
        with closing(sqlite3.connect(Path(self.db).resolve().as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute("select id from user where role in ('user', 'admin') and id != ? order by created_at, id",
                              (excluded,)).fetchall()
        return [row[0] for row in rows]

    async def others(self, lock, owner, config, runs, results):
        """Fork: the profile of every other account that has memory on, oldest account first.

        Each account is one run of its own. What goes wrong in one is written down and the next one
        starts; only the admin's stop ends the batch early.
        """
        for user_id in await asyncio.to_thread(self.other_accounts, owner):
            entry = {'user_id': user_id, 'ok': False, 'chats': 0, 'calls': 0}
            try:
                if not await eligible_user(user_id):
                    continue
                results.append(entry)
                if await self.account(lock, owner, user_id, config, runs, entry):
                    return
            except Exception:
                if entry not in results:
                    results.append(entry)
                log.exception('Dreaming failed for account %s', user_id)

    async def account(self, lock, owner, user_id, config, runs, entry):
        """One account's daily profile: global scope, applied at once. True when the admin stopped it.

        The child gets a task token instead of an API key. The token is good for this account, the
        configured models, `schedule_user_max_calls` digest calls and FOLD_CALLS fold calls, and
        only until the child exits.
        """
        calls = config['schedule_user_max_calls']
        # 'reset' rebuilds the account's own vector index: what a run does when the rows of an apply are
        # written and the index did not follow.
        task = Task(user_id, ('model', 'update', 'reset'), budgets={'digest': calls, 'fold': FOLD_CALLS}, models={
            'digest': {config['dream_digest_model'] or config['dream_model'], config['dream_fallback_model']},
            'fold': {config['dream_model']},
        })
        token = uuid4().hex
        stamp = time.time_ns()
        filename, summary = f'{stamp}-profile-{dream.GLOBAL_SCOPE}.log', runs / f'{stamp}-summary.json'
        args = arguments(self.db, self.root, self.port, user_id, config, 'profile', dream.GLOBAL_SCOPE, max_calls=calls,
                         auto_apply=True, fold_chunks=FOLD_CHUNKS, summary=summary)
        record = dict(command='profile', scope=dream.GLOBAL_SCOPE, started_at=time.time(), id=token, log=filename,
                      user_id=owner, account=user_id)
        stop = self.root / f'stop-{token}'
        try:
            env = child_env(OWUI_DREAM_LOCK_FD=str(lock.fileno()), OWUI_DB=str(self.db), **{TASK_ENV: self.issue(task)})
            with (runs / filename).open('ab') as output:
                self.process = await asyncio.create_subprocess_exec(*args, env=env, pass_fds=(lock.fileno(),),
                                                                    stdout=output, stderr=asyncio.subprocess.STDOUT)
            write_json(self.root / 'active.json', record)
            while self.process.returncode is None:
                if stop.exists():
                    with suppress(ProcessLookupError):
                        self.process.terminate()
                try:
                    await asyncio.wait_for(self.process.wait(), 0.5)
                except asyncio.TimeoutError:
                    continue
            counts = read_json(summary, {}) or {}
            entry.update(ok=self.process.returncode == 0, exit_code=self.process.returncode,
                         chats=int(counts.get('digested') or 0), applied=bool(counts.get('applied')))
            if counts.get('index_pending'):
                entry['index_pending'] = True
            if counts.get('proposal'):
                # Nobody reviews the proposal of another account; its record is the archive.
                written = artifact_path(self.root, 'proposals', counts['proposal'])
                written.unlink(missing_ok=True)
                written.with_suffix('.md').unlink(missing_ok=True)
        finally:
            self.revoke(task)
            entry['calls'] = sum(task.used.values())
            if self.process and self.process.returncode is None:
                with suppress(ProcessLookupError):
                    self.process.terminate()
                await self.process.wait()
            summary.unlink(missing_ok=True)
            self.cache.clear()
        if stop.exists():
            stop.unlink(missing_ok=True)
            return True
        return False

    def stop(self, user_id):
        active = self.running(user_id)
        if not active or active.get('external'):
            raise ValueError('No stoppable job for this admin')
        (self.root / f'stop-{active["id"]}').touch(mode=0o600)
        return {'stopping': active['id']}

    def scheduled_admin(self, configured):
        if not self.db:
            raise ValueError('Dreaming requires SQLite')
        with closing(sqlite3.connect(Path(self.db).resolve().as_uri() + '?mode=ro', uri=True)) as db:
            row = db.execute("select id from user where role='admin' and (?='' or id=?) order by created_at, id limit 1",
                             (configured, configured)).fetchone()
        return row[0] if row else None

    async def scheduler(self):
        while True:
            try:
                config = await configuration()
                now = datetime.now(timezone.utc)
                if config['schedule_enable'] and schedule_window(config, read_json(self.root / 'schedule.json', {}).get('date'), now)[0]:
                    user_id = await asyncio.to_thread(self.scheduled_admin, config['schedule_user_id'])
                    if user_id:
                        _, extractors = await asyncio.to_thread(self.scopes, user_id)
                        jobs = []
                        for scope in config['schedule_scopes']:
                            options = {'auto_apply': config['schedule_auto_apply']}
                            jobs.append(('profile', scope, options))
                            if config['schedule_consolidate'] and scope in extractors:
                                jobs.append(('consolidate', scope, options))
                        date = now.astimezone(ZoneInfo(config['schedule_timezone'])).date().isoformat()
                        await self.start(user_id, jobs, config, scheduled_date=date,
                                         all_users=config.get('schedule_all_users'))
            except BlockingIOError:
                pass
            except Exception:
                log.exception('Dreaming scheduler tick failed')
            await asyncio.sleep(60)

    async def shutdown(self):
        if self.task and not self.task.done():
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task

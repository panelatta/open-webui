"""Admin orchestration for the standalone dream CLI. No model or vector clients live here."""

import asyncio
import json
import logging
import os
import re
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
              max_calls=None, name=None, auto_apply=False):
    if command not in ('plan', 'profile', 'consolidate', 'apply', 'rollback') or not re.fullmatch(SCOPE_PATTERN, scope):
        raise ValueError('Invalid dreaming command or scope')
    args = [sys.executable, '-u', dream.__file__, command, '--scope', scope, '--db', str(db),
            '--state-dir', str(root), '--user-id', user_id, '--base-url', f'http://127.0.0.1:{int(port)}']
    if command in ('apply', 'rollback'):
        directory = 'proposals' if command == 'apply' else 'archive'
        return args + (['--proposal', str(artifact_path(root, directory, name)), '--reject-stale'] if command == 'apply'
                       else ['--archive', str(artifact_path(root, directory, name)), '--yes'])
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
    for flag, value in (('--since-days', since_days), ('--max-calls', max_calls)):
        if value is not None:
            if type(value) is not int or value < 1:
                raise ValueError(f'Invalid {flag}')
            args += [flag, str(value)]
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
                if name:
                    return result
                results.append(result)
        return sorted(results, key=lambda item: (item.get('created_at') or item.get('archived_at'), item['name']), reverse=True)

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
            public['lines'] = log_tail(self.root / 'runs' / active['log'])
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
                        env={**os.environ, 'OWUI_DB': str(self.db)},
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
        _, upcoming = schedule_window(config, read_json(self.root / 'schedule.json', {}).get('date'), datetime.now(timezone.utc))
        return {'running': self.running(user_id), 'last': last,
                'scopes': scopes, 'plans': plans, 'next_scheduled_at': upcoming}

    async def start(self, user_id, jobs, config, *, scheduled_date=None):
        if not self.db:
            raise ValueError('Dreaming requires a local SQLite database')
        lock = dream.run_lock(self.root)
        try:
            if scheduled_date and read_json(self.root / 'schedule.json', {}).get('date', '') >= scheduled_date:
                lock.close()
                return
            command, scope, options = jobs[0]
            if command in ('apply', 'rollback'):
                artifact = await asyncio.to_thread(self.artifacts, user_id, 'proposals' if command == 'apply' else 'archive', options['name'])
                if artifact.get('stale'):
                    raise ValueError('Proposal is stale')
                jobs = [(command, artifact['scope'], options)]
            ready = asyncio.get_running_loop().create_future()
            self.task = asyncio.create_task(self.batch(lock, user_id, jobs, config, scheduled_date, ready))
        except BaseException:
            lock.close()
            raise
        return await asyncio.shield(ready)

    async def batch(self, lock, user_id, jobs, config, scheduled_date, ready):
        active_path = self.root / 'active.json'
        try:
            runs = self.root / 'runs'
            runs.mkdir(mode=0o700, exist_ok=True)
            for command, scope, options in jobs:
                args = arguments(self.db, self.root, self.port, user_id, config, command, scope, **options)
                token = uuid4().hex
                filename = f'{time.time_ns()}-{command}-{scope}.log'
                record = dict(command=command, scope=scope, started_at=time.time(), id=token, log=filename, user_id=user_id)
                env = {**os.environ, 'OWUI_DREAM_LOCK_FD': str(lock.fileno()), 'OWUI_DB': str(self.db)}
                env.pop('OWUI_API_KEY', None)
                with (runs / filename).open('ab') as output:
                    self.process = await asyncio.create_subprocess_exec(*args, env=env, pass_fds=(lock.fileno(),),
                                                                        stdout=output, stderr=asyncio.subprocess.STDOUT)
                write_json(active_path, record)
                if not ready.done():
                    if scheduled_date:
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
                write_json(self.root / 'last.json', {**record, 'exit_code': self.process.returncode,
                                                     'finished_at': time.time(), 'lines': log_tail(runs / filename)})
                if command == 'apply' and self.process.returncode == 0:
                    # An applied proposal is spent: its record is the archive it left behind.
                    applied = artifact_path(self.root, 'proposals', options['name'])
                    applied.unlink(missing_ok=True)
                    applied.with_suffix('.md').unlink(missing_ok=True)
                self.cache.clear()
                if stop.exists():
                    stop.unlink(missing_ok=True)
                    break
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            log.exception('Dreaming job failed')
        finally:
            if self.process and self.process.returncode is None:
                with suppress(ProcessLookupError):
                    self.process.terminate()
                await self.process.wait()
            self.process = None
            active_path.unlink(missing_ok=True)
            lock.close()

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
                        await self.start(user_id, jobs, config, scheduled_date=date)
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

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from open_webui.utils.memory_system import dream, dreaming
from open_webui.utils.memory_system.settings import DREAM_DEFAULTS, system_config_updates


class DreamingTests(TestCase):
    def test_names(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            name = 'profile-a_b-20261130-010203.json'
            self.assertEqual(dreaming.artifact_path(root, 'proposals', name), root / 'proposals' / name)
            for bad in ('../' + name, '/tmp/' + name, name + '.md', name + '\n', 'unknown.json'):
                with self.subTest(name=bad), self.assertRaises(ValueError):
                    dreaming.artifact_path(root, 'proposals', bad)
            (root / 'proposals').mkdir()
            (root / 'proposals' / name).symlink_to(root / 'outside')
            with self.assertRaises(ValueError):
                dreaming.artifact_path(root, 'proposals', name)

    def test_arguments(self):
        config = {**DREAM_DEFAULTS, 'dream_model': 'fold with spaces', 'dream_no_sensitive': True}
        fixed = ('fixture.db', Path('state'), 9000, 'admin', config)
        args = dreaming.arguments(*fixed, 'profile', 'global', since_days=12, max_calls=4)
        self.assertEqual(args[:4], [sys.executable, '-u', dream.__file__, 'profile'])
        with patch.dict(os.environ, OWUI_DB='fixture.db'):
            parsed = dream.build_parser().parse_args(args[3:])
        self.assertEqual((parsed.model, parsed.digest_model, parsed.user_id), ('fold with spaces', 'gpt-6.2-sol', 'admin'))
        self.assertEqual((parsed.base_url, parsed.since_days, parsed.max_calls), ('http://127.0.0.1:9000', 12, 4))
        self.assertTrue(parsed.no_sensitive)
        self.assertFalse(parsed.apply)
        args = dreaming.arguments(*fixed, 'consolidate', 'pastor', memory_type='user', auto_apply=True)
        self.assertIn('--apply', args)
        self.assertEqual(args[args.index('--type') + 1], 'user')
        for invalid in ('@pastor', '../../tmp', 'Global'):
            with self.assertRaises(ValueError):
                dreaming.arguments(*fixed, 'plan', invalid)

    def test_schedule(self):
        config = {**DREAM_DEFAULTS, 'schedule_enable': True}
        before = datetime(2026, 11, 30, 19, 59, tzinfo=timezone.utc)
        after = before.replace(hour=20, minute=0)
        self.assertEqual(dreaming.schedule_window(config, None, before), (False, after.timestamp()))
        self.assertTrue(dreaming.schedule_window(config, '2026-11-30', after)[0])
        self.assertFalse(dreaming.schedule_window(config, '2026-12-01', after)[0])
        self.assertEqual(dreaming.schedule_window(DREAM_DEFAULTS, None, after), (False, None))
        for field, value in [('schedule_time', '24:00'), ('schedule_time', '4:00'),
                             ('schedule_timezone', '../UTC'), ('schedule_scopes', ['bad/scope'])]:
            with self.assertRaises(ValueError):
                system_config_updates({field: value})

    def test_proposal_summary(self):
        rows = [{'id': 'a', 'type': 'context', 'path': None, 'content': 'before', 'created_at': 1}]
        source = SimpleNamespace(memories=lambda: rows)
        group = {'ids': ['a'], 'content': 'after', 'sources': {'a': dream.content_hash('before')}}
        data = {'kind': 'consolidate', 'scope': 'global', 'groups': [group], 'memories_before': 1, 'memories_after': 1}
        result = dreaming.proposal_summary('example', data, source, detail=True)
        self.assertFalse(result['stale'])
        self.assertEqual(result['groups'][0]['sources'], [{'id': 'a', 'content': 'before'}])
        rows.clear()
        self.assertTrue(dreaming.proposal_summary('example', data, source)['stale'])
        profile = {'kind': 'profile', 'scope': 'global', 'sections': [], 'facts': 2, 'chat_ids': ['a'], 'base': dream.rows_hash([])}
        result = dreaming.proposal_summary('example', profile, source)
        self.assertFalse(result['stale'])
        self.assertEqual(result['summary'], {'facts': 2, 'sections': 0, 'chats': 1})
        profile['base'] = 'old'
        self.assertTrue(dreaming.proposal_summary('example', profile, source)['stale'])


class DreamingJobsTests(IsolatedAsyncioTestCase):
    async def test_stop_across_workers_cancels_the_whole_schedule(self):
        with TemporaryDirectory() as directory:
            owner = dreaming.Dreaming(directory, 'fixture.db', 8080)
            observer = dreaming.Dreaming(directory, 'fixture.db', 8080)
            fake = [sys.executable, '-c', 'import time; time.sleep(15)']
            jobs = [('profile', 'global', {}), ('profile', 'private', {})]
            with patch.object(dreaming, 'arguments', return_value=fake):
                started = await owner.start('admin', jobs, DREAM_DEFAULTS, scheduled_date='2026-12-01')
                self.assertEqual(observer.running('admin')['id'], started['id'])
                with self.assertRaises(ValueError):
                    observer.stop('other')
                with self.assertRaises(BlockingIOError):
                    await observer.start('admin', jobs, DREAM_DEFAULTS)
                self.assertEqual(observer.stop('admin')['stopping'], started['id'])
                await asyncio.wait_for(owner.task, 3)
                self.assertIsNone(observer.running('admin'))
                self.assertEqual(len(list((Path(directory) / 'runs').glob('*.log'))), 1)

    async def test_fixture_plan_and_shell_contention(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / 'fixture.db'
            with sqlite3.connect(db) as connection:
                connection.executescript('''
                    create table user(id, role, timezone, settings, created_at);
                    insert into user values ('admin', 'admin', 'UTC', '{}', 1);
                    create table model(id, meta);
                    create table memory(id, user_id, type, path, content, meta, created_at, updated_at);
                    create table chat(id, user_id, title, created_at, updated_at, meta, current_message_id, archived);
                    create table api_key(key, user_id, updated_at);
                ''')
            connection.close()
            service = dreaming.Dreaming(root / 'state', str(db), 8080)
            kwargs = {'OWUI_DB': str(db), 'OWUI_API_KEY': 'must-not-be-inherited'}
            with patch.dict(os.environ, kwargs), patch.object(dreaming, 'configuration', AsyncMock(return_value=DREAM_DEFAULTS)):
                with dream.run_lock(service.root):
                    result = await service.status('admin')
                    self.assertEqual(result['plans']['global']['pending_digest'], 0)
                    self.assertTrue(result['running']['external'])
                    with self.assertRaises(BlockingIOError):
                        await service.start('admin', [('profile', 'global', {})], DREAM_DEFAULTS)
                    blocked = subprocess.run([sys.executable, dream.__file__, 'profile', '--state-dir', str(service.root)],
                                             capture_output=True, text=True, timeout=5)
                    self.assertIn('Another run is in progress', blocked.stderr)
                name = 'profile-global-20261130-010101.json'
                path = service.root / 'proposals' / name
                path.write_text(json.dumps({'user_id': 'other'}))
                self.assertEqual(service.artifacts('admin', 'proposals'), [])
                with self.assertRaises(FileNotFoundError):
                    service.discard('admin', name)
                self.assertTrue(path.exists())
                await service.start('admin', [('profile', 'global', {})], DREAM_DEFAULTS, scheduled_date='2026-12-01')
                await asyncio.wait_for(service.task, 5)
                self.assertEqual(json.loads((service.root / 'schedule.json').read_text())['date'], '2026-12-01')
                self.assertIn('No API key', next((service.root / 'runs').glob('*.log')).read_text())
                self.assertIsNone(await service.start('admin', [('profile', 'global', {})], DREAM_DEFAULTS, scheduled_date='2026-12-01'))

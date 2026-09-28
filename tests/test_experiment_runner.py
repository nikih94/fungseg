from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from src.utils.config import load_config
from src.utils.experiment_runner import (
    config_hash, discover_configs, group_lock, preflight, run_process, run_queue,
)


def no_data(config, logger):
    pass


class ExperimentRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.group = self.root / 'experiments' / 'trip'
        self.group.mkdir(parents=True)

    def config(self, name, text='{}\n'):
        path = self.group / name
        path.write_text(text)
        return path

    def command(self, snapshot, run_dir):
        script = '''import pathlib, sys
run = pathlib.Path(sys.argv[1]); run.mkdir()
print('child output', flush=True)
(run / 'cv_summary.json').write_text('{}')
raise SystemExit(7 if 'fail' in sys.argv[2] else 0)
'''
        return [sys.executable, '-u', '-c', script, str(run_dir), str(snapshot)]

    def queue(self, **kwargs):
        return run_queue('trip', root=self.root, validator=no_data, command_builder=self.command, **kwargs)

    def state(self):
        return json.loads((self.root / 'runs/trip/queue_state.json').read_text())['attempts']

    def test_discovery_order_and_no_recursion(self):
        self.config('02.yml'); self.config('01.yaml'); self.config('notes.txt')
        (self.group / 'nested').mkdir()
        (self.group / 'nested' / '00.yaml').write_text('{}')
        folder, files = discover_configs('experiments/trip', self.root)
        self.assertEqual(folder, self.group)
        self.assertEqual([p.name for p in files], ['01.yaml', '02.yml'])
        self.assertEqual(discover_configs(str(self.group), self.root)[0], self.group)
        for invalid in ('missing', '../', str(self.root)):
            with self.assertRaises(ValueError):
                discover_configs(invalid, self.root)

    def test_comparison_refresh_success_skips_and_validate_only(self):
        self.config('one.yaml')
        with patch('src.utils.experiment_runner.refresh_comparison') as refresh:
            self.assertEqual(self.queue(validate_only=True), 0)
            refresh.assert_not_called()
            self.assertEqual(self.queue(), 0)
            self.assertEqual(refresh.call_count, 2)
            refresh.reset_mock()
            self.assertEqual(self.queue(), 0)
            refresh.assert_called_once()

    def test_empty_folder_and_invalid_timeout(self):
        with self.assertRaises(ValueError):
            self.queue()
        self.config('one.yaml')
        for timeout in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.queue(timeout_hours=timeout)

    def test_preflight_checks_all_and_blocks_training(self):
        self.config('01.yaml', 'patching: {patch_size: -1}')
        self.config('02.yaml', '[')
        self.config('03.yaml')
        self.assertEqual(self.queue(), 2)
        reports = list((self.root / 'runs/trip/batches').glob('*/preflight.json'))
        rows = json.loads(reports[0].read_text())['configs']
        self.assertEqual([r['status'] for r in rows], ['invalid', 'invalid', 'valid'])
        self.assertFalse((self.root / 'runs/trip/queue_state.json').exists())

    def test_validation_only_uses_root_and_retains_warnings(self):
        self.config('one.yaml')
        original_cwd = Path.cwd()
        def validator(config, logger):
            self.assertEqual(Path.cwd(), self.root)
            logger.warning('missing optional mask')
        self.assertEqual(run_queue('trip', root=self.root, validator=validator, validate_only=True), 0)
        self.assertEqual(Path.cwd(), original_cwd)
        report = next((self.root / 'runs/trip/batches').glob('*/preflight.json'))
        self.assertIn('missing optional mask', json.loads(report.read_text())['configs'][0]['warnings'])
        self.assertFalse((self.root / 'runs/trip/queue_state.json').exists())

    def test_failure_continues_and_success_skips(self):
        self.config('01_fail.yaml'); self.config('02_ok.yaml')
        self.assertEqual(self.queue(), 1)
        attempts = self.state()
        self.assertEqual([r['status'] for r in attempts], ['failed', 'succeeded'])
        self.assertEqual(attempts[0]['exit_code'], 7)
        self.assertLessEqual(attempts[0]['finished_at'], attempts[1]['started_at'])
        for attempt in attempts:
            self.assertEqual(Path(attempt['run_dir']).parent, self.root / 'runs/trip')
            self.assertIn('child output', Path(attempt['log_path']).read_text())
        self.assertEqual(self.queue(), 1)
        self.assertEqual(len(self.state()), 3)
        self.assertTrue(Path(attempts[0]['run_dir']).exists())
        self.assertEqual(self.queue(force=True), 1)
        self.assertEqual(len(self.state()), 5)

    def test_hash_ignores_comments_but_changes_on_settings(self):
        path = self.config('one.yaml')
        before = config_hash(load_config(path))
        path.write_text('# comment\npaths: {runs_dir: elsewhere}\n')
        self.assertEqual(before, config_hash(load_config(path)))
        self.assertEqual(self.queue(), 0)
        path.write_text('train: {seed: 999}\n')
        self.assertEqual(self.queue(), 0)
        self.assertEqual(len(self.state()), 2)
        self.assertNotEqual(before, config_hash(load_config(path)))

    def test_missing_success_artifact_restarts(self):
        self.config('one.yaml')
        self.assertEqual(self.queue(), 0)
        (Path(self.state()[0]['run_dir']) / 'cv_summary.json').unlink()
        self.assertEqual(self.queue(), 0)
        self.assertEqual(len(self.state()), 2)

    def test_snapshot_survives_source_edits(self):
        path = self.config('one.yaml', 'train: {seed: 123}\n')
        batch = self.root / 'batch'
        rows = preflight([path], batch, no_data)
        path.write_text('train: {seed: 456}')
        self.assertEqual(load_config(rows[0]['snapshot'])['train']['seed'], 123)

    def test_lock_exclusion_and_release(self):
        group_root = self.root / 'runs/trip'
        with group_lock(group_root):
            with self.assertRaises(RuntimeError):
                with group_lock(group_root):
                    self.fail('second lock acquired')
        with group_lock(group_root):
            pass

    def test_timeout_continues(self):
        self.config('01_hang.yaml'); self.config('02_ok.yaml')
        def command(snapshot, run_dir):
            if 'hang' in snapshot.name:
                return [sys.executable, '-c', 'import time; time.sleep(60)']
            return self.command(snapshot, run_dir)
        self.assertEqual(run_queue('trip', root=self.root, validator=no_data,
                                   command_builder=command, timeout_hours=0.0002), 1)
        self.assertEqual([a['status'] for a in self.state()], ['timed_out', 'succeeded'])

    def test_interrupt_stops_queue(self):
        self.config('01.yaml'); self.config('02.yaml')
        with patch('src.utils.experiment_runner.run_process', side_effect=KeyboardInterrupt):
            self.assertEqual(self.queue(), 130)
        self.assertEqual([a['status'] for a in self.state()], ['interrupted'])
        self.assertEqual(self.queue(), 0)
        self.assertEqual(len(self.state()), 3)

    def test_spawn_error_continues(self):
        self.config('01.yaml'); self.config('02.yaml')
        with patch('src.utils.experiment_runner.run_process', side_effect=[OSError('spawn failed'), ('succeeded', 0)]):
            self.assertEqual(self.queue(), 1)
        self.assertEqual([a['status'] for a in self.state()], ['failed', 'succeeded'])

    def test_sigterm_stops_active_process(self):
        marker = self.root / 'ready'
        # Send SIGTERM to an isolated runner, never to the test process.
        runner_script = """import pathlib, sys
from src.utils.experiment_runner import interrupt_signals, run_process
root = pathlib.Path(sys.argv[1])
child = [sys.executable, '-c', "import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(60)", str(root / 'ready')]
try:
    with interrupt_signals():
        run_process(child, root / 'signal.log', root, None)
except KeyboardInterrupt:
    sys.exit(130)
"""
        runner = subprocess.Popen([sys.executable, '-c', runner_script, str(self.root)])
        try:
            deadline = time.monotonic() + 10
            while not marker.exists() and runner.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue(marker.exists(), 'child did not start')
            runner.send_signal(signal.SIGTERM)
            self.assertEqual(runner.wait(timeout=15), 130)
        finally:
            if runner.poll() is None:
                runner.kill()
                runner.wait()

    def test_timeout_kills_term_ignoring_process(self):
        from functools import partial
        from src.utils.experiment_runner import stop_process_group
        script = 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'
        with patch('src.utils.experiment_runner.stop_process_group', partial(stop_process_group, grace_seconds=.1)):
            started = time.monotonic()
            status, _ = run_process([sys.executable, '-c', script], self.root / 'ignore.log', self.root, .3)
        self.assertEqual(status, 'timed_out')
        self.assertLess(time.monotonic() - started, 5)

    def test_timeout_terminates_descendant(self):
        marker = self.root / 'escaped'
        script = '''import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', "import time, pathlib, sys; time.sleep(1); pathlib.Path(sys.argv[1]).touch()", sys.argv[1]])
time.sleep(60)
'''
        status, code = run_process([sys.executable, '-c', script, str(marker)], self.root / 'child.log', self.root, .3)
        self.assertEqual(status, 'timed_out')
        time.sleep(1.1)
        self.assertFalse(marker.exists())


if __name__ == '__main__':
    unittest.main()

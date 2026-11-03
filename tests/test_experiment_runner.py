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
    training_command, validate_training_config, validate_run_artifacts,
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
        reporting = patch('src.utils.experiment_runner.refresh_comparison', return_value=[])
        self.reporting = reporting.start()
        self.addCleanup(reporting.stop)

    def config(self, name, text='{}\n'):
        path = self.group / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('test_evaluation: {enabled: false}\n' + text if text != '{}\n'
                        else 'test_evaluation: {enabled: false}\n')
        return path

    def command(self, snapshot, run_dir):
        script = '''import pathlib, sys
run = pathlib.Path(sys.argv[1]); run.mkdir()
print('child output', flush=True)
(run / 'cv_summary.json').write_text('{}')
(run / 'run_state.json').write_text('{"status":"complete"}')
raise SystemExit(7 if 'fail' in sys.argv[2] else 0)
'''
        return [sys.executable, '-u', '-c', script, str(run_dir), str(snapshot)]

    def queue(self, **kwargs):
        return run_queue('trip', root=self.root, validator=no_data,
                         command_builder=kwargs.pop('command_builder', self.command), **kwargs)

    def state(self):
        return json.loads((self.root / 'runs/trip/queue_state.json').read_text())['attempts']

    def test_discovery_order_and_recursion(self):
        self.config('02.yml'); self.config('01.yaml'); self.config('notes.txt')
        (self.group / 'nested').mkdir()
        (self.group / 'nested' / '00.yaml').write_text('{}')
        folder, files = discover_configs('experiments/trip', self.root)
        self.assertEqual(folder, self.group)
        self.assertEqual([p.relative_to(folder).as_posix() for p in files], ['01.yaml', '02.yml', 'nested/00.yaml'])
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

    def test_skip_comparison_after_success_failure_and_all_skipped(self):
        self.config('01_fail.yaml'); self.config('02_ok.yaml')
        self.assertEqual(self.queue(skip_comparison=True), 1)
        self.assertEqual(self.queue(skip_comparison=True), 1)
        self.reporting.assert_not_called()
        (self.group / '01_fail.yaml').unlink()
        self.assertEqual(self.queue(skip_comparison=True), 0)
        self.reporting.assert_not_called()
        latest = sorted((self.root / 'runs/trip/batches').glob('*/summary.json'))[-1]
        self.assertTrue(json.loads(latest.read_text())['skip_comparison'])

    def test_cli_passes_skip_comparison(self):
        from src.run_experiments import main
        with patch('sys.argv', ['run_experiments', 'trip', '--skip-comparison']), \
             patch('src.run_experiments.run_queue', return_value=0) as queue:
            self.assertEqual(main(), 0)
        self.assertTrue(queue.call_args.kwargs['skip_comparison'])

    def test_workflow_command_dispatch(self):
        normal = self.config('ordinary.yaml')
        holdout = self.config('holdout.yaml', 'split: {mode: leave_one_group_out, group_column: medium}\n'
                              'leave_one_out: {mode: fast, fast: {lr_schedule: [{start_epoch: 1, lr: 0.0001}]}}\n')
        for path, module in ((normal, 'src.train'), (holdout, 'src.leave_one_out')):
            command = training_command(path, self.root / 'assigned')
            self.assertEqual(command[command.index('-m') + 1], module)
            self.assertEqual(command[-2:], ['--run-dir', str(self.root / 'assigned')])

    def test_holdout_preflight_validates_metadata_and_schedule(self):
        from test_leave_one_out import tiny_inputs
        config, _ = tiny_inputs(self.root)
        for column in ('medium', 'strain'):
            config['split']['group_column'] = column
            validate_training_config(config, logging.getLogger('preflight-test'))
        config['split']['group_column'] = 'missing'
        with self.assertRaisesRegex(ValueError, 'Metadata requires'):
            validate_training_config(config, logging.getLogger('preflight-test'))
        config['split']['group_column'] = 'medium'
        config['leave_one_out']['fast']['lr_schedule'] = []
        with self.assertRaises(ValueError):
            validate_training_config(config, logging.getLogger('preflight-test'))

    def test_sequential_holdout_queue_success_skipping_and_missing_artifacts(self):
        from src.utils.io import save_csv, save_yaml
        for column in ('medium', 'strain'):
            self.config(f'{column}.yaml',
                        f'split: {{mode: leave_one_group_out, group_column: {column}}}\n'
                        'leave_one_out: {mode: fast, fast: {lr_schedule: [{start_epoch: 1, lr: 0.0001}]}}\n')
        def process(command, log_path, root, timeout):
            self.assertEqual(command[command.index('-m') + 1], 'src.leave_one_out')
            cfg = load_config(command[command.index('--config') + 1])
            run = Path(command[-1]); run.mkdir()
            save_yaml(run / 'config.yaml', cfg)
            (run / 'metadata.csv').write_text('filename,medium,strain\none.png,A,A\ntwo.png,B,B\n')
            manifest = {'mode': 'fast', 'group_column': cfg['split']['group_column'], 'outer_groups': []}
            completed = {}
            for group, source in (('A', 'one.png'), ('B', 'two.png')):
                manifest['outer_groups'].append({'directory': group, 'inner': [], 'test': [source]})
                stages = [('policy', 'policy', ['refit_policy.json', 'fixed_lr_schedule.csv']),
                          ('refit', 'refit', ['final.pt', 'metrics.csv', 'metrics.json']),
                          ('evaluate/refit', 'refit/test-evaluation', ['summary.json', 'test_metrics.csv'])]
                for key, directory, names in stages:
                    folder = run / 'outer_groups' / group / directory
                    folder.mkdir(parents=True)
                    for name in [*names, 'stage_result.json']:
                        (folder / name).write_text('{}')
                    completed[f'{group}/{key}'] = True
                evaluation = run / 'outer_groups' / group / 'refit/test-evaluation'
                (evaluation / 'summary.json').write_text('{"num_test_images": 1}')
                save_csv(evaluation / 'test_metrics.csv', [{'source_id': source, 'dice': .7}])
            (run / 'split_manifest.json').write_text(json.dumps(manifest))
            (run / 'run_state.json').write_text(json.dumps({'status': 'complete', 'completed': completed}))
            (run / 'comparison').mkdir()
            (run / 'comparison/report.json').write_text('{}')
            (run / 'comparison/summary.csv').write_text('group,dice\nA,0.7\n')
            log_path.write_text('holdout process output')
            return 'succeeded', 0
        with patch('src.utils.experiment_runner.run_process', side_effect=process) as runner:
            self.assertEqual(self.queue(command_builder=training_command, skip_comparison=True), 0)
            attempts = self.state()
            self.assertEqual([r['config'] for r in attempts], ['medium.yaml', 'strain.yaml'])
            self.assertLessEqual(attempts[0]['finished_at'], attempts[1]['started_at'])
            self.assertEqual(self.queue(command_builder=training_command, skip_comparison=True), 0)
            self.assertEqual(runner.call_count, 2)
            run = Path(attempts[0]['run_dir'])
            (run / 'outer_groups/A/refit/test-evaluation/test_metrics.csv').unlink()
            self.assertEqual(self.queue(command_builder=training_command, skip_comparison=True), 0)
            self.assertEqual(runner.call_count, 3)
            self.assertEqual(len(self.state()), 3)
            self.reporting.assert_not_called()
            rerun = Path(self.state()[-1]['run_dir'])
            evaluation = rerun / 'outer_groups/A/refit/test-evaluation/test_metrics.csv'
            save_csv(evaluation, [{'source_id': 'wrong-source.png', 'dice': .7}])
            with self.assertRaisesRegex(ValueError, 'membership'):
                validate_run_artifacts(rerun, load_config(self.group / 'medium.yaml'))

    def test_empty_folder_and_invalid_timeout(self):
        with self.assertRaises(ValueError):
            self.queue()
        self.config('one.yaml')
        for timeout in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.queue(timeout_hours=timeout)

    def test_preflight_checks_all_and_continues_valid_configs(self):
        self.config('01.yaml', 'patching: {patch_size: -1}')
        self.config('02.yaml', '[')
        self.config('03.yaml')
        self.assertEqual(self.queue(), 1)
        reports = list((self.root / 'runs/trip/batches').glob('*/preflight.json'))
        rows = json.loads(reports[0].read_text())['configs']
        self.assertEqual([r['status'] for r in rows], ['invalid', 'invalid', 'valid'])
        self.assertEqual([row['status'] for row in self.state()], ['invalid', 'invalid', 'succeeded'])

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
        path.write_text('# comment\ntest_evaluation: {enabled: false}\npaths: {runs_dir: elsewhere}\n')
        self.assertEqual(before, config_hash(load_config(path)))
        self.assertEqual(self.queue(), 0)
        path.write_text('test_evaluation: {enabled: false}\ntrain: {seed: 999}\n')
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
        def process(command, log, root, timeout):
            if '01.yaml' in command[-1]:
                raise OSError('spawn failed')
            return run_process(command, log, root, timeout)
        with patch('src.utils.experiment_runner.run_process', side_effect=process):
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


    def test_nested_identity_snapshots_and_repeat_launch(self):
        self.config('a/model.yaml', 'train: {seed: 1}')
        self.config('b/model.yaml', 'train: {seed: 2}')
        self.assertEqual(self.queue(), 0)
        attempts = self.state()
        self.assertEqual([a['config'] for a in attempts], ['a/model.yaml', 'b/model.yaml'])
        for attempt in attempts:
            relative = Path(attempt['config'])
            self.assertEqual(Path(attempt['run_dir']).parent,
                             self.root / 'runs/trip' / relative.parent)
            snapshot = Path(attempt['batch_dir']) / 'configs' / relative
            self.assertTrue(snapshot.is_file())
            self.assertTrue(Path(attempt['log_path']).is_file())
        self.assertEqual(self.queue(), 0)
        self.assertEqual(len(self.state()), 2)
        self.assertEqual(self.queue(force=True), 0)
        self.assertEqual(len(self.state()), 4)

    def test_discovery_ignores_symlinks(self):
        self.config('one.yaml')
        (self.group / 'loop').symlink_to(self.group, target_is_directory=True)
        (self.group / 'alias.yaml').symlink_to(self.group / 'one.yaml')
        self.assertEqual(len(discover_configs('trip', self.root)[1]), 1)

    def test_zero_exit_without_completion_is_failure_and_continues(self):
        self.config('01.yaml'); self.config('02.yaml')
        def command(snapshot, run_dir):
            if snapshot.name == '01.yaml':
                return [sys.executable, '-c', 'pass']
            return self.command(snapshot, run_dir)
        self.assertEqual(self.queue(command_builder=command), 1)
        self.assertEqual([a['status'] for a in self.state()], ['failed', 'succeeded'])

    def test_missing_test_evaluation_is_failure_and_continues(self):
        path = self.config('01.yaml')
        path.write_text('test_evaluation: {enabled: true}\n')
        self.config('02.yaml')
        self.assertEqual(self.queue(), 1)
        self.assertEqual([a['status'] for a in self.state()], ['failed', 'succeeded'])
        self.assertIn('checkpoint_comparison.csv', self.state()[0]['error'])

    def test_report_failure_does_not_change_job_or_stop_queue(self):
        self.config('01.yaml'); self.config('02.yaml')
        self.reporting.return_value = ['plot failed']
        self.assertEqual(self.queue(), 1)
        self.assertEqual([a['status'] for a in self.state()], ['succeeded', 'succeeded'])
        report = next((self.root / 'runs/trip/batches').glob('*/summary.json'))
        self.assertIn('plot failed', json.loads(report.read_text())['report_errors'])

    def test_invalid_validation_only_has_no_training(self):
        self.config('bad.yaml', '[')
        self.assertEqual(self.queue(validate_only=True), 2)
        self.assertFalse((self.root / 'runs/trip/queue_state.json').exists())


    def test_legacy_flat_state_still_skips_success(self):
        self.config('one.yaml')
        self.assertEqual(self.queue(), 0)
        path = self.root / 'runs/trip/queue_state.json'
        path.write_text(json.dumps({'attempts': self.state()}))
        self.assertEqual(self.queue(), 0)
        self.assertEqual(len(self.state()), 1)


if __name__ == '__main__':
    unittest.main()

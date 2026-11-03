from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import yaml

from src.analysis.compare_experiments import generate_report, read_csv
from src.analysis.experiment_summary import queue_inventory
from src.utils.config import load_config
from src.utils.experiment_runner import config_hash, validate_run_artifacts


class NestedExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'experiments' / 'models'
        self.group = self.root / 'runs' / 'models'
        self.source.mkdir(parents=True)
        self.group.mkdir(parents=True)
        self.state = {'attempts': [], 'configs': [], 'config_root': str(self.source)}
        self.warnings = warnings.catch_warnings()
        self.warnings.__enter__()
        warnings.simplefilter('ignore')
        self.addCleanup(self.warnings.__exit__, None, None, None)

    def config(self, name):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump({
            'segmentation': {'mode': 'multiclass'},
            'model': {'name': 'segformer', 'encoder_name': 'mit_b0'},
            'checkpointing': {'primary': 'balanced', 'selections': {
                'balanced': {'enabled': True, 'filename': 'best_balanced.pt',
                             'monitor': 'val_balanced', 'mode': 'max'}}}}))
        digest = config_hash(load_config(path))
        self.state['configs'].append({'config': name, 'config_hash': digest, 'status': 'valid'})
        return digest

    def saved_run(self, name, digest, score=.7, status='succeeded'):
        relative = Path(name)
        run = self.group / relative.parent / f'{relative.stem}_attempt_{len(self.state["attempts"])}'
        run.mkdir(parents=True)
        (run / 'config.yaml').write_bytes((self.source / name).read_bytes())
        (run / 'cv_summary.json').write_text('{"folds":[{"fold":0}]}')
        (run / 'run_state.json').write_text('{"status":"complete"}')
        metrics = {f'{metric}_{label}': score for label in ('loci', 'inoculum')
                   for metric in ('dice', 'iou', 'precision', 'recall', 'f1')}
        metrics['cldice_loci'] = score
        evaluation = run / 'test-evaluation/epoch_2'
        evaluation.mkdir(parents=True)
        self.csv(evaluation / 'test_metrics.csv', [{'source_id': 'one.png', **metrics},
                                                  {'source_id': 'two.png', **dict.fromkeys(metrics, score - .1)}])
        self.csv(run / 'test-evaluation/checkpoint_comparison.csv', [
            {'fold': 0, 'checkpoint_name': 'best_balanced.pt', 'selection_epoch': 2,
             'output_dir': str(evaluation), **{f'mean_{key}': value for key, value in metrics.items()}}])
        self.csv(run / 'epoch_metrics.csv', [{'epoch': 1, 'train_loss': .5, 'val_loss': .4,
                                              'train_duration_seconds': 60, 'validation_duration_seconds': 10}])
        self.state['attempts'].append({'config': name, 'config_hash': digest, 'status': status,
                                      'run_dir': str(run), 'log_path': str(run / 'console.log')})
        return run

    def csv(self, path, rows):
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def save_state(self):
        (self.group / 'queue_state.json').write_text(json.dumps(self.state))

    def report(self, **kwargs):
        self.save_state()
        return generate_report(self.group, **kwargs)

    def test_subgroup_isolation_latest_success_and_failed_inventory(self):
        a = self.config('a/model.yaml'); b = self.config('b/model.yaml')
        self.saved_run('a/model.yaml', a, .4)
        latest = self.saved_run('a/model.yaml', a, .8)
        self.saved_run('a/model.yaml', a, .9, status='failed')
        self.saved_run('b/model.yaml', b, status='failed')
        output = self.report()
        rows = {r['config']: r for r in read_csv(output / 'summary.csv')}
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows['a/model.yaml']['path'], str(latest))
        self.assertEqual(rows['a/model.yaml']['latest_attempt_status'], 'failed')
        self.assertEqual(float(rows['a/model.yaml']['dice_loci']), .8)
        self.assertEqual(rows['b/model.yaml']['dice_loci'], '')
        self.assertEqual(len(read_csv(self.group / 'a/comparison/summary.csv')), 2)
        self.assertEqual(len(read_csv(self.group / 'b/comparison/summary.csv')), 0)
        self.assertEqual(len(list(output.glob('*.png'))), 4)

    def test_changed_source_excludes_old_success_but_launch_uses_snapshots(self):
        digest = self.config('a/model.yaml')
        self.saved_run('a/model.yaml', digest)
        path = self.source / 'a/model.yaml'
        path.write_text(path.read_text() + '\ntrain: {seed: 999}\n')
        output = self.report()
        row = read_csv(output / 'summary.csv')[0]
        self.assertEqual(row['status'], 'unavailable')
        self.assertEqual(row['path'], '')
        output = self.report(use_snapshots=True)
        self.assertEqual(read_csv(output / 'summary.csv')[0]['status'], 'succeeded')
        self.assertEqual(len(list(output.glob('*.png'))), 4)
        self.report()  # Retire previously generated plots when results cease to qualify.
        self.assertEqual(len(list(output.glob('*.png'))), 0)

    def test_mixed_layout_and_subgroup_refresh(self):
        for name in ('root.yaml', 'a/model.yaml', 'b/deep/model.yaml'):
            digest = self.config(name)
            self.saved_run(name, digest)
        with patch('src.analysis.experiment_summary.plot_overall', return_value=[]):
            output = self.report()
            self.assertEqual(len(read_csv(output / 'summary.csv')), 3)
            self.assertTrue((output / 'direct/summary.csv').is_file())
            self.assertTrue((self.group / 'b/deep/comparison/summary.csv').is_file())
            with patch('src.analysis.experiment_summary.generate_flat_report') as refresh:
                self.report(subgroup='a')
                self.assertEqual(refresh.call_count, 1)
                self.assertEqual(refresh.call_args.args[0], self.group / 'a')

    def test_all_invalid_is_status_only_and_manual_bad_yaml_is_reported(self):
        self.config('a/model.yaml')
        (self.source / 'a/model.yaml').write_text('[')
        output = self.report()
        self.assertEqual(read_csv(output / 'summary.csv')[0]['status'], 'invalid')
        self.assertEqual(len(list(output.glob('*.png'))), 0)

    def test_subgroup_and_global_plot_errors_are_recorded(self):
        digest = self.config('a/model.yaml')
        self.saved_run('a/model.yaml', digest)
        with patch('src.analysis.experiment_summary.generate_flat_report', side_effect=RuntimeError('local plot')), \
             patch('src.analysis.experiment_summary.plot_overall', side_effect=RuntimeError('global plot')):
            output = self.report()
        self.assertEqual(len(read_csv(output / 'summary.csv')), 1)
        report = json.loads((output / 'report.json').read_text())
        self.assertEqual(len(report['report_errors']), 2)

    def test_missing_test_artifacts_fail_completion_validation(self):
        digest = self.config('a/model.yaml')
        run = self.saved_run('a/model.yaml', digest)
        config = load_config(self.source / 'a/model.yaml')
        validate_run_artifacts(run, config)
        (run / 'test-evaluation/epoch_2/test_metrics.csv').unlink()
        with self.assertRaises(FileNotFoundError):
            validate_run_artifacts(run, config)

    def test_moved_queue_paths_are_rebased(self):
        digest = self.config('a/model.yaml')
        run = self.saved_run('a/model.yaml', digest)
        self.state['attempts'][0]['run_dir'] = '/old/location/models/a/' + run.name
        self.save_state()
        _, state = queue_inventory(self.group, use_snapshots=True)
        self.assertEqual(state['attempts'][0]['run_dir'], str(run))

    def test_pagination_and_mixed_task_plot_separation(self):
        from src.analysis.experiment_summary import plot_overall
        runs = []
        for i in range(25):
            runs.append({'mode': 'multiclass', 'target': None, 'subgroup': 'a',
                         'label': f'a/model{i}', 'path': str(i), 'checkpoint': 'best.pt',
                         'epochs': {'0': '2'}, 'num_folds': 1, 'num_images': 1,
                         'metric_fold_counts': {}, 'history': [{'train_duration_seconds': 60}],
                         'scores': {'dice_loci': .7, 'dice_inoculum': .8, 'cldice_loci': .6},
                         'images': {'image': {'dice_loci': .7}}})
        messages = []
        with patch('matplotlib.figure.Figure.savefig'):
            artifacts = plot_overall(runs, self.group, messages)
            self.assertEqual(len(artifacts), 8)
            self.assertIn('metric_heatmap_02.png', artifacts)
            binary = dict(runs[0], mode='binary', target='loci', subgroup='b',
                          scores={'dice': .5, 'cldice': .6})
            artifacts = plot_overall([runs[0], binary], self.group, messages)
            self.assertEqual(len(artifacts), 8)
            self.assertIn('binary_loci_metric_heatmap.png', artifacts)
            self.assertTrue(any('Incompatible' in message for message in messages))

    def test_missing_metrics_and_membership_warn_without_fabricating_scores(self):
        a = self.config('a/model.yaml'); b = self.config('b/model.yaml')
        self.saved_run('a/model.yaml', a)
        other = self.saved_run('b/model.yaml', b)
        path = other / 'test-evaluation/epoch_2/test_metrics.csv'
        path.write_text(path.read_text().replace('one.png', 'different.png'))
        path = other / 'test-evaluation/checkpoint_comparison.csv'
        rows = read_csv(path)
        rows[0]['mean_cldice_loci'] = ''
        self.csv(path, rows)
        with patch('src.analysis.experiment_summary.plot_overall', return_value=[]):
            output = self.report()
        rows = read_csv(output / 'summary.csv')
        self.assertEqual(rows[1]['cldice_loci'], '')
        report = json.loads((output / 'report.json').read_text())
        self.assertTrue(any('membership' in item for item in report['warnings']))
        self.assertTrue(any('missing test metrics' in item for item in report['warnings']))

    def test_real_queue_continues_to_nested_test_evaluation_and_reports(self):
        import shutil
        import sys
        from src.utils.experiment_runner import run_queue

        self.config('a/fail.yaml')
        digest = self.config('b/model.yaml')
        template = self.saved_run('b/model.yaml', digest)
        template = Path(shutil.move(template, self.root / 'template'))
        def command(snapshot, run_dir):
            if snapshot.name == 'fail.yaml':
                return [sys.executable, '-c', 'raise SystemExit(7)']
            return [sys.executable, '-c',
                    'import shutil,sys; shutil.copytree(sys.argv[1], sys.argv[2])',
                    str(template), str(run_dir)]
        code = run_queue('models', root=self.root, validator=lambda *_: None,
                         command_builder=command)
        self.assertEqual(code, 1)
        state = json.loads((self.group / 'queue_state.json').read_text())
        self.assertEqual([a['status'] for a in state['attempts']], ['failed', 'succeeded'])
        rows = read_csv(self.group / 'comparison/summary.csv')
        self.assertEqual([r['status'] for r in rows], ['failed', 'succeeded'])
        self.assertEqual(float(rows[1]['dice_loci']), .7)
        self.assertTrue((self.group / 'b/comparison/cldice.png').is_file())


if __name__ == '__main__':
    unittest.main()

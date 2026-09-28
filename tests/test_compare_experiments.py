import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import yaml

from src.analysis.compare_experiments import generate_report, load_runs, loss_curve
from src.utils.experiment_runner import refresh_comparison


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.group = Path(self.temp.name)

    def fixture(self, name='5_perc', mode='multiclass', target='loci', folds=1):
        run = self.group / name
        run.mkdir()
        (run / 'config.yaml').write_text(yaml.safe_dump({
            'segmentation': {'mode': mode, 'target': target},
            'checkpointing': {'primary': 'loss', 'selections': {'loss': {'filename': 'best.pt'}}}}))
        (run / 'cv_summary.json').write_text('{}')
        (run / 'run_state.json').write_text('{"status":"complete"}')
        metrics = ['dice_loci', 'precision_loci', 'recall_loci', 'dice_inoculum',
                   'precision_inoculum', 'recall_inoculum', 'cldice_loci'] if mode == 'multiclass' else ['dice', 'precision', 'recall', 'cldice']
        comparisons = []
        for fold in range(folds):
            relative = f'test-evaluation/fold_{fold}/epoch_2'
            values = dict.fromkeys(metrics, 0.6 + fold * 0.2)
            comparisons.append({'fold': fold, 'checkpoint_name': 'best.pt', 'selection_epoch': 2,
                                'output_dir': f'/old/location/{name}/{relative}',
                                **{f'mean_{k}': v for k, v in values.items()}})
            write_csv(run / relative / 'test_metrics.csv', [
                {'source_id': 'image.tif', **values}, {'source_id': 'mean', **values}])
        write_csv(run / 'test-evaluation/checkpoint_comparison.csv', comparisons)
        write_csv(run / 'epoch_metrics.csv', [
            {'fold': 0, 'epoch': 1, 'train_loss': 0.7, 'val_loss': ''},
            {'fold': 0, 'epoch': 2, 'train_loss': 0.4, 'val_loss': 0.5}])
        return run

    def test_fold_means_primary_rebased_paths_and_mean_exclusion(self):
        self.fixture(folds=2)
        runs, report = load_runs(self.group)
        self.assertAlmostEqual(runs[0]['scores']['dice_loci'], 0.7)
        self.assertAlmostEqual(runs[0]['images']['image.tif']['dice_loci'], 0.7)
        self.assertEqual(runs[0]['num_images'], 1)
        self.assertEqual(runs[0]['metric_fold_counts']['dice_loci'], 2)
        self.assertEqual(report['warnings'], [])
        with self.assertRaisesRegex(ValueError, 'No completed'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            load_runs(self.group, 'missing.pt')

    def test_order_incomplete_and_membership(self):
        self.fixture('15_perc')
        run = self.fixture('5_perc')
        path = run / 'test-evaluation/fold_0/epoch_2/test_metrics.csv'
        path.write_text(path.read_text().replace('image.tif', 'other.tif'))
        incomplete = self.fixture('20_perc')
        (incomplete / 'run_state.json').write_text('{"status":"running"}')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            runs, report = load_runs(self.group)
        self.assertEqual([r['label'] for r in runs], ['5_perc', '15_perc'])
        self.assertEqual(len(report['excluded']), 1)
        self.assertTrue(any('membership' in w for w in report['warnings']))

    def test_repeated_attempts_have_distinct_labels(self):
        self.fixture('5_perc_20260918_000000_a')
        self.fixture('5_perc_20260918_000000_b')
        runs, _ = load_runs(self.group)
        self.assertEqual(len({r['label'] for r in runs}), 2)

    def test_losses_missing_epochs_and_fold_average(self):
        x, y = loss_curve([{'epoch': 1, 'train_loss': 0.2}, {'epoch': 1, 'train_loss': 0.4},
                           {'epoch': 3, 'train_loss': 0.1}], 'train_loss')
        self.assertEqual(x, [1, 2, 3])
        self.assertAlmostEqual(y[0], 0.3)
        self.assertNotEqual(y[1], y[1])

    def test_multiclass_artifacts(self):
        self.fixture()
        output = generate_report(self.group)
        self.assertEqual(len(list(output.glob('*.png'))), 5)
        report = json.loads((output / 'report.json').read_text())
        self.assertEqual(report['runs'][0]['checkpoint'], 'best.pt')

    def test_binary_and_mixed_targets(self):
        self.fixture(mode='binary')
        output = generate_report(self.group)
        self.assertEqual(len(list(output.glob('*.png'))), 4)
        self.fixture('other', target='inoculum', mode='binary')
        with self.assertRaisesRegex(ValueError, 'one segmentation mode'):
            load_runs(self.group)

    def test_reporting_failure_is_nonfatal(self):
        with patch('src.analysis.compare_experiments.generate_report', side_effect=RuntimeError('plot failed')):
            refresh_comparison(self.group)

    def test_missing_metric_warns_and_stays_missing(self):
        run = self.fixture()
        path = run / 'test-evaluation/checkpoint_comparison.csv'
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        rows[0]['mean_cldice_loci'] = ''
        write_csv(path, rows)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            runs, report = load_runs(self.group)
        self.assertTrue(any('missing test metrics: cldice_loci' in w for w in report['warnings']))
        self.assertEqual(runs[0]['metric_fold_counts']['cldice_loci'], 0)

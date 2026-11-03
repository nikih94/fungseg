from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from src.analysis.backfill_composites import backfill_group, backfill_run
from src.analysis.compare_experiments import (
    balanced_order, generate_report, load_runs, plot_balanced_ranking, read_csv,
    warn_composite_definitions, write_summary,
)
from src.metrics.composite import composite_score, evaluation_composites


def config():
    return {
        "segmentation": {"mode": "multiclass"},
        "validation": {"full_image": {"composite_metrics": {"balanced": {"weights": {
            "dice_loci_per_image": .4, "dice_inoculum_per_image": .2, "cldice_per_image": .4,
        }}}}},
        "checkpointing": {"primary": "balanced", "selections": {
            "balanced": {"filename": "best_balanced.pt"}}},
    }


class CompositeMetricTests(unittest.TestCase):
    def test_config_weights_validation_agreement_and_macro_alias(self):
        cfg = config()
        metrics = {"dice_loci": .6, "dice_inoculum": 1., "cldice_loci": .5,
                   "dice_macro_foreground": .6, "iou_macro_foreground": .3}
        actual = evaluation_composites(metrics, cfg)["balanced"]
        self.assertAlmostEqual(actual, .64)
        from src.engine.trainer import Trainer
        trainer = Trainer.__new__(Trainer)
        trainer.composite_metrics = cfg["validation"]["full_image"]["composite_metrics"]
        self.assertEqual(actual, trainer._composite_score("balanced", {
            "dice_loci_per_image": .6, "dice_inoculum_per_image": 1., "cldice_per_image": .5}))
        trainer.composite_metrics["balanced"]["weights"] = {"dice_per_image": 1.}
        self.assertEqual(evaluation_composites(metrics, cfg)["balanced"], .8)
        trainer.composite_metrics["balanced"]["weights"] = {"dice_macro_foreground_per_image": 1.}
        self.assertEqual(evaluation_composites(metrics, cfg)["balanced"], .6)

    def test_binary_and_unconfigured(self):
        cfg = config()
        cfg["segmentation"] = {"mode": "binary", "target": "loci"}
        cfg["validation"]["full_image"]["composite_metrics"]["balanced"]["weights"] = {
            "dice_per_image": .7, "cldice_loci_per_image": .3}
        self.assertAlmostEqual(evaluation_composites({"dice": .8, "cldice": .4}, cfg)["balanced"], .68)
        self.assertEqual(evaluation_composites({}, {}), {})

    def test_missing_and_nonfinite_components_fail(self):
        for value in (None, "", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluation_composites({"dice_loci": value, "dice_inoculum": 1., "cldice_loci": .5}, config())
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            composite_score("balanced", {"weights": {"missing": 1.}}, {})


class BackfillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.group = Path(temp.name)
        self.run = self.group / 'model'
        self.run.mkdir()

    def fixture(self, folds=2):
        (self.run / 'config.yaml').write_text(yaml.safe_dump(config()))
        root = self.run / 'test-evaluation'
        comparisons, fold_rows, monitors = [], [], []
        for fold in range(folds):
            folder = root / f'fold_{fold}' / 'epoch_2' if folds > 1 else root / 'epoch_2'
            folder.mkdir(parents=True)
            score = .2 if fold == 0 else .8
            metrics = {'dice_loci': score, 'dice_inoculum': score, 'cldice_loci': score}
            images = [{'source_id': f'image{i}', **metrics} for i in range(1 + 2 * fold)]
            write_summary(folder / 'test_metrics.csv', images + [{'source_id': 'mean', **metrics}])
            summary = {'checkpoint': 'original.pt', 'output_dir': str(folder), 'num_test_images': len(images),
                       'threshold': 'argmax', 'custom_metadata': 'preserve',
                       **{f'mean_{k}': v for k, v in metrics.items()}}
            (folder / 'summary.json').write_text(json.dumps(summary))
            base = {'fold': fold, **summary}
            fold_rows.append(base)
            for checkpoint in ('best_balanced.pt', 'best_loss.pt'):
                comparisons.append({**base, 'checkpoint_name': checkpoint, 'selection_epoch': 2,
                                    'shared_evaluation': True, 'selection_value': .123})
            if folds > 1:
                write_summary(root / f'fold_{fold}' / 'checkpoint_comparison.csv', comparisons[-2:])
        for name in ('best_balanced.pt', 'best_loss.pt'):
            monitors.append({'checkpoint_name': name, 'custom_metadata': 'preserve'})
        write_summary(root / 'checkpoint_comparison.csv', comparisons)
        write_summary(root / 'monitor_comparison_summary.csv', monitors)
        cross = {'folds': fold_rows, 'metrics': {}, 'num_folds': folds, 'custom_metadata': 'preserve'}
        if folds > 1:
            (root / 'summary.json').write_text(json.dumps(cross))
            write_summary(root / 'summary.csv', [{'metric': 'mean_dice_loci', 'mean': .5}])
            write_summary(root / 'fold_metrics.csv', fold_rows)
        cv = {'folds': [{'fold': f} for f in range(folds)],
              'test_evaluation': cross if folds > 1 else None,
              'checkpoint_test_comparison': monitors, 'custom_metadata': 'preserve'}
        (self.run / 'cv_summary.json').write_text(json.dumps(cv))
        return root

    def test_multifold_shared_evaluations_and_idempotence(self):
        root = self.fixture()
        self.assertEqual(backfill_run(self.run), 2)
        rows = read_csv(root / 'checkpoint_comparison.csv')
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(float(rows[0]['mean_balanced']), .2)
        self.assertEqual(rows[0]['selection_value'], '0.123')
        self.assertEqual(rows[0]['custom_metadata'], 'preserve')
        cross = json.loads((root / 'summary.json').read_text())
        self.assertAlmostEqual(cross['metrics']['mean_balanced']['mean'], .5)
        self.assertAlmostEqual(cross['metrics']['mean_balanced']['std'], .3)
        self.assertEqual(cross['metrics']['mean_balanced']['num_folds'], 2)
        cv = json.loads((self.run / 'cv_summary.json').read_text())
        self.assertEqual(cv['test_evaluation'], cross)
        self.assertAlmostEqual(cv['checkpoint_test_comparison'][0]['mean_balanced'], .5)
        self.assertAlmostEqual(float(read_csv(root / 'fold_1/checkpoint_comparison.csv')[0]['mean_balanced']), .8)
        before = {p: p.read_bytes() for p in self.run.rglob('*') if p.is_file()}
        backfill_run(self.run)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        with self.assertWarns(UserWarning):
            runs, _ = load_runs(self.group)
        self.assertAlmostEqual(runs[0]['scores']['balanced'], .5)
        self.assertEqual(runs[0]['metric_fold_counts']['balanced'], 2)
        self.assertAlmostEqual(runs[0]['images']['image0']['balanced'], .5)

    def test_single_fold_reports_and_provenance(self):
        root = self.fixture(folds=1)
        result = backfill_group(self.group)
        self.assertEqual(result, {'evaluations': 1, 'runs': 1, 'errors': []})
        self.assertFalse((root / 'summary.json').exists())
        output = generate_report(self.group)
        self.assertTrue((output / 'balanced_ranking.png').is_file())
        report = json.loads((output / 'report.json').read_text())
        self.assertIn('balanced_ranking.png', report['artifacts'])
        self.assertEqual(report['runs'][0]['composite_metrics'], config()['validation']['full_image']['composite_metrics'])
        self.assertAlmostEqual(float(read_csv(output / 'summary.csv')[0]['balanced']), .2)

    def test_future_cross_fold_and_checkpoint_aggregation(self):
        from src.train import build_cross_fold_test_summary, build_checkpoint_test_comparison
        records = [dict(fold=i, checkpoint="best.pt", output_dir="evaluation", num_test_images=n,
                        threshold="argmax", mean_balanced=value, checkpoint_name="best.pt",
                        selection_monitor="val_balanced", selection_mode="max",
                        selection_epoch=2, selection_value=.9)
                   for i, n, value in ((0, 1, .2), (1, 3, .8))]
        payload, _, _ = build_cross_fold_test_summary(records)
        self.assertAlmostEqual(payload['metrics']['mean_balanced']['mean'], .5)
        _, monitors = build_checkpoint_test_comparison(records)
        self.assertAlmostEqual(monitors[0]['mean_balanced'], .5)
        self.assertAlmostEqual(monitors[0]['mean_balanced_std'], .3)
        self.assertEqual(monitors[0]['mean_balanced_num_folds'], 2)

    def test_bad_second_evaluation_does_not_partially_update_run(self):
        root = self.fixture()
        path = root / 'fold_1/epoch_2/test_metrics.csv'
        path.write_text(path.read_text().replace('0.8', 'nan'))
        before = {p: p.read_bytes() for p in self.run.rglob('*') if p.is_file()}
        result = backfill_group(self.group)
        self.assertEqual(result['evaluations'], 0)
        self.assertIn('image0', result['errors'][0])
        self.assertEqual(before, {p: p.read_bytes() for p in before})


class BalancedRankingTests(unittest.TestCase):
    def test_order_pagination_and_missing_scores(self):
        runs = [{'label': f'model{i}', 'scores': {'balanced': i / 30}, 'subgroup': 'family'} for i in range(25)]
        runs += [{'label': 'tie', 'scores': {'balanced': .8}, 'subgroup': 'family'},
                 {'label': 'missing', 'scores': {}, 'subgroup': 'family'}]
        ordered = balanced_order(runs)
        self.assertEqual([r['label'] for r in ordered[:2]], ['model24', 'tie'])
        self.assertEqual(ordered[-1]['label'], 'missing')
        import matplotlib.pyplot  # Load pyplot before mocking Figure.savefig.
        pages = []
        def capture(fig, *_args, **_kwargs):
            pages.append([label.get_text() for label in fig.axes[0].get_yticklabels()])
        with patch('matplotlib.figure.Figure.savefig', autospec=True, side_effect=capture):
            artifacts = plot_balanced_ranking(runs, Path('/unused'), colors={'family': 'blue'})
        self.assertEqual(artifacts, ['balanced_ranking_01.png', 'balanced_ranking_02.png'])
        self.assertEqual(pages[0][0], '1. model24')
        self.assertEqual(pages[1][-1], '27. missing')

    def test_differing_weight_warning(self):
        runs = [{'composite_metrics': config()['validation']['full_image']['composite_metrics']}]
        runs.append(copy.deepcopy(runs[0]))
        messages = []
        warn_composite_definitions(runs, messages)
        self.assertEqual(messages, [])
        runs[1]['composite_metrics']['balanced']['weights'] = {'dice_per_image': 1.}
        warn_composite_definitions(runs, messages)
        self.assertIn('definitions differ', messages[0])

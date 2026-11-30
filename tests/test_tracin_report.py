"""Small analytical fixtures for CSV-first TracIn reporting."""
import tempfile
import unittest
from pathlib import Path

from src.analysis.tracin_reporting.tables import build_tables, labels_for, read_csv, write_csv
from src.analysis.tracin_reporting.plots import render


class TracinReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.analysis = self.root / 'analysis'
        self.metadata = self.root / 'metadata.csv'
        self.output = self.root / 'tables'
        write_csv(self.metadata, [dict(filename=n, strain=s, medium=m) for n, s, m in
                  [('a.tif', 'S1', 'M1'), ('b.tif', 'S2', 'M2'), ('v.tif', 'S1', 'M1')]])
        self.pairs = [dict(fold=0, training_source_id=n, validation_source_id='v.tif',
                          mean_influence=score, patch_pair_count=count)
                      for n, score, count in [('a.tif', 2, 100), ('b.tif', -1, 1)]]
        self.path = self.analysis / 'fold_0/image_pair_influence.csv'
        write_csv(self.path, self.pairs)
        write_csv(self.analysis / 'image_influence_summary.csv',
                  [dict(training_source_id=n, mean_influence=s, std_influence=0, contributing_folds=1)
                   for n, s in [('a.tif', 2), ('b.tif', -1)]])

    def build(self):
        return build_tables(self.analysis, self.metadata, self.output)

    def test_equal_image_weight_and_normalization(self):
        self.build()
        rows = read_csv(self.output / 'condition_by_validation.csv')
        self.assertAlmostEqual(float(rows[0]['normalized_mean']), 4/3)
        self.assertEqual(rows[1]['normalized_mean'], '')
        self.assertAlmostEqual(float(rows[3]['normalized_mean']), -2/3)
        self.assertEqual(read_csv(self.output / 'image_ranking.csv')[0]['mean_influence'], '2.0')

    def test_duplicate_and_nonfinite_pairs(self):
        for rows in [self.pairs + self.pairs[:1], [dict(self.pairs[0], mean_influence='nan'), self.pairs[1]]]:
            write_csv(self.path, rows)
            with self.assertRaises(ValueError):
                self.build()

    def test_overlap(self):
        write_csv(self.path, [dict(self.pairs[0], validation_source_id='a.tif'), self.pairs[1]])
        with self.assertRaises(ValueError):
            self.build()

    def test_metadata_and_summary_validation(self):
        write_csv(self.metadata, read_csv(self.metadata)[:2])
        with self.assertRaises(ValueError):
            self.build()

    def test_incomplete_matrix(self):
        write_csv(self.path, self.pairs + [dict(self.pairs[0], validation_source_id='w.tif')])
        write_csv(self.metadata, read_csv(self.metadata) + [dict(filename='w.tif', strain='S1', medium='M1')])
        with self.assertRaises(ValueError):
            self.build()

    def test_zero_reference(self):
        write_csv(self.path, [dict(r, mean_influence=0) for r in self.pairs])
        p = self.analysis / 'image_influence_summary.csv'
        write_csv(p, [dict(r, mean_influence=0) for r in read_csv(p)])
        self.build()
        self.assertTrue(all(r['normalized_mean'] == '' for r in read_csv(self.output / 'condition_by_validation.csv')))

    def test_label_collisions_are_stable(self):
        names = ['S M 48h x500 1.tif', 'S M 72h x500 1.tif']
        metadata = {n: dict(strain='S', medium='M') for n in names}
        labels = labels_for(names, metadata)
        self.assertEqual(len(set(labels.values())), 2)
        self.assertEqual(labels, labels_for(list(reversed(names)), metadata))

    def test_plots_use_only_exported_tables(self):
        self.build()
        self.path.unlink()
        render(self.output, self.root / 'figures')
        for name in ('image_ranking', 'matrix_fold_0', 'cross_condition_influence'):
            for ext in ('pdf', 'png', 'svg'):
                self.assertTrue((self.root / 'figures' / f'{name}.{ext}').stat().st_size > 0)

    def test_summary_mismatch(self):
        p = self.analysis / 'image_influence_summary.csv'
        write_csv(p, [dict(r, mean_influence=999) for r in read_csv(p)])
        with self.assertRaises(ValueError):
            self.build()

    def test_equal_fold_weight_and_population_sd(self):
        write_csv(self.analysis / 'fold_1/image_pair_influence.csv',
                  [dict(r, fold=1, mean_influence=float(r['mean_influence']) * 3) for r in self.pairs])
        p = self.analysis / 'image_influence_summary.csv'
        write_csv(p, [dict(r, mean_influence=float(r['mean_influence']) * 2,
                          std_influence=abs(float(r['mean_influence'])), contributing_folds=2)
                      for r in read_csv(p)])
        self.build()
        row = read_csv(self.output / 'image_ranking.csv')[0]
        self.assertEqual(float(row['mean_influence']), 4)
        self.assertEqual(float(row['std_influence']), 2)

from __future__ import annotations

import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import yaml

from src.data.training_setup import prepare_training_inputs
from src.utils.config import load_config


class TrainingSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for folder in ('images', 'loci', 'inoculum'):
            (self.root / folder).mkdir()
            for name in ('a.png', 'b.png', 'c.png'):
                Image.new('RGB' if folder == 'images' else 'L', (16, 16)).save(self.root / folder / name)
        self.csv = self.root / 'splits.csv'
        self.csv.write_text('filename,split\na.png,train\nb.png,validation\nc.png,test\n')
        self.path = self.root / 'config.yaml'
        self.path.write_text(yaml.safe_dump({
            'paths': {'images_dir': str(self.root / 'images'), 'mask_dirs': {
                'loci': str(self.root / 'loci'), 'inoculum': str(self.root / 'inoculum')}},
            'split': {'mode': 'csv', 'csv_path': str(self.csv)},
            'train': {'device': 'cpu'},
        }))
        self.config = load_config(self.path)
        self.logger = logging.getLogger('test_setup')

    def test_binary_and_multiclass_preserve_source_splits(self):
        for mode in ('binary', 'multiclass'):
            self.config['segmentation']['mode'] = mode
            inputs = prepare_training_inputs(self.config, self.logger)
            self.assertEqual(len(inputs.original_records), 3)
            split = inputs.splits[0]
            self.assertEqual(split.train_sources, ['a.png'])
            self.assertEqual(split.val_sources, ['b.png'])
            self.assertEqual(split.test_sources, ['c.png'])
            self.assertEqual(inputs.fives_patch_records, [])
            self.assertIsNone(inputs.soft_cldice_iterations)
        self.assertFalse((self.root / 'runs').exists())

    def test_invalid_split_and_iteration_metadata_fail(self):
        self.csv.write_text('filename,split\na.png,train\nb.png,validation\n')
        with self.assertRaises(ValueError):
            prepare_training_inputs(self.config, self.logger)
        self.config['loss']['iterations_csv'] = str(self.root / 'missing.csv')
        with self.assertRaises((ValueError, FileNotFoundError)):
            prepare_training_inputs(self.config, self.logger)

    def test_enabled_fives_uses_shared_validation(self):
        self.config['data']['use_fives'] = True
        with patch('src.data.training_setup.load_fives_training_records', side_effect=ValueError('invalid FIVES')):
            with self.assertRaisesRegex(ValueError, 'invalid FIVES'):
                prepare_training_inputs(self.config, self.logger)

    def test_explicit_run_dir_routes_and_persists_outputs(self):
        from src import train
        run = self.root / 'runs/group/job'
        class StopSetup(Exception):
            pass
        argv = ['train', '--config', str(self.path), '--run-dir', str(run)]
        with patch.object(sys, 'argv', argv), patch.object(train, 'prepare_training_inputs', side_effect=StopSetup):
            with self.assertRaises(StopSetup):
                train.main()
        saved = yaml.safe_load((run / 'config.yaml').read_text())
        self.assertEqual(saved['paths']['runs_dir'], str(run.parent))
        self.assertEqual(saved['paths']['outputs_dir'], str(run / 'outputs'))
        self.assertTrue((run / 'outputs' / saved['project']['name']).is_dir())
        # Explicit destinations never overwrite existing runs.
        with patch.object(sys, 'argv', argv):
            with self.assertRaises(FileExistsError):
                train.main()
        for handler in list(logging.getLogger('train').handlers):
            handler.close()
            logging.getLogger('train').removeHandler(handler)

    def test_train_cli_compatibility(self):
        from src.train import parse_args
        with patch.object(sys, 'argv', ['train', '--config', str(self.path)]):
            args = parse_args()
            self.assertIsNone(args.run_dir)
            self.assertIsNone(args.resume_run)
        with patch.object(sys, 'argv', ['train', '--resume-run', 'existing']):
            self.assertEqual(parse_args().resume_run, 'existing')
        with patch.object(sys, 'argv', ['train', '--resume-run', 'existing', '--run-dir', 'new']):
            with self.assertRaises(SystemExit) as error:
                parse_args()
            self.assertEqual(error.exception.code, 2)


    def test_obsolete_manual_split_is_rejected(self):
        from src.data.training_setup import build_splits
        self.config['split']['mode'] = 'train_val'
        with self.assertRaisesRegex(ValueError, 'Unsupported split mode'):
            build_splits(self.config, [])
        self.path.write_text(yaml.safe_dump({'split': {'mode': 'train_val'}}))
        with self.assertRaisesRegex(ValueError, 'removed'):
            load_config(self.path)

    def test_discovery_rejects_duplicate_image_required_and_optional_stems(self):
        from src.data.discovery import discover_image_mask_pairs, discover_image_mask_sets
        for folder in ('images', 'loci', 'inoculum'):
            with self.subTest(folder=folder):
                duplicate = self.root / folder / 'a.tif'
                Image.new('L', (16, 16)).save(duplicate)
                with self.assertRaisesRegex(ValueError, 'a.png.*a.tif'):
                    discover_image_mask_sets(self.root / 'images', {'loci': self.root / 'loci'},
                                             optional_mask_dirs={'inoculum': self.root / 'inoculum'})
                if folder != 'inoculum':
                    with self.assertRaisesRegex(ValueError, 'duplicate'):
                        discover_image_mask_pairs(self.root / 'images', self.root / 'loci', ['.png', '.tif'])
                duplicate.unlink()

    def test_training_warnings_name_excluded_and_optional_sources(self):
        self.config['segmentation']['mode'] = 'multiclass'
        Image.new('L', (8, 8)).save(self.root / 'loci' / 'bad.png')
        Image.new('RGB', (16, 16)).save(self.root / 'images' / 'bad.png')
        Image.new('L', (16, 16)).save(self.root / 'inoculum' / 'bad.png')
        Image.new('L', (16, 16)).save(self.root / 'loci' / 'orphan.png')
        (self.root / 'join').mkdir()
        Image.new('L', (8, 8)).save(self.root / 'join' / 'a.png')
        Image.new('L', (16, 16)).save(self.root / 'join' / 'optional_orphan.png')
        self.config['join_masks'].update(enabled=True, masks_dir=str(self.root / 'join'))
        with self.assertLogs(self.logger, level='WARNING') as captured:
            prepare_training_inputs(self.config, self.logger)
        self.assertIn('bad (loci)', ' '.join(captured.output))
        self.assertIn('orphan', ' '.join(captured.output))
        self.assertIn('a (join)', ' '.join(captured.output))
        self.assertIn('optional_orphan', ' '.join(captured.output))

    def test_completed_fold_resume_finishes_aggregation_without_training(self):
        import json
        from src import train
        from src.utils.io import save_csv, save_json
        run = self.root / 'resume'
        fold = run / 'fold_0'
        fold.mkdir(parents=True)
        self.config['paths']['runs_dir'] = str(self.root / 'runs')
        self.config['paths']['outputs_dir'] = str(self.root / 'outputs')
        self.config['test_evaluation']['enabled'] = False
        self.config['qualitative_evaluation']['enabled'] = False
        (run / 'config.yaml').write_text(yaml.safe_dump(self.config))
        inputs = prepare_training_inputs(self.config, self.logger)
        save_json(run / 'split_manifest.json', {'splits': train.split_manifest_rows(inputs.splits)})
        save_json(fold / 'metrics.json', {})
        for filename, _, _, _ in train.best_checkpoint_specs(self.config['checkpointing']):
            (fold / filename).touch()
        save_csv(run / 'fold_metrics.csv', [{'fold': 0, 'val_dice_per_image': 0.75}])
        with patch.object(sys, 'argv', ['train', '--resume-run', str(run)]), \
             patch.object(train, 'run_training_stage', side_effect=AssertionError('must not train')), \
             patch.object(train, 'build_static_patch_cache', side_effect=AssertionError('must not cache')):
            train.main()
        self.assertEqual(json.loads((run / 'cv_summary.json').read_text())['mean_dice_per_image'], 0.75)
        self.assertEqual(json.loads((run / 'run_state.json').read_text())['status'], 'complete')
        for handler in list(logging.getLogger('train').handlers):
            handler.close()
            logging.getLogger('train').removeHandler(handler)

    def test_single_fold_resume_removes_epoch_evaluation_artifacts(self):
        from src.utils.run_resume import clean_incomplete_folds
        for name in ('fold_0', 'test-evaluation/epoch_1'):
            (self.root / name).mkdir(parents=True)
        clean_incomplete_folds(self.root, 0, 1)
        self.assertFalse((self.root / 'test-evaluation').exists())
        for name in ('fold_0', 'fold_1', 'test-evaluation/fold_0', 'test-evaluation/fold_1'):
            (self.root / name).mkdir(parents=True)
        clean_incomplete_folds(self.root, 1, 2)
        self.assertTrue((self.root / 'test-evaluation/fold_0').exists())
        self.assertFalse((self.root / 'test-evaluation/fold_1').exists())


    def test_evaluation_uses_shared_cv_memberships(self):
        from src.data.training_setup import build_splits
        from src.inference.val_train_set_eval import resolve_train_validation_records
        inputs = prepare_training_inputs(self.config, self.logger)
        self.config['cv'].update(n_splits=2, shuffle_groups=True, random_state=19)
        for mode in ('kfold', 'csv_kfold'):
            self.config['split']['mode'] = mode
            expected, _ = build_splits(self.config, inputs.original_records)
            for index, split in enumerate(expected):
                train, val = resolve_train_validation_records(self.config, self.root / f'fold_{index}' / 'best.pt')
                self.assertEqual({record.source_id for record in train}, set(split.train_sources))
                self.assertEqual({record.source_id for record in val}, set(split.val_sources))
                self.assertFalse(set(split.test_sources) & {record.source_id for record in train + val})


if __name__ == '__main__':
    unittest.main()

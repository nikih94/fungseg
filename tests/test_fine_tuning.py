import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
import yaml

from src.fine_tuning.workflow import DEFAULTS, LociAdapter, discover_records, load_settings, run, split_records, task_config
from src.utils.config import DEFAULT_CONFIG, load_config
from src.losses.factory import build_loss
from src.patching import build_patch_records


class FineTuningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / 'images'
        self.masks = self.root / 'masks'
        self.images.mkdir()
        self.masks.mkdir()
        for stem in ('a', 'b', 'c'):
            Image.fromarray(np.full((16, 16, 3), 100, np.uint8)).save(self.images / f'{stem}.jpg')
            mask = np.zeros((16, 16), np.uint8)
            mask[4:12, 4:12] = 255
            Image.fromarray(mask).save(self.masks / f'GT_skeleton_{stem}.png')

    def records(self):
        return discover_records(self.images, self.masks, ['.jpg', '.png'])

    def test_split(self):
        records = self.records()
        train, test = split_records(records, 1, 42)
        self.assertEqual((train, test), split_records(list(reversed(records)), 1, 42))
        self.assertFalse({r.source_id for r in train} & {r.source_id for r in test})
        self.assertEqual(len(train), 1)
        for count in (0, 3, -1, True):
            with self.assertRaises(ValueError):
                split_records(records, count, 42)

    def test_invalid_pairs(self):
        path = self.masks / 'GT_skeleton_a.png'
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'missing masks'):
            self.records()
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(path)
        with self.assertRaisesRegex(ValueError, 'Dimension'):
            self.records()
        Image.fromarray(np.full((16, 16), 1, np.uint8)).save(path)
        with self.assertRaisesRegex(ValueError, 'binary mask'):
            self.records()
        Image.fromarray(np.zeros((16, 16), np.uint8)).save(path)
        Image.open(self.images / 'a.jpg').save(self.images / 'a.png')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.records()

    def test_adapter(self):
        base = nn.Conv2d(3, 3, 1)
        images = torch.randn(2, 3, 8, 8)
        logits = LociAdapter(base, True)(images)
        torch.testing.assert_close(logits.sigmoid(), base(images).softmax(1)[:, 1:2])
        logits.mean().backward()
        self.assertGreater(base.weight.grad.abs().sum().item(), 0)
        binary = nn.Conv2d(3, 1, 1)
        torch.testing.assert_close(LociAdapter(binary, False)(images), binary(images))

    def test_inoculum_rejected(self):
        config = deepcopy(DEFAULT_CONFIG)
        config['segmentation']['target'] = 'inoculum'
        with self.assertRaisesRegex(ValueError, 'inoculum'):
            task_config(config, {})

    def test_sparse_patch_and_loss_overrides(self):
        source = deepcopy(DEFAULT_CONFIG)
        source['patching'].update(patch_size=16, stride=16, min_foreground_pixels=128)
        source['patching']['train']['random_offset']['enabled'] = False
        source['loss'].update(iterations=140, iterations_csv='unused.csv')
        settings = {**DEFAULTS, 'soft_cldice_weight': 0.2, 'soft_cldice_iterations': 2}
        task, _ = task_config(source, settings)
        self.assertEqual(task['loss']['iterations'], 2)
        self.assertNotIn('iterations_csv', task['loss'])
        self.assertEqual(source['patching']['min_foreground_pixels'], 128)
        self.assertEqual(len(build_patch_records(self.records(), source['patching'], phase='train')), 0)
        self.assertEqual(len(build_patch_records(self.records(), task['patching'], phase='train')), 3)
        loss = build_loss(task['loss'])
        self.assertEqual(loss.soft_cldice.iterations, 2)
        logits = torch.randn(1, 1, 16, 16, requires_grad=True)
        target = torch.zeros_like(logits)
        target[:, :, 8, :] = 1
        value = loss(logits, target)
        value.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        task, _ = task_config(source, {**settings, 'soft_cldice_weight': 0})
        self.assertEqual(task['loss']['name'], 'bce_dice')
        self.assertEqual(task['loss']['bce_weight'], 0.5)
        task, _ = task_config(source, {**settings, 'filter_empty_patches': False})
        self.assertFalse(task['patching']['filter_empty_patches'])

    def test_override_validation(self):
        settings = dict(source_config=__file__, source_checkpoint=__file__,
                        image_dir=str(self.images), mask_dir=str(self.masks))
        path = self.root / 'settings.yaml'
        for key, value in [('min_foreground_pixels', -1), ('soft_cldice_iterations', 0),
                           ('soft_cldice_iterations', 1.5), ('soft_cldice_iterations', True),
                           ('filter_empty_patches', 'false'), ('soft_cldice_weight', -0.1),
                           ('soft_cldice_weight', 1.1), ('soft_cldice_weight', float('nan'))]:
            with self.subTest(key=key, value=value):
                path.write_text(yaml.safe_dump({**settings, key: value}))
                with self.assertRaises(ValueError):
                    load_settings(path)

    def test_cpu_workflow_and_reload(self):
        # Both output types exercise real datasets, training, stitching and persistence.
        for multiclass in (True, False):
            with self.subTest(multiclass=multiclass):
                config = deepcopy(DEFAULT_CONFIG)
                config['segmentation']['mode'] = 'multiclass' if multiclass else 'binary'
                config['model']['num_classes'] = 3 if multiclass else 1
                config['patching'].update(patch_size=16, stride=8, overlap=8)
                config['patching']['train']['random_offset']['enabled'] = False
                config['data']['image_size'] = None
                config['augmentations']['train'] = {}
                config['train']['use_tqdm'] = False
                source = self.root / 'source.yaml'
                source.write_text(yaml.safe_dump(config))
                base = nn.Conv2d(3, config['model']['num_classes'], 1)
                initial = {k: v.clone() for k, v in base.state_dict().items()}
                checkpoint = self.root / 'initial.pt'
                torch.save({'model_state_dict': initial}, checkpoint)
                settings = dict(source_config=str(source), source_checkpoint=str(checkpoint),
                                image_dir=str(self.images), mask_dir=str(self.masks), train_images=1,
                                epochs=1, device='cpu', batch_size=2, output_root=str(self.root / 'runs'),
                                soft_cldice_weight=0.2 if multiclass else 0, soft_cldice_iterations=2)
                settings_path = self.root / 'fine.yaml'
                settings_path.write_text(yaml.safe_dump(settings))
                with patch('src.fine_tuning.workflow.build_model', return_value=base):
                    output = run(settings_path)
                self.assertEqual(load_config(output / 'config.yaml')['model']['num_classes'], config['model']['num_classes'])
                saved = torch.load(output / 'final.pt', weights_only=False)
                reloaded = nn.Conv2d(3, config['model']['num_classes'], 1)
                reloaded.load_state_dict(saved['model_state_dict'], strict=True)
                self.assertTrue(any(not torch.equal(initial[k], v) for k, v in reloaded.state_dict().items()))
                import csv
                with (output / 'split_manifest.csv').open() as handle:
                    test_ids = {r['source_id'] for r in csv.DictReader(handle) if r['split'] == 'test'}
                for stage in ('before', 'after'):
                    with (output / stage / 'per_image_metrics.csv').open() as handle:
                        self.assertEqual(test_ids, {r['source_id'] for r in csv.DictReader(handle)})
                    self.assertEqual(len(list((output / stage / 'masks').glob('*.png'))), 2)
                self.assertTrue((output / 'comparison.json').is_file())


if __name__ == '__main__':
    unittest.main()

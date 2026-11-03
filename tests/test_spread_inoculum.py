from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import ConcatDataset
import yaml

from src.data.dataset import InoculumPreservingTransforms, SegmentationPatchDataset
from src.data.patch_cache import (
    CachedSegmentationPatchDataset, build_epoch_training_crop_records, build_static_patch_cache,
)
from src.data.sampling import InoculumBatchSampler
from src.patching import OriginalImageRecord, build_patch_records
from src.train import make_loader
from src.utils.config import load_config, config_for_persistence


def sampler(presence, size=4, repeat=True, epoch=1, fold=0, drop_last=False):
    return InoculumBatchSampler(presence, size, repeat, seed=17, fold_index=fold,
                               epoch=epoch, drop_last=drop_last)


class SpreadInoculumTests(unittest.TestCase):
    def test_batch_invariants_across_pool_sizes(self):
        for positives in range(13):
            for others in range(17):
                for size in range(1, 7):
                    for repeat in (False, True):
                        presence = [True] * positives + [False] * others
                        if size == 1 and repeat and positives and others:
                            with self.assertRaisesRegex(ValueError, 'batch_size=1'):
                                sampler(presence, size, repeat)
                            continue
                        planned = sampler(presence, size, repeat)
                        batches = list(planned)
                        counts = Counter(i for batch in batches for i in batch)
                        self.assertEqual(set(counts), set(range(len(presence))))
                        self.assertEqual(len(batches), len(planned))
                        self.assertTrue(all(0 < len(batch) <= size for batch in batches))
                        self.assertTrue(all(counts[i] == 1 for i in range(positives, len(presence))))
                        if not repeat:
                            self.assertTrue(all(count == 1 for count in counts.values()))
                        coverage = [sum(presence[i] for i in batch) for batch in batches]
                        if repeat and positives:
                            self.assertTrue(all(coverage))
                        if coverage:
                            self.assertLessEqual(max(coverage) - min(coverage), 1)
                        self.assertEqual(sum(bool(n) for n in coverage), planned.diagnostics['covered_batches'])
                        self.assertEqual(sum(counts.values()) - len(presence), planned.diagnostics['repetitions'])

    def test_minimal_repetition_and_replay(self):
        presence = [True, True] + [False] * 18
        first = sampler(presence)
        self.assertEqual(len(first), 6)
        self.assertEqual(first.diagnostics['repetitions'], 4)
        self.assertEqual(list(first), list(sampler(presence)))
        self.assertNotEqual(list(first), list(sampler(presence, epoch=2)))
        self.assertNotEqual(list(first), list(sampler(presence, fold=1)))
        counts = Counter(i for batch in first for i in batch if presence[i])
        self.assertEqual(counts, {0: 3, 1: 3})

    def test_drop_last_full_batches_coverage_and_diagnostics(self):
        for positives in range(13):
            for others in range(17):
                for size in range(1, 7):
                    for repeat in (False, True):
                        if size == 1 and repeat and positives and others:
                            continue
                        presence = [True] * positives + [False] * others
                        planned = sampler(presence, size, repeat, drop_last=True)
                        batches = list(planned)
                        counts = Counter(i for batch in batches for i in batch)
                        samples = sum(counts.values())
                        untrimmed = sum(len(batch) for batch in sampler(presence, size, repeat))
                        self.assertEqual(len(batches), untrimmed // size)
                        self.assertEqual(len(planned), len(batches))
                        self.assertTrue(all(len(batch) == size for batch in batches))
                        self.assertLessEqual(len(presence) - len(counts), size - 1)
                        self.assertTrue(all(counts[i] <= 1 for i in range(positives, len(presence))))
                        if not repeat:
                            self.assertTrue(all(count == 1 for count in counts.values()))
                        covered = sum(any(presence[i] for i in batch) for batch in batches)
                        if repeat and positives:
                            self.assertEqual(covered, len(batches))
                        self.assertEqual(planned.diagnostics['covered_batches'], covered)
                        self.assertEqual(planned.diagnostics['batches'], len(batches))
                        self.assertEqual(planned.diagnostics['repetitions'], samples - len(counts))
                        self.assertEqual(planned.diagnostics['dropped_patches'], untrimmed - samples)
                        self.assertEqual(batches, list(sampler(presence, size, repeat, drop_last=True)))

    def test_loader_with_auxiliary_dataset(self):
        dataset = ConcatDataset([torch.arange(9), torch.arange(9, 14)])
        planned = sampler([True] + [False] * 13)
        loader = make_loader(dataset, 4, 0, False, True, False, None, batch_sampler=planned)
        batches = [batch.tolist() for batch in loader]
        self.assertEqual(batches, list(planned))
        self.assertTrue(all(0 in batch for batch in batches))
        self.assertEqual(set(i for batch in batches for i in batch), set(range(14)))
        ordinary = make_loader(dataset, 4, 0, False, False, False, None)
        self.assertEqual([len(batch) for batch in ordinary], [4, 4, 4, 2])

    def test_augmentation_retry_fallback_and_non_inoculum(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        mask = np.ones((8, 8), dtype=np.uint8)
        mask[0, 0] = 2
        erased = {'image': torch.zeros(3, 2, 2), 'mask': torch.zeros(2, 2)}
        success = {'image': torch.zeros(3, 2, 2), 'mask': torch.full((2, 2), 2)}
        transform = Mock(side_effect=[erased, success])
        safe = InoculumPreservingTransforms(transform, 2, {})
        self.assertIs(safe(image=image, mask=mask), success)
        self.assertEqual(transform.call_count, 2)
        transform = Mock(return_value=erased)
        safe = InoculumPreservingTransforms(transform, 2, {})
        result = safe(image=image, mask=mask)
        self.assertEqual(transform.call_count, 3)
        self.assertEqual(tuple(result['image'].shape), (3, 2, 2))
        self.assertEqual(tuple(result['mask'].shape), (2, 2))
        self.assertEqual(result['mask'][0, 0], 2)
        self.assertTrue((result['mask'] == 1).any())
        self.assertTrue(torch.isfinite(result['image']).all())
        transform.reset_mock()
        safe(image=image, mask=np.ones_like(mask))
        self.assertEqual(transform.call_count, 1)
        safe.set_random_seed(123)
        transform.set_random_seed.assert_called_once_with(123)

    def test_epoch_loader_drop_last_cached_direct_and_no_inoculum(self):
        from src.data.dataset import get_val_transforms
        from src.data.training_setup import build_training_loader_factory

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = load_config('multiclass-config-segformer.yaml')
            config['data'].update(batch_size=3, num_workers=0, pin_memory=False, drop_last=True)
            config['patching'].update(patch_size=4, overlap=0, stride=4, filter_empty_patches=False)
            config['patching']['train']['random_offset']['enabled'] = False
            config['loss']['static_patch_iterations']['enabled'] = False
            paths = {name: root / f'{name}.png' for name in ('image', 'loci', 'inoculum')}
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(paths['image'])
            Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(paths['loci'])
            original = OriginalImageRecord('source', paths['image'], paths['loci'], 8, 8,
                                           {name: paths[name] for name in ('loci', 'inoculum')})
            for present in (True, False):
                mask = np.zeros((8, 8), dtype=np.uint8)
                if present:
                    mask[0, 0] = 255
                Image.fromarray(mask).save(paths['inoculum'])
                for cached in (False, True):
                    with self.subTest(present=present, cached=cached):
                        cache = (build_static_patch_cache([original], root / f'{present}-{cached}',
                            config['patching'], segmentation_mode='multiclass', merge_join_masks=False,
                            compute_soft_cldice_iterations=False, iteration_margin=0,
                            iteration_round_up_to=1) if cached else None)
                        logger = Mock()
                        try:
                            with patch('src.data.training_setup.get_train_transforms',
                                       return_value=get_val_transforms()):
                                loader = build_training_loader_factory(config, [original], ['source'],
                                    logger, static_cache=cache)(1)
                            batches = list(loader)
                            self.assertEqual(len(loader), 1)
                            self.assertEqual([len(batch['image']) for batch in batches], [3])
                            self.assertEqual(bool((batches[0]['mask'] == 2).any()), present)
                            diagnostics = logger.info.call_args.args[-1]
                            self.assertEqual(diagnostics['batches'], 1)
                            self.assertEqual(diagnostics['dropped_patches'], 2 if present else 1)
                            if not present:
                                self.assertIn('no inoculum crops', logger.warning.call_args.args[0])
                        finally:
                            if cache is not None:
                                cache.cleanup()

    def test_direct_and_cached_final_crop_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.zeros((12, 12, 3), dtype=np.uint8)
            loci = np.zeros((12, 12), dtype=np.uint8)
            loci[4:, :] = 255
            inoculum = np.zeros((12, 12), dtype=np.uint8)
            inoculum[0, 0] = inoculum[5, 5] = 255
            paths = {name: root / f'{name}.png' for name in ('image', 'loci', 'inoculum')}
            for name, array in [('image', image), ('loci', loci), ('inoculum', inoculum)]:
                Image.fromarray(array).save(paths[name])
            original = OriginalImageRecord('source', paths['image'], paths['loci'], 12, 12,
                                           {name: paths[name] for name in ('loci', 'inoculum')})
            cfg = {'patch_size': 4, 'overlap': 2, 'stride': 4, 'filter_empty_patches': False,
                   'mask_threshold': 127, 'min_foreground_pixels': 1,
                   'train': {'random_offset': {'enabled': True}, 'scaled_context': {'enabled': False}}}
            cache = build_static_patch_cache([original], root, cfg, segmentation_mode='multiclass',
                merge_join_masks=False, compute_soft_cldice_iterations=False,
                iteration_margin=0, iteration_round_up_to=1)
            try:
                for epoch in (1, 2, 3):
                    records = build_epoch_training_crop_records(cache, ['source'], cfg, epoch=epoch,
                        base_seed=7, fold_index=0, segmentation_mode='multiclass', merge_join_masks=False)
                    ds = CachedSegmentationPatchDataset(records, cache, None, 'multiclass', 127,
                                                       False, None, None, 0)
                    for i, record in enumerate(records):
                        self.assertEqual(record.has_inoculum, bool((ds[i]['mask'] == 2).any()))
                    self.assertTrue(any(r.has_inoculum for r in records))
                    self.assertTrue(any(not r.has_inoculum for r in records))
                    ds.cleanup()
                self.assertEqual(build_epoch_training_crop_records(cache, ['other-fold'], cfg,
                    epoch=1, base_seed=7, fold_index=0, segmentation_mode='multiclass',
                    merge_join_masks=False), [])
                for scaled in (False, True):
                    cfg['train']['scaled_context'] = {'enabled': scaled, 'probability': 1., 'max_scale': 2.}
                    records = build_patch_records([original], cfg, phase='train', epoch=1)
                    ds = SegmentationPatchDataset(records, 127, segmentation_mode='multiclass')
                    for i, record in enumerate(records):
                        self.assertEqual(record.has_inoculum, bool((ds[i]['mask'] == 2).any()))
            finally:
                cache.cleanup()

    def test_training_stage_batch_coverage_and_no_inoculum_warning(self):
        from src.data.dataset import get_val_transforms
        from src.data.folds import SplitDefinition
        from src.train import run_training_stage

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Conv2d(3, 4, 1)
                self.head = torch.nn.Conv2d(4, 3, 1)

            def forward(self, inputs):
                return self.head(self.encoder(inputs))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = load_config('multiclass-config-segformer.yaml')
            config['patching'].update(patch_size=4, overlap=2, stride=4, filter_empty_patches=False)
            config['patching']['train']['random_offset']['enabled'] = False
            config['data'].update(num_workers=0, batch_size=2, pin_memory=False)
            config['train'].update(epochs=1, mixed_precision=False, use_tqdm=False)
            config['scheduler'] = {'name': 'none'}
            config['early_stopping']['enabled'] = False
            config['loss']['iterations'] = 1
            config['loss']['static_patch_iterations']['enabled'] = False
            paths = {name: root / f'{name}.png' for name in ('image', 'loci', 'inoculum')}
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(paths['image'])
            Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(paths['loci'])
            original = OriginalImageRecord('source', paths['image'], paths['loci'], 8, 8,
                                           {name: paths[name] for name in ('loci', 'inoculum')})
            for present in (True, False):
                inoculum = np.zeros((8, 8), dtype=np.uint8)
                if present:
                    inoculum[0, 0] = 255
                Image.fromarray(inoculum).save(paths['inoculum'])
                for cached in (False, True):
                    run = root / f'run-{present}-{cached}'
                    cache = (build_static_patch_cache([original], run, config['patching'],
                        segmentation_mode='multiclass', merge_join_masks=False,
                        compute_soft_cldice_iterations=False, iteration_margin=0,
                        iteration_round_up_to=1) if cached else None)
                    logger = Mock()
                    batches = []
                    objective = torch.nn.CrossEntropyLoss()

                    class ObservedLoss(torch.nn.Module):
                        def forward(self, logits, targets):
                            batches.append(targets.detach().clone())
                            return objective(logits, targets)

                    try:
                        with patch('src.train.build_model', return_value=TinyModel()), \
                             patch('src.train.build_loss', return_value=ObservedLoss()), \
                             patch('src.data.training_setup.get_train_transforms', return_value=get_val_transforms()):
                            run_training_stage(config, [original], SplitDefinition(['source'], [], []),
                                run, torch.device('cpu'), logger, static_cache=cache, refit=True)
                        self.assertEqual(len(batches), 3 if present else 2)
                        if present:
                            self.assertTrue(all(bool((batch == 2).any()) for batch in batches))
                            logger.warning.assert_not_called()
                        else:
                            self.assertIn('no inoculum crops', logger.warning.call_args.args[0])
                    finally:
                        if cache is not None:
                            cache.cleanup()

    def test_config_defaults_validation_and_persistence(self):
        raw = yaml.safe_load(Path('multiclass-config-segformer.yaml').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            def read(value):
                path.write_text(yaml.safe_dump(value))
                return load_config(path)
            config = read(raw)
            self.assertEqual(config_for_persistence(config)['data']['spread_inoculum'],
                             {'enabled': True, 'allow_repetition': True})
            omitted = deepcopy(raw)
            omitted['data'].pop('spread_inoculum')
            self.assertEqual(read(omitted)['data']['spread_inoculum'],
                             {'enabled': False, 'allow_repetition': False})
            for invalid in (True, None, {'enabled': 'true'}, {'allow_repetition': 1}):
                changed = deepcopy(raw)
                changed['data']['spread_inoculum'] = invalid
                with self.assertRaisesRegex(ValueError, 'spread_inoculum'):
                    read(changed)
            changed = deepcopy(raw)
            changed['data']['drop_last'] = True
            self.assertTrue(config_for_persistence(read(changed))['data']['drop_last'])
            changed = deepcopy(raw)
            changed['data']['batch_size'] = 0
            with self.assertRaisesRegex(ValueError, 'spread_inoculum'):
                read(changed)
            changed = deepcopy(raw)
            changed['segmentation']['mode'] = 'binary'
            with self.assertRaisesRegex(ValueError, 'multiclass'):
                read(changed)

from __future__ import annotations

from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
import io
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

from src.analysis.model_complexity import CONFIGS, model_configs, parse_args
from src.analysis.training_memory import (
    ObservedTrainingLoader, benchmark_training_variant, empty_training_result,
    measure_training_epoch, prepare_training_benchmark, training_config,
)
from src.data.training_setup import build_training_loader_factory
from src.engine.trainer import Trainer, cleanup_dataloader_cache, shutdown_dataloader
from src.losses.factory import build_loss
from src.utils.config import load_config
from src.utils.seed import set_seed


class TrainingMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for folder in ('images', 'loci', 'inoculum'):
            (self.root / folder).mkdir()
            for index, name in enumerate(('a.png', 'b.png', 'c.png', 'd.png', 'e.png')):
                data = np.zeros((16, 16), dtype=np.uint8)
                data[2:12, 3:13] = 255
                if folder == 'images':
                    data = np.stack([data, np.full_like(data, 30 + index * 20), data], axis=-1)
                if folder == 'inoculum':
                    data[:] = 0
                    data[8:12, 8:12] = 255
                Image.fromarray(data).save(self.root / folder / name)
        (self.root / 'splits.csv').write_text(
            'filename,split\na.png,train\nb.png,train\nc.png,train\nd.png,validation\ne.png,test\n'
        )
        self.config_path = self.root / 'config.yaml'
        self.config_path.write_text(yaml.safe_dump({
            'paths': {'images_dir': str(self.root / 'images'), 'mask_dirs': {
                'loci': str(self.root / 'loci'), 'inoculum': str(self.root / 'inoculum')}},
            'split': {'mode': 'csv', 'csv_path': str(self.root / 'splits.csv')},
            'data': {'num_workers': 0, 'pin_memory': False, 'batch_size': 2,
                     'train_patch_cache': {'enabled': False}},
            'patching': {'patch_size': 16, 'stride': 16, 'overlap': 4,
                         'train': {'random_offset': {'enabled': False}}},
            'loss': {'name': 'bce_dice', 'iterations': 2},
            'train': {'use_tqdm': False, 'mixed_precision': False, 'grad_clip': 1.0},
        }))
        self.config = load_config(self.config_path)

    def trainer(self, device='cpu', amp=False):
        model = torch.nn.Conv2d(3, 1, 1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        trainer = Trainer(
            model=model, loss_fn=build_loss(self.config['loss']), optimizer=optimizer,
            scheduler=None, device=torch.device(device),
            train_config={**self.config['train'], 'mixed_precision': amp},
            loss_config=self.config['loss'], logger=logging.getLogger(__name__),
            fold_dir=self.root / 'unused', data_config=self.config['data'],
            checkpointing_config=self.config['checkpointing'], refit=True,
        )
        return trainer

    def batches(self):
        return DataLoader([
            {'image': torch.full((3, 16, 16), i / 3), 'mask': torch.ones(1, 16, 16)}
            for i in range(3)
        ], batch_size=2)

    def test_cli_validation_and_defaults(self):
        base = ['--config', str(self.config_path)]
        with patch('torch.cuda.is_available', return_value=False):
            args = parse_args(base)
            self.assertFalse(args.training_vram)
            self.assertIsNone(args.batch_size)
            for extra in (['--batch-size', '2'], ['--training-vram'], ['--patch-size', '0']):
                with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(base + extra)
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=1):
            args = parse_args(base + ['--training-vram', '--batch-size', '3'])
            self.assertEqual(args.batch_size, 3)
            for extra in (['--device', 'cpu'], ['--device', 'cuda:1'], ['--batch-size', '0']):
                with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(base + ['--training-vram'] + extra)

    def test_effective_recipe_and_resize(self):
        before = deepcopy(self.config)
        config = training_config(self.config, 32, 4)
        self.assertEqual(self.config, before)
        self.assertEqual(config['patching']['patch_size'], 32)
        self.assertEqual(config['data']['batch_size'], 4)
        self.assertEqual(config['train']['epochs'], 1)
        self.assertEqual(config['loss'], before['loss'])
        self.assertEqual(config['optimizer'], before['optimizer'])
        self.assertEqual(training_config(self.config, None, None)['data']['batch_size'], 2)
        self.config['data']['image_size'] = 8
        with self.assertRaisesRegex(ValueError, 'image_size'):
            training_config(self.config, None, None)
        self.assertEqual(training_config(self.config, 32, None)['data']['image_size'], 32)
        with self.assertRaises(ValueError):
            training_config(self.config, 32, -1)

    def test_model_config_precedence_does_not_change_training_recipe(self):
        base = load_config(CONFIGS['UNet++'])
        override = self.root / 'override.yaml'
        override.write_text(yaml.safe_dump({'model': {'name': 'segformer', 'encoder_name': 'mit_b2',
                                                      'decoder_dropout': 0.123},
                                             'data': {'batch_size': 999},
                                             'optimizer': {'lr': 99.0}}))
        configs = model_configs(base, {'SegFormer': override})
        self.assertEqual(configs['SegFormer']['decoder_dropout'], 0.123)
        self.assertEqual(configs['UNet++']['name'], base['model']['name'])
        recipe = training_config(base, None, 4)
        self.assertEqual(recipe['data']['batch_size'], 4)
        self.assertEqual(recipe['optimizer'], base['optimizer'])
        self.assertTrue(all(Path(path).is_file() for path in CONFIGS.values()))

    def test_real_loaders_preserve_split_and_replay_with_and_without_cache(self):
        for cached in (False, True):
            with self.subTest(cached=cached):
                self.config['data']['train_patch_cache']['enabled'] = cached
                with prepare_training_benchmark(self.config) as benchmark:
                    work_dir = benchmark.work_dir
                    if cached:
                        self.assertEqual({r.source_id for r in benchmark.cache.records}, {'a.png', 'b.png', 'c.png'})
                    runs = []
                    for _ in range(2):
                        set_seed(42)
                        factory = build_training_loader_factory(
                            self.config, benchmark.inputs.original_records,
                            benchmark.inputs.splits[0].train_sources, logging.getLogger(__name__),
                            static_cache=benchmark.cache,
                        )
                        loader = factory(1)
                        runs.append(list(loader))
                        shutdown_dataloader(loader)
                        cleanup_dataloader_cache(loader)
                    self.assertEqual([len(b['image']) for b in runs[0]], [2, 1])
                    self.assertEqual({source for b in runs[0] for source in b['source_id']}, {'a.png', 'b.png', 'c.png'})
                    for first, repeated in zip(*runs):
                        self.assertEqual(first['source_id'], repeated['source_id'])
                        torch.testing.assert_close(first['image'], repeated['image'])
                        torch.testing.assert_close(first['mask'], repeated['mask'])
                    self.assertEqual(benchmark.metadata['training_fold'], 0)
                    self.assertEqual(len(benchmark.metadata['training_source_fingerprint']), 64)
                self.assertFalse(work_dir.exists())

    def test_cached_multiclass_iterations_and_spreading(self):
        self.config['segmentation']['mode'] = 'multiclass'
        self.config['data']['train_patch_cache']['enabled'] = True
        self.config['data']['spread_inoculum']['enabled'] = True
        self.config['loss']['name'] = 'multiclass_adaptive_patch_ce_dice_loci_cldice'
        with prepare_training_benchmark(self.config) as benchmark:
            loader = build_training_loader_factory(
                self.config, benchmark.inputs.original_records, benchmark.inputs.splits[0].train_sources,
                logging.getLogger(__name__), static_cache=benchmark.cache,
            )(1)
            from src.data.sampling import InoculumBatchSampler
            self.assertIsInstance(loader.batch_sampler, InoculumBatchSampler)
            for batch in loader:
                self.assertIn('soft_cldice_iterations', batch)
                self.assertTrue((batch['mask'] == 2).any())
            cleanup_dataloader_cache(loader)

    def test_one_epoch_uses_optimizer_scaler_clipping_and_no_persistence(self):
        trainer = self.trainer()
        before = trainer.model.weight.detach().clone()
        result = empty_training_result()
        with patch.object(trainer, 'fit') as fit, patch.object(trainer, 'evaluate') as evaluate, \
             patch('src.engine.trainer.save_checkpoint') as save, \
             patch.object(trainer.scaler, 'step', wraps=trainer.scaler.step) as step, \
             patch.object(trainer.scaler, 'update', wraps=trainer.scaler.update) as update, \
             patch('torch.nn.utils.clip_grad_norm_', wraps=torch.nn.utils.clip_grad_norm_) as clip:
            trainer.train_one_epoch(ObservedTrainingLoader(self.batches(), 16, result))
            self.assertEqual(step.call_count, 2)
            self.assertEqual(update.call_count, 2)
            self.assertEqual(clip.call_count, 2)
            fit.assert_not_called()
            evaluate.assert_not_called()
            save.assert_not_called()
        self.assertFalse(torch.equal(before, trainer.model.weight))
        self.assertTrue(trainer.optimizer.state)
        self.assertEqual(result['training_completed_samples'], 3)
        self.assertEqual(result['training_min_batch_size'], 1)
        self.assertEqual(result['training_max_batch_size'], 2)
        self.assertEqual(result['training_input_shape'], '3x16x16')
        self.assertFalse((self.root / 'unused').exists())
        with self.assertRaisesRegex(ValueError, 'no batches'):
            trainer.train_one_epoch(DataLoader([]))

    def test_geometry_and_failed_batches_are_not_reported_as_completed(self):
        result = empty_training_result()
        with self.assertRaisesRegex(ValueError, 'Unexpected training input shape'):
            list(ObservedTrainingLoader(self.batches(), 32, result))
        self.assertEqual(result['training_completed_batches'], 0)
        iterator = iter(ObservedTrainingLoader(self.batches(), 16, result))
        next(iterator)
        iterator.close()  # Trainer failed on this batch before asking for the next.
        self.assertEqual(result['training_completed_batches'], 0)

    def test_measurement_reset_precedes_first_optimizer_step(self):
        trainer = self.trainer()
        events = []
        original_step = trainer.optimizer.step
        def step(*args, **kwargs):
            events.append('step')
            return original_step(*args, **kwargs)
        result = empty_training_result()
        with patch('torch.cuda.synchronize', side_effect=lambda *_: events.append('sync')), \
             patch('torch.cuda.empty_cache'), \
             patch('torch.cuda.reset_peak_memory_stats', side_effect=lambda *_: events.append('reset')), \
             patch('torch.cuda.max_memory_allocated', return_value=2**30), \
             patch('torch.cuda.max_memory_reserved', return_value=2 * 2**30), \
             patch.object(trainer.optimizer, 'step', side_effect=step):
            measure_training_epoch(trainer, self.batches(), 16, result)
        self.assertEqual(events, ['sync', 'reset', 'step', 'step', 'sync'])
        self.assertEqual(result['training_status'], 'ok')
        self.assertEqual(result['training_peak_allocated_gib'], 1.0)
        self.assertEqual(result['training_peak_reserved_gib'], 2.0)

    def test_spawned_worker_failure_returns_independent_result(self):
        # An unavailable device fails inside the real spawned interpreter, before any model download.
        with prepare_training_benchmark(self.config) as benchmark:
            result = benchmark_training_variant(benchmark, {}, torch.device('cuda:9999'))
            self.assertNotEqual(result['training_status'], 'ok')
            self.assertTrue(result['training_notes'])
            self.assertEqual(result['training_peak_allocated_gib'], '')
            self.assertEqual(result['training_completed_batches'], 0)
            self.assertEqual(list(benchmark.work_dir.glob('variant-*')), [])

    def test_cli_continues_after_training_oom_and_writes_each_row(self):
        from src.analysis.model_complexity import main, benchmark_variant, write_results, VARIANTS
        with prepare_training_benchmark(self.config) as benchmark:
            with patch('src.analysis.model_complexity.build_model', side_effect=ValueError('fixture')):
                base_row = benchmark_variant(VARIANTS[0], {}, 16, torch.device('cpu'))
            results = []
            for status in ('OOM', 'ok'):
                result = {**empty_training_result(), **benchmark.metadata, 'training_status': status}
                if status == 'ok':
                    result.update(training_peak_allocated_gib=0.5, training_peak_reserved_gib=0.75)
                results.append(result)
            args = parse_args(['--config', str(self.config_path), '--device', 'cpu'])
            args.training_vram = True
            args.output_dir = self.root / 'reports'
            with patch('src.analysis.model_complexity.parse_args', return_value=args), \
                 patch('src.analysis.model_complexity.VARIANTS', VARIANTS[:2]), \
                 patch('src.analysis.model_complexity.model_configs', return_value={'SegFormer': {}}), \
                 patch('src.analysis.model_complexity.benchmark_variant', side_effect=[dict(base_row), dict(base_row)]), \
                 patch('src.analysis.training_memory.prepare_training_benchmark', return_value=nullcontext(benchmark)), \
                 patch('src.analysis.training_memory.benchmark_training_variant', side_effect=results) as train, \
                 patch('src.analysis.model_complexity.write_results', wraps=write_results) as write, \
                 patch('builtins.print'):
                main()
            self.assertEqual(train.call_count, 2)
            self.assertEqual(write.call_count, 3)
            report = (args.output_dir / 'model_complexity.md').read_text()
            self.assertIn('One-epoch training', report)
            self.assertIn('OOM', report)
            self.assertIn('0.500', report)
            import csv
            with (args.output_dir / 'model_complexity.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r['training_status'] for r in rows], ['OOM', 'ok'])
            self.assertIn('peak_vram_gib', rows[0])
            self.assertEqual(json.loads(rows[0]['training_config'])['optimizer'], self.config['optimizer'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_spawned_worker_completes_real_cached_epoch(self):
        config = training_config(self.config, 32, 3)
        config['data']['train_patch_cache']['enabled'] = True
        config['data']['num_workers'] = 1
        config['data']['persistent_workers'] = True
        model = dict(name='unetplusplus_resnet18', encoder_name='resnet18', encoder_weights=None,
                     in_channels=3, num_classes=1, decoder_channels=[16, 8, 4, 2, 1])
        with prepare_training_benchmark(config) as benchmark:
            result = benchmark_training_variant(benchmark, model, torch.device('cuda'))
            self.assertEqual(result['training_status'], 'ok', result['training_notes'])
            self.assertEqual(result['training_completed_samples'], 3)
            self.assertEqual(result['training_completed_batches'], 1)
            self.assertEqual(result['training_input_shape'], '3x32x32')
            self.assertGreater(result['training_peak_allocated_gib'], 0)
            self.assertGreaterEqual(result['training_peak_reserved_gib'], result['training_peak_allocated_gib'])
            self.assertTrue(benchmark.cache.cache_dir.is_dir())
            self.assertEqual(list(benchmark.work_dir.glob('variant-*')), [])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_real_epoch_includes_optimizer_state(self):
        for amp in (False, True):
            with self.subTest(amp=amp):
                trainer = self.trainer('cuda', amp)
                result = empty_training_result()
                try:
                    measure_training_epoch(trainer, self.batches(), 16, result)
                    self.assertEqual(result['training_status'], 'ok')
                    self.assertEqual(result['training_completed_batches'], 2)
                    self.assertTrue(trainer.optimizer.state)
                    self.assertGreater(result['training_peak_allocated_gib'], 0)
                    self.assertGreaterEqual(result['training_peak_reserved_gib'], result['training_peak_allocated_gib'])
                finally:
                    del trainer
                    torch.cuda.empty_cache()


if __name__ == '__main__':
    unittest.main()

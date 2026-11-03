from contextlib import nullcontext, redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.analysis.model_complexity import parse_args, run_checkpoint_sweep, write_checkpoint_sweep
from src.analysis.training_memory import TrainingBenchmark, empty_training_result, measure_training_epoch
from src.utils.config import load_config


class SoftSkeletonSweepTests(unittest.TestCase):
    def test_cli_rejects_incompatible_options(self):
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=1):
            base = ['--config', 'multiclass-config-segformer.yaml', '--soft-skeleton-checkpoint-sweep', '10', '20', '30']
            self.assertEqual(parse_args(base).soft_skeleton_checkpoint_sweep, [10, 20, 30])
            for extra in [['--device', 'cpu'], ['--patch-size', '128'], ['--training-vram'],
                          ['--model-config', 'SegFormer=some.yaml'], ['--soft-skeleton-checkpoint-sweep', '0']]:
                with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(base + extra)

    def test_isolated_variants_continue_after_baseline_oom(self):
        config = load_config('multiclass-config-segformer.yaml')
        before = deepcopy(config)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            metadata = {'training_config': json.dumps(config), 'training_source_fingerprint': 'same-sources'}
            benchmark = TrainingBenchmark(config, None, object(), output, metadata)
            seen = []
            def worker(variant, model, device):
                self.assertEqual(model, config['model'])
                self.assertIs(variant.cache, benchmark.cache)
                seen.append(deepcopy(variant.config))
                result = empty_training_result()
                if len(seen) == 1:
                    result.update(training_status='OOM', training_notes='fixture OOM', training_elapsed_seconds=2,
                                  training_partial_peak_allocated_gib=9)
                else:
                    result.update(training_status='ok', training_complete=True, training_elapsed_seconds=4,
                                  training_peak_allocated_gib=3, training_peak_reserved_gib=4,
                                  training_completed_samples=8, training_samples_per_second=2)
                return {**result, **variant.metadata}
            with patch('src.analysis.training_memory.prepare_training_benchmark', return_value=nullcontext(benchmark)), \
                 patch('src.analysis.training_memory.benchmark_training_variant', side_effect=worker), \
                 patch('builtins.print'):
                rows = run_checkpoint_sweep(config, [10, 20, 30], torch.device('cuda'), output)
            self.assertEqual(len(rows), 4)
            self.assertEqual(config, before)
            for item in seen:
                item['loss'].pop('soft_skeleton_checkpointing')
            self.assertTrue(all(item == seen[0] for item in seen))
            self.assertTrue(all(row['elapsed_seconds_vs_baseline'] == '' for row in rows))
            self.assertEqual(rows[0]['training_samples_per_second'], '')
            for extension in ['csv', 'json', 'md']:
                self.assertTrue((output / f'soft_skeleton_checkpoint_sweep.{extension}').is_file())
            saved = json.loads((output / 'soft_skeleton_checkpoint_sweep.json').read_text())
            self.assertEqual([r['soft_skeleton_checkpointing']['iterations_per_checkpoint'] for r in saved], [10, 10, 20, 30])
            self.assertEqual(saved[0]['training_partial_peak_allocated_gib'], 9)

    def test_completed_baseline_ratios_exclude_partial_variants(self):
        baseline = {**empty_training_result(), 'variant': 'baseline', 'training_status': 'ok',
                    'training_complete': True, 'training_elapsed_seconds': 10,
                    'training_peak_allocated_gib': 8, 'training_peak_reserved_gib': 10}
        completed = {**baseline, 'variant': 'chunk-10', 'training_elapsed_seconds': 15,
                     'training_peak_allocated_gib': 4, 'training_peak_reserved_gib': 6}
        partial = {**empty_training_result(), 'variant': 'chunk-20', 'training_status': 'OOM'}
        with tempfile.TemporaryDirectory() as directory:
            rows = [baseline, completed, partial]
            write_checkpoint_sweep(rows, Path(directory))
        self.assertEqual(completed['elapsed_seconds_vs_baseline'], 1.5)
        self.assertEqual(completed['peak_allocated_gib_vs_baseline'], .5)
        self.assertEqual(completed['peak_reserved_gib_vs_baseline'], .6)
        self.assertEqual(partial['elapsed_seconds_vs_baseline'], '')

    def test_partial_oom_measurements_and_encountered_iterations(self):
        class FailingTrainer:
            device = torch.device('cuda')
            def train_one_epoch(self, loader):
                iterator = iter(loader)
                next(iterator)
                next(iterator)
                raise torch.cuda.OutOfMemoryError('fixture')
        batches = [{'image': torch.zeros(2, 3, 8, 8), 'mask': torch.zeros(2, 8, 8),
                    'soft_cldice_iterations': torch.tensor([10, 20])} for _ in range(2)]
        result = empty_training_result()
        with patch('torch.cuda.synchronize'), patch('torch.cuda.empty_cache'), \
             patch('torch.cuda.reset_peak_memory_stats'), \
             patch('torch.cuda.max_memory_allocated', return_value=2**30), \
             patch('torch.cuda.max_memory_reserved', return_value=2**31):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                measure_training_epoch(FailingTrainer(), batches, 8, result)
        self.assertEqual(result['training_completed_batches'], 1)
        self.assertEqual(result['training_iteration_counts'], {'10': 2, '20': 2})
        self.assertGreater(result['training_elapsed_seconds'], 0)
        self.assertEqual(result['training_partial_peak_allocated_gib'], 1)
        self.assertFalse(result['training_complete'])
        self.assertEqual(result['training_samples_per_second'], '')

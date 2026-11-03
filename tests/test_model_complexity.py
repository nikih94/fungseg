from pathlib import Path
import csv
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.analysis.model_complexity import (
    VARIANTS, benchmark_variant, model_configs, parameter_counts, profile_forward, write_results,
)
from src.models.factory import build_model
from src.utils.config import load_config


class ModelComplexityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_variants_shape_and_counts(self):
        configs = model_configs(load_config('experiments/all-model-eval/unet++/unetplusplus-resnet50.yaml'))
        for label, backbone, name, encoder in VARIANTS:
            with self.subTest(model=label, backbone=backbone):
                config = dict(configs[label], name=name, encoder_name=encoder, encoder_weights=None)
                model = build_model(config).eval()
                count, total, trainable = parameter_counts(model)
                self.assertGreater(count, 0)
                self.assertLess(count, total)
                self.assertGreater(trainable, 0)
                with torch.inference_mode():
                    self.assertEqual(tuple(model(torch.zeros(1, 3, 64, 64)).shape), (1, 3, 64, 64))
                del model

    def test_pretraining_and_error_exports(self):
        configs = model_configs(load_config('experiments/all-model-eval/unet++/unetplusplus-resnet50.yaml'))
        self.assertTrue(all(c['encoder_weights'] == 'imagenet' for c in configs.values()))
        rows = []
        for error, expected in [(ValueError('unsupported fixture'), 'unsupported'),
                                (torch.cuda.OutOfMemoryError('fixture'), 'OOM')]:
            with patch('src.analysis.model_complexity.build_model', side_effect=error) as builder:
                row = benchmark_variant(VARIANTS[0], configs['SegFormer'], 64, torch.device('cpu'))
            self.assertEqual(builder.call_args.args[0]['encoder_weights'], 'imagenet')
            self.assertEqual(row['status'], expected)
            rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_results(rows, output, 64, torch.device('cpu'))
            self.assertIn('FMA=1', (output / 'model_complexity.md').read_text())
            with (output / 'model_complexity.csv').open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)

    def test_profiler_convolution_convention(self):
        model = torch.nn.Conv2d(3, 4, 3, bias=False).eval()
        value, unsupported = profile_forward(model, torch.zeros(1, 3, 8, 8))
        self.assertAlmostEqual(value * 1e9, 4 * 6 * 6 * 3 * 3 * 3)
        self.assertEqual(unsupported, {})

    def test_successful_cpu_export(self):
        config = dict(name='unetplusplus', encoder_name='resnet18', encoder_weights=None,
                      in_channels=3, num_classes=3, decoder_channels=[32, 16, 8, 8, 8])
        row = benchmark_variant(('UNet++', 'ResNet18', 'unetplusplus', 'resnet18'),
                                config, 64, torch.device('cpu'))
        self.assertIsInstance(row['gflops'], float)
        self.assertGreater(row['gflops'], 0)
        self.assertEqual(row['peak_vram_gib'], 'N/A (CPU)')
        with tempfile.TemporaryDirectory() as directory:
            write_results([row], Path(directory), 64, torch.device('cpu'))
            self.assertTrue((Path(directory) / 'model_complexity.csv').is_file())
            self.assertTrue((Path(directory) / 'model_complexity.md').is_file())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_peak_measurement(self):
        from src.analysis.model_complexity import inference_peak
        model = torch.nn.Conv2d(3, 3, 1).cuda().eval()
        inputs = torch.zeros(1, 3, 32, 32, device='cuda')
        try:
            peak = inference_peak(model, inputs, 3)
            self.assertGreaterEqual(peak * 2**30, torch.cuda.memory_allocated())
            self.assertGreater(peak, 0)
        finally:
            del model, inputs
            torch.cuda.empty_cache()

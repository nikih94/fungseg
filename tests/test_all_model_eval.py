"""Architecture smoke checks for the independent all-model-eval experiments."""
from pathlib import Path
import gc
import unittest

import torch

from src.models.factory import build_model
from src.utils.config import config_for_persistence, load_config


class AllModelEvalTests(unittest.TestCase):
    def test_config_models_persistence_and_output_shapes(self):
        root = Path(__file__).resolve().parents[1] / 'experiments/all-model-eval'
        files = sorted(root.rglob('*.yaml'))
        self.assertEqual(len(files), 16)
        expected = {
            'segformer': {f'mit_b{i}' for i in range(4)},
            'deeplabV3+': {f'resnet{i}' for i in (18, 34, 50, 101)},
            'unet++': {f'resnet{i}' for i in (18, 34, 50, 101)},
            'hrnet': {f'hrnetv2_w{i}' for i in (18, 32, 40, 48)},
        }
        seen = {family: set() for family in expected}
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for path in files:
                with self.subTest(config=path.name):
                    config = load_config(path)
                    persisted = config_for_persistence(config)
                    encoder = persisted['model']['encoder_name']
                    seen[path.parent.name].add(encoder)
                    self.assertEqual(persisted['model']['num_classes'], 3)
                    self.assertEqual(persisted['model']['encoder_weights'], 'imagenet')
                    model_config = dict(persisted['model'], encoder_weights=None)
                    model = build_model(model_config).eval()
                    with torch.no_grad():
                        prediction = model(torch.randn(1, 3, 64, 64))
                    self.assertEqual(tuple(prediction.shape), (1, 3, 64, 64))
                    self.assertTrue(torch.isfinite(prediction).all())
                    del model, prediction
                    gc.collect()
        finally:
            torch.set_num_threads(previous)
        self.assertEqual(seen, expected)


if __name__ == '__main__':
    unittest.main()

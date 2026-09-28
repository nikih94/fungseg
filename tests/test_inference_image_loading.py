from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.inference import load_rgb_image


class InferenceImageLoadingTests(unittest.TestCase):
    def test_loads_uncompressed_16bit_tiff_as_scaled_rgb(self) -> None:
        source = np.array([[0, 256], [32768, 65535]], dtype=np.uint16)

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "raw_16bit.tif"
            Image.fromarray(source).save(image_path, compression="raw")
            loaded = load_rgb_image(image_path)

        expected_channel = (source >> 8).astype(np.uint8)
        expected = np.repeat(expected_channel[..., np.newaxis], 3, axis=2)
        np.testing.assert_array_equal(loaded, expected)


    def test_training_validation_and_tracin_share_rgb_decoder(self):
        from src.data import dataset, patch_cache
        from src.engine import trainer
        from src.analysis import tracin
        from src.utils.io import load_rgb_image as shared
        for module in (dataset, patch_cache, trainer, tracin):
            self.assertIs(module.load_rgb_image, shared)
        self.assertIs(load_rgb_image, shared)

    def test_resized_probabilities_restore_patch_geometry(self):
        import torch
        from torch.nn import functional as F
        from src.inference.core import predict_probabilities_on_image
        class GradientModel(torch.nn.Module):
            def forward(self, x):
                h, w = x.shape[-2:]
                ramp = torch.linspace(-2, 2, w).expand(1, 1, h, w)
                return torch.cat([ramp, -ramp, torch.zeros_like(ramp)], dim=1) if multiclass else ramp
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.png'
            for multiclass in (False, True):
                for image_size in (1, 2, 8):
                    with self.subTest(multiclass=multiclass, image_size=image_size):
                        Image.new('RGB', (3, 4)).save(path)
                        config = {'data': {'image_size': image_size}, 'patching': {'patch_size': 4, 'stride': 4},
                                  'segmentation': {'mode': 'multiclass' if multiclass else 'binary'}}
                        logits = GradientModel()(torch.zeros(1, 3, image_size, image_size))
                        probs = torch.softmax(logits, 1) if multiclass else torch.sigmoid(logits)
                        expected = F.interpolate(probs, (4, 4), mode='bilinear', align_corners=False)[0, :, :, :3].numpy()
                        actual = predict_probabilities_on_image(GradientModel(), path, config, torch.device('cpu'))
                        np.testing.assert_allclose(actual, expected if multiclass else expected[0], atol=1e-7)


    def test_tiff_pixels_match_dataset_both_caches_and_tracin(self):
        from src.data.dataset import SegmentationPatchDataset
        from src.data.patch_cache import build_static_patch_cache, build_static_validation_patch_cache
        from src.analysis.tracin import TracinPatch, _extract_patch_arrays, build_patch_cache
        from src.patching import OriginalImageRecord, PatchRecord
        source = np.array([[0, 256], [32768, 65535]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, mask = root / 'image.tif', root / 'mask.png'
            Image.fromarray(source).save(image, compression='raw')
            Image.new('L', (2, 2)).save(mask)
            expected = load_rgb_image(image)
            patch = PatchRecord('s', image, mask, 0, 0, 2)
            actual = SegmentationPatchDataset([patch], 127)[0]['image'].permute(1, 2, 0).numpy()
            np.testing.assert_allclose(actual, expected / 255.0, atol=1e-7)
            original = OriginalImageRecord('s', image, mask, 2, 2)
            geometry = {'patch_size': 2, 'overlap': 0, 'stride': 2, 'mask_threshold': 127}
            kwargs = dict(segmentation_mode='binary', merge_join_masks=False, compute_soft_cldice_iterations=False,
                          iteration_margin=10, iteration_round_up_to=10)
            for index, builder in enumerate((build_static_patch_cache, build_static_validation_patch_cache)):
                cache = builder([original], root / str(index), geometry, **kwargs)
                np.testing.assert_array_equal(np.load(cache.cache_dir / 'images.npy')[0], expected)
                cache.cleanup()
            named = {'loci': mask, 'inoculum': mask}
            tracin_patch = TracinPatch('p', 's', image, named, 0, 0, 2, 'background_only', 0, 0)
            config = {'patching': geometry, 'join_masks': {'enabled': False}}
            actual, _ = _extract_patch_arrays(tracin_patch, config)
            np.testing.assert_array_equal(actual, expected)
            cached, _ = build_patch_cache([tracin_patch], root / 'tracin', config)
            np.testing.assert_array_equal(np.load(cached)[0], expected)


if __name__ == "__main__":
    unittest.main()

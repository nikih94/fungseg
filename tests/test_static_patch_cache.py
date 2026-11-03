from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.data.patch_cache import (
    CachedSegmentationPatchDataset,
    build_epoch_training_crop_records,
    build_static_patch_cache,
    build_static_validation_patch_cache,
)
from src.patching import OriginalImageRecord


def patching_config(
    *,
    filter_empty: bool = False,
    background_percentage: float = 10.0,
) -> dict:
    return {
        "patch_size": 4,
        "overlap": 2,
        "stride": 4,
        "filter_empty_patches": filter_empty,
        "mask_threshold": 127,
        "min_foreground_pixels": 1,
        "train": {
            "random_offset": {
                "enabled": True,
                "max_fraction_of_patch": 0.5,
            },
            "background_only": {
                "enabled": True,
                "percentage_of_background": background_percentage,
            },
            "scaled_context": {"enabled": False},
        },
    }


def build_binary_cache(
    root: Path,
    image: np.ndarray,
    mask: np.ndarray,
    config: dict,
    *,
    iterations: bool = True,
):
    image_path, mask_path = root / "image.png", root / "mask.png"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    original = OriginalImageRecord(
        "image.png",
        image_path,
        mask_path,
        width=image.shape[1],
        height=image.shape[0],
    )
    return build_static_patch_cache(
        [original],
        root,
        config,
        segmentation_mode="binary",
        merge_join_masks=False,
        compute_soft_cldice_iterations=iterations,
        iteration_margin=10,
        iteration_round_up_to=10,
    )


class StaticPatchCacheTests(unittest.TestCase):
    def test_cache_geometry_epoch_randomization_and_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            yy, xx = np.indices((12, 12))
            image = np.stack(
                [
                    xx.astype(np.uint8),
                    yy.astype(np.uint8),
                    np.full((12, 12), 7, dtype=np.uint8),
                ],
                axis=-1,
            )
            mask = ((xx + yy) % 3 == 0).astype(np.uint8) * 255
            config = patching_config()
            cache = build_binary_cache(root, image, mask, config)
            first = build_epoch_training_crop_records(
                cache,
                ["image.png"],
                config,
                epoch=1,
                base_seed=9,
                fold_index=0,
                segmentation_mode="binary",
                merge_join_masks=False,
            )
            repeated = build_epoch_training_crop_records(
                cache,
                ["image.png"],
                config,
                epoch=1,
                base_seed=9,
                fold_index=0,
                segmentation_mode="binary",
                merge_join_masks=False,
            )
            second = build_epoch_training_crop_records(
                cache,
                ["image.png"],
                config,
                epoch=2,
                base_seed=9,
                fold_index=0,
                segmentation_mode="binary",
                merge_join_masks=False,
            )

            cached_images = np.load(
                cache.cache_dir / "images.npy", mmap_mode="r"
            )
            self.assertEqual(cached_images.shape[1:3], (6, 6))
            self.assertEqual(
                [(item.cache_index, item.x, item.y) for item in first],
                [(item.cache_index, item.x, item.y) for item in repeated],
            )
            self.assertNotEqual(
                [(item.x, item.y) for item in first],
                [(item.x, item.y) for item in second],
            )
            static_by_index = {
                record.cache_index: record for record in cache.records
            }
            for crop in first:
                static = static_by_index[crop.cache_index]
                final_x = max(0, static.source_width - crop.patch_size)
                final_y = max(0, static.source_height - crop.patch_size)
                if static.anchor_x in {0, final_x}:
                    self.assertEqual(crop.x, static.anchor_x)
                if static.anchor_y in {0, final_y}:
                    self.assertEqual(crop.y, static.anchor_y)
                self.assertGreaterEqual(crop.soft_cldice_iterations, 10)
                self.assertEqual(crop.soft_cldice_iterations % 10, 0)

            dataset = CachedSegmentationPatchDataset(
                first,
                cache,
                None,
                "binary",
                127,
                False,
                None,
                None,
                3,
            )
            with patch("src.data.patch_cache.Image.open") as open_mock:
                for index, crop in enumerate(first):
                    sample = dataset[index]
                    expected_image = torch.from_numpy(
                        image[
                            crop.y : crop.y + crop.patch_size,
                            crop.x : crop.x + crop.patch_size,
                        ].copy()
                    ).permute(2, 0, 1).float() / 255.0
                    expected_mask = torch.from_numpy(
                        (
                            mask[
                                crop.y : crop.y + crop.patch_size,
                                crop.x : crop.x + crop.patch_size,
                            ]
                            > 127
                        ).astype(np.float32)
                    ).unsqueeze(0)
                    self.assertTrue(
                        torch.equal(sample["image"], expected_image)
                    )
                    self.assertTrue(
                        torch.equal(sample["mask"], expected_mask)
                    )
                open_mock.assert_not_called()
            cache.cleanup()
            self.assertFalse((root / ".train_patch_cache").exists())

    def test_background_percentage_rounding_and_zero_minimum(self) -> None:
        for count, percentage, expected in ((4, 10, 1), (21, 10, 3), (4, 100, 4), (4, 0, 1)):
            for minimum in (0, 1):
                with self.subTest(count=count, percentage=percentage, minimum=minimum):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        root = Path(tmpdir)
                        config = patching_config(filter_empty=True, background_percentage=percentage)
                        config["min_foreground_pixels"] = minimum
                        config["train"]["random_offset"]["enabled"] = False
                        cache = build_binary_cache(
                            root, np.zeros((4, 4 * count, 3), dtype=np.uint8),
                            np.zeros((4, 4 * count), dtype=np.uint8), config,
                            iterations=False,
                        )
                        records = build_epoch_training_crop_records(
                            cache, ["image.png"], config, epoch=1, base_seed=4,
                            fold_index=0, segmentation_mode="binary", merge_join_masks=False,
                        )
                        self.assertEqual(len(records), expected)
                        self.assertTrue(all(record.is_background_only for record in records))
                        cache.cleanup()

    def test_final_crop_controls_filter_and_background_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image = np.zeros((20, 20, 3), dtype=np.uint8)
            mask = np.ones((20, 20), dtype=np.uint8) * 255
            mask[:4] = 0
            config = patching_config(filter_empty=True)
            config["train"]["random_offset"]["enabled"] = False
            cache = build_binary_cache(
                root, image, mask, config, iterations=False
            )
            records = build_epoch_training_crop_records(
                cache,
                ["image.png"],
                config,
                epoch=1,
                base_seed=4,
                fold_index=0,
                segmentation_mode="binary",
                merge_join_masks=False,
            )
            self.assertEqual(
                sum(not item.is_background_only for item in records), 20
            )
            self.assertEqual(
                sum(item.is_background_only for item in records), 1
            )

            cache.cleanup()
            mask[:] = 0
            mask[4:6] = 255
            cache = build_binary_cache(root, image, mask, config)
            config["train"]["background_only"]["enabled"] = False
            records = build_epoch_training_crop_records(
                cache,
                ["image.png"],
                config,
                epoch=1,
                base_seed=4,
                fold_index=0,
                segmentation_mode="binary",
                merge_join_masks=False,
            )
            self.assertGreater(cache.records[0].soft_cldice_iterations, 0)
            self.assertFalse(
                any(item.cache_index == 0 for item in records)
            )
            cache.cleanup()

    def test_validation_cache_uses_exact_grid_and_adaptive_iterations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            yy, xx = np.indices((6, 6))
            image = np.stack(
                [
                    xx.astype(np.uint8),
                    yy.astype(np.uint8),
                    np.full((6, 6), 9, dtype=np.uint8),
                ],
                axis=-1,
            )
            mask = np.zeros((6, 6), dtype=np.uint8)
            mask[2:4, 1:5] = 255
            image_path = root / "image.png"
            mask_path = root / "mask.png"
            Image.fromarray(image).save(image_path)
            Image.fromarray(mask).save(mask_path)
            original = OriginalImageRecord(
                "image.png", image_path, mask_path, 6, 6
            )
            config = patching_config()
            config["stride"] = 2

            cache = build_static_validation_patch_cache(
                [original],
                root,
                config,
                segmentation_mode="binary",
                merge_join_masks=False,
                compute_soft_cldice_iterations=True,
                iteration_margin=4,
                iteration_round_up_to=2,
            )

            self.assertEqual(
                [(item.x, item.y) for item in cache.records],
                [(0, 0), (2, 0), (0, 2), (2, 2)],
            )
            images, targets = cache.arrays()
            self.assertEqual(targets.shape, (1, 4, 4))
            for record in cache.records:
                np.testing.assert_array_equal(
                    images[record.cache_index],
                    image[
                        record.y : record.y + 4,
                        record.x : record.x + 4,
                    ],
                )
                if record.loss_target_index is None:
                    self.assertIsNone(record.soft_cldice_iterations)
                    continue
                np.testing.assert_array_equal(
                    targets[record.loss_target_index],
                    (
                        mask[
                            record.y : record.y + 4,
                            record.x : record.x + 4,
                        ]
                        > 127
                    ).astype(np.uint8),
                )
                self.assertGreaterEqual(record.soft_cldice_iterations, 4)
                self.assertEqual(record.soft_cldice_iterations % 2, 0)
            np.testing.assert_array_equal(
                cache.full_target("image.png"), (mask > 127).astype(np.uint8)
            )
            cache.cleanup()
            self.assertFalse((root / ".validation_patch_cache").exists())

    def test_multiclass_masks_share_crop_and_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image = np.full((8, 8, 3), 64, dtype=np.uint8)
            loci = np.zeros((8, 8), dtype=np.uint8)
            inoculum = np.zeros((8, 8), dtype=np.uint8)
            join = np.zeros((8, 8), dtype=np.uint8)
            loci[1:4, 1:4] = 255
            inoculum[2:4, 2:4] = 255
            join[0, 3] = 255
            paths = {}
            for name, array in (
                ("image", image),
                ("loci", loci),
                ("inoculum", inoculum),
                ("join", join),
            ):
                paths[name] = root / f"{name}.png"
                Image.fromarray(array).save(paths[name])
            original = OriginalImageRecord(
                "image.png",
                paths["image"],
                paths["loci"],
                8,
                8,
                mask_paths={
                    name: paths[name]
                    for name in ("loci", "inoculum", "join")
                },
            )
            config = patching_config()
            config["train"]["random_offset"]["enabled"] = False
            cache = build_static_patch_cache(
                [original],
                root,
                config,
                segmentation_mode="multiclass",
                merge_join_masks=True,
                compute_soft_cldice_iterations=True,
                iteration_margin=10,
                iteration_round_up_to=10,
            )
            records = build_epoch_training_crop_records(
                cache,
                ["image.png"],
                config,
                epoch=1,
                base_seed=1,
                fold_index=0,
                segmentation_mode="multiclass",
                merge_join_masks=True,
            )
            dataset = CachedSegmentationPatchDataset(
                records,
                cache,
                None,
                "multiclass",
                127,
                True,
                None,
                None,
                3,
            )
            first = dataset[0]
            self.assertEqual(first["mask"].shape, (4, 4))
            self.assertEqual(int(first["mask"][0, 3]), 1)
            self.assertEqual(int(first["mask"][2, 2]), 2)
            self.assertEqual(first["overlap_pixels"], 4)
            cache.cleanup()

            validation_cache = build_static_validation_patch_cache(
                [original],
                root,
                config,
                segmentation_mode="multiclass",
                merge_join_masks=True,
                compute_soft_cldice_iterations=True,
                iteration_margin=4,
                iteration_round_up_to=2,
            )
            full_target = validation_cache.full_target("image.png")
            self.assertEqual(int(full_target[0, 3]), 1)
            self.assertEqual(int(full_target[2, 2]), 2)
            np.testing.assert_array_equal(
                validation_cache.full_join_mask("image.png"), join
            )
            validation_cache.cleanup()


class FinalCropIterationRegressionTests(unittest.TestCase):
    def test_crop_and_transformed_target_override_region_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.zeros((128, 128, 3), dtype=np.uint8)
            mask = np.zeros((128, 128), dtype=np.uint8)
            mask[32:96, :40] = 255
            paths = [root / name for name in ("image.png", "mask.png")]
            Image.fromarray(image).save(paths[0]); Image.fromarray(mask).save(paths[1])
            original = OriginalImageRecord("image", paths[0], paths[1], 128, 128)
            config = patching_config()
            config.update(patch_size=64, overlap=32, stride=32)
            config["train"]["random_offset"]["enabled"] = False
            cache = build_static_patch_cache(
                [original], root, config, segmentation_mode="binary",
                merge_join_masks=False, compute_soft_cldice_iterations=True,
                iteration_margin=0, iteration_round_up_to=1,
            )
            self.addCleanup(cache.cleanup)
            records = build_epoch_training_crop_records(
                cache, ["image"], config, epoch=1, base_seed=1, fold_index=0,
                segmentation_mode="binary", merge_join_masks=False,
            )
            crop = next(r for r in records if r.x == 0 and r.y == 32)
            self.assertEqual(cache.records[crop.cache_index].soft_cldice_iterations, 31)
            self.assertEqual(crop.soft_cldice_iterations, 39)
            dataset = CachedSegmentationPatchDataset([crop], cache, None, "binary", 127, False, None, None, 140)
            self.assertEqual(dataset[0]["soft_cldice_iterations"], 39)
            # A deterministic geometric transform widens the edge-touching slab.
            def widen(*, image, mask):
                mask = mask.copy(); mask[:, :50] = 1
                return {"image": torch.from_numpy(image.copy()).permute(2, 0, 1).float(),
                        "mask": torch.from_numpy(mask)}
            dataset.transforms = widen
            self.assertEqual(dataset[0]["soft_cldice_iterations"], 49)
            dataset.source_soft_cldice_iterations = {"image": 7}
            self.assertEqual(dataset[0]["soft_cldice_iterations"], 7)

    def test_multiclass_validation_and_tracin_receive_same_count(self):
        from src.analysis.tracin import (
            build_patch_manifest, load_tracin_config, TracinPatchDataset, TracinAdaptiveLoss,
        )
        from src.utils.config import load_config
        from src.engine.trainer import Trainer
        from src.data.dataset import get_val_transforms
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loci = np.zeros((64, 64), dtype=np.uint8); loci[:, :40] = 255
            paths = {}
            for name, array in (("image", np.zeros((64, 64, 3), dtype=np.uint8)),
                                ("loci", loci), ("inoculum", np.zeros_like(loci))):
                paths[name] = root / (name + ".png"); Image.fromarray(array).save(paths[name])
            original = OriginalImageRecord("image", paths["image"], paths["loci"], 64, 64,
                                           {n: paths[n] for n in ("loci", "inoculum")})
            geometry = {"patch_size": 64, "stride": 32, "mask_threshold": 127}
            cache = build_static_validation_patch_cache(
                [original], root, geometry, segmentation_mode="multiclass",
                merge_join_masks=False, compute_soft_cldice_iterations=True,
                iteration_margin=10, iteration_round_up_to=10,
            )
            self.addCleanup(cache.cleanup)
            self.assertEqual(cache.records[0].soft_cldice_iterations, 50)
            class RecordingLoss(torch.nn.Module):
                def forward(self, logits, targets, soft_cldice_iterations=None):
                    self.counts = soft_cldice_iterations.cpu().tolist()
                    return logits.sum() * 0
            trainer = Trainer.__new__(Trainer)
            trainer.model = torch.nn.Conv2d(3, 3, 1)
            trainer.loss_fn = RecordingLoss()
            trainer.device = torch.device("cpu")
            trainer.data_config = geometry
            trainer.val_original_records = [original]
            trainer.validation_patch_cache = cache
            trainer.segmentation_mode = "multiclass"
            trainer.class_names = {"loci": 1, "inoculum": 2}
            trainer.use_amp = trainer.use_tqdm = False
            trainer.composite_metrics = {}
            trainer._full_image_target_skeleton_cache = {}
            trainer.soft_cldice_foreground_only = False
            for size, expected in ((None, 50), (128, 90)):
                trainer.val_patch_transforms = get_val_transforms(size)
                trainer._evaluate_full_images(epoch=1, epochs=1)
                self.assertEqual(trainer.loss_fn.counts, [expected])
            trainer.soft_cldice_iterations = {"image": 7}
            trainer._evaluate_full_images(epoch=1, epochs=1)
            self.assertEqual(trainer.loss_fn.counts, [7])
            training = load_config("multiclass-config-segformer.yaml")
            training["patching"]["patch_size"] = 64
            # Exercise the shared training stage (ordinary and leave-one-out),
            # including batch collation and loss keyword propagation.
            from src.train import run_training_stage
            from src.data.folds import SplitDefinition
            from src.losses.factory import build_loss
            import logging
            training["patching"].update(overlap=32, stride=32, filter_empty_patches=False)
            training["data"].update(num_workers=0, batch_size=1)
            training["train"].update(epochs=1, mixed_precision=False, use_tqdm=False)
            training["scheduler"] = {"name": "none"}
            training["early_stopping"]["enabled"] = False
            training_cache = build_static_patch_cache(
                [original], root / "training", training["patching"],
                segmentation_mode="multiclass", merge_join_masks=False,
                compute_soft_cldice_iterations=True, iteration_margin=10,
                iteration_round_up_to=10,
            )
            self.addCleanup(training_cache.cleanup)
            class TinyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.encoder = torch.nn.Conv2d(3, 4, 1)
                    self.head = torch.nn.Conv2d(4, 3, 1)
                def forward(self, inputs):
                    return self.head(self.encoder(inputs))
            objective = build_loss(training["loss"])
            with patch("src.train.build_model", return_value=TinyModel()), \
                 patch("src.train.build_loss", return_value=objective), \
                 patch("src.data.training_setup.get_train_transforms", return_value=get_val_transforms()), \
                 patch.object(objective, "forward_with_components", wraps=objective.forward_with_components) as observed:
                run_training_stage(
                    training, [original], SplitDefinition(["image"], [], []),
                    root / "training", torch.device("cpu"), logging.getLogger("ast02"),
                    static_cache=training_cache, refit=True,
                )
            self.assertEqual(observed.call_args.kwargs["soft_cldice_iterations"].tolist(), [50])
            analysis = load_tracin_config("tracin-config.yaml")
            patches, _ = build_patch_manifest([original], training, analysis)
            self.assertEqual(patches[0].soft_cldice_iterations, 50)
            _, encoded = TracinPatchDataset(patches, training)[0]
            loss = RecordingLoss()
            TracinAdaptiveLoss(loss)(torch.zeros(1, 3, 64, 64), encoded[None])
            self.assertEqual(loss.counts, [50])


if __name__ == "__main__":
    unittest.main()

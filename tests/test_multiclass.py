from __future__ import annotations

import csv
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.data.dataset import SegmentationPatchDataset, compose_multiclass_mask
from src.data.discovery import discover_image_mask_sets
from src.inference import predict_probabilities_on_image
from src.losses.combined import (
    MulticlassAdaptivePatchLoss,
    MulticlassCEDiceLociCLDiceLoss,
)
from src.losses.factory import build_loss
from src.metrics.segmentation import join_region_metrics_from_masks, multiclass_metrics_from_masks
from src.models.factory import build_model
from src.patching import (
    OriginalImageRecord,
    PatchRecord,
    build_original_image_records,
    build_patch_records,
)
from src.inference.test_evaluation import (
    _JOIN_MASK_BOUNDARY_COLOR,
    _MULTICLASS_OVERLAY_COLORS,
    create_test_evaluation_overlay,
    resolve_test_records,
    run_test_evaluation,
)
from src.inference.qualitative_evaluation import CheckpointEntry, run_qualitative_evaluation
from src.utils.config import load_config


def save_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


ADAPTIVE_PATCH_WEIGHTS = {
    "background_only": {
        "cross_entropy": 1.0,
        "dice_loci": 0.0,
        "dice_inoculum": 0.0,
        "loci_cldice": 0.0,
    },
    "inoculum_only": {
        "cross_entropy": 0.5,
        "dice_loci": 0.0,
        "dice_inoculum": 0.5,
        "loci_cldice": 0.0,
    },
    "loci_only": {
        "cross_entropy": 0.25,
        "dice_loci": 0.5,
        "dice_inoculum": 0.0,
        "loci_cldice": 0.25,
    },
    "loci_and_inoculum": {
        "cross_entropy": 0.25,
        "dice_loci": 0.25,
        "dice_inoculum": 0.25,
        "loci_cldice": 0.25,
    },
}


class ConstantMulticlassModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = images.shape
        logits = torch.zeros((batch, 3, height, width), device=images.device)
        logits[:, 1] = 1.0
        logits[:, 2, : height // 2] = 2.0
        return logits


class MulticlassPipelineTests(unittest.TestCase):
    def test_discovers_complete_dimension_matched_triplets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.zeros((8, 10, 3), dtype=np.uint8)
            mask = np.zeros((8, 10), dtype=np.uint8)
            save_image(root / "images" / "ok.png", image)
            save_image(root / "loci" / "ok.png", mask)
            save_image(root / "inoculum" / "ok.png", mask)
            save_image(root / "images" / "missing.png", image)
            save_image(root / "loci" / "missing.png", mask)
            save_image(root / "images" / "bad.png", image)
            save_image(root / "loci" / "bad.png", mask)
            save_image(root / "inoculum" / "bad.png", np.zeros((7, 10), dtype=np.uint8))

            sets, diagnostics = discover_image_mask_sets(
                root / "images",
                {"loci": root / "loci", "inoculum": root / "inoculum"},
                [".png"],
            )
            self.assertEqual([item[0].stem for item in sets], ["ok"])
            self.assertEqual(diagnostics["missing_masks"]["inoculum"], ["missing"])
            self.assertEqual(diagnostics["dimension_mismatches"][0]["class"], "inoculum")

    def test_test_records_skip_multiclass_dimension_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.zeros((8, 10, 3), dtype=np.uint8)
            mask = np.zeros((8, 10), dtype=np.uint8)
            for stem in ["train", "val", "test", "bad"]:
                save_image(root / "images" / f"{stem}.png", image)
                save_image(root / "loci" / f"{stem}.png", mask)
                inoculum = mask if stem != "bad" else np.zeros((7, 10), dtype=np.uint8)
                save_image(root / "inoculum" / f"{stem}.png", inoculum)
            split_path = root / "splits.csv"
            split_path.write_text(
                (
                    "filename,split\ntrain.png,train\nval.png,validation\n"
                    "test.png,test\nbad.png,train\n"
                ),
                encoding="utf-8",
            )
            config = {
                "paths": {
                    "images_dir": str(root / "images"),
                    "mask_dirs": {
                        "loci": str(root / "loci"),
                        "inoculum": str(root / "inoculum"),
                    },
                },
                "segmentation": {"mode": "multiclass"},
                "data": {"image_extensions": [".png"]},
                "split": {"mode": "csv", "csv_path": str(split_path)},
            }

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                records = resolve_test_records(config)

        self.assertEqual([record.source_id for record in records], ["test.png"])
        warning_text = " ".join(str(item.message) for item in caught)
        self.assertIn("bad (inoculum)", warning_text)
        self.assertIn("bad.png", warning_text)

    def test_optional_join_masks_do_not_make_sources_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.zeros((6, 7, 3), dtype=np.uint8)
            mask = np.zeros((6, 7), dtype=np.uint8)
            for stem in ("with_join", "without_join"):
                save_image(root / "images" / f"{stem}.png", image)
                save_image(root / "loci" / f"{stem}.png", mask)
                save_image(root / "inoculum" / f"{stem}.png", mask)
            save_image(root / "join" / "with_join.png", mask)

            sets, diagnostics = discover_image_mask_sets(
                root / "images",
                {"loci": root / "loci", "inoculum": root / "inoculum"},
                [".png"],
                optional_mask_dirs={"join": root / "join"},
            )

        self.assertEqual([image_path.stem for image_path, _ in sets], ["with_join", "without_join"])
        self.assertIn("join", sets[0][1])
        self.assertNotIn("join", sets[1][1])
        self.assertEqual(diagnostics["optional_dimension_mismatches"], [])

    def test_test_records_load_join_masks_for_evaluation_only_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.zeros((4, 5, 3), dtype=np.uint8)
            mask = np.zeros((4, 5), dtype=np.uint8)
            for stem in ("train", "validation", "test"):
                save_image(root / "images" / f"{stem}.png", image)
                save_image(root / "loci" / f"{stem}.png", mask)
                save_image(root / "inoculum" / f"{stem}.png", mask)
            save_image(root / "join" / "test.png", mask)
            split_path = root / "splits.csv"
            split_path.write_text(
                "filename,split\n"
                "train.png,train\n"
                "validation.png,validation\n"
                "test.png,test\n",
                encoding="utf-8",
            )
            config = {
                "paths": {
                    "images_dir": str(root / "images"),
                    "mask_dirs": {
                        "loci": str(root / "loci"),
                        "inoculum": str(root / "inoculum"),
                    },
                },
                "segmentation": {"mode": "multiclass"},
                "data": {"image_extensions": [".png"]},
                "split": {"mode": "csv", "csv_path": str(split_path)},
                "join_masks": {
                    "enabled": False,
                    "masks_dir": str(root / "join"),
                    "merge_with_loci": False,
                    "evaluation_enabled": True,
                },
            }

            records = resolve_test_records(config)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].mask_paths["join"], root / "join" / "test.png")

    def test_join_masks_merge_into_loci_and_empty_metrics_are_undefined(self) -> None:
        loci = np.zeros((2, 3), dtype=np.uint8)
        inoculum = np.zeros((2, 3), dtype=np.uint8)
        inoculum[0, 0] = 255
        join = np.zeros((2, 3), dtype=np.uint8)
        join[0, :2] = 255
        target, _ = compose_multiclass_mask(
            loci, inoculum, join_mask=join, merge_join_masks=True
        )
        np.testing.assert_array_equal(
            target, np.array([[2, 1, 0], [0, 0, 0]], dtype=np.uint8)
        )
        prediction = torch.tensor([[2, 0, 0], [0, 0, 0]])
        metrics = join_region_metrics_from_masks(
            prediction, torch.from_numpy(target), torch.from_numpy(join > 127)
        )
        self.assertEqual(metrics["join_pixels"], 1)
        self.assertAlmostEqual(metrics["dice_join"], 0.0, places=5)
        self.assertAlmostEqual(metrics["iou_join"], 0.0, places=5)
        empty = join_region_metrics_from_masks(prediction, torch.from_numpy(target), None)
        self.assertEqual(empty, {"join_pixels": 0, "dice_join": None, "iou_join": None})

    def test_composition_precedence_and_overlap_diagnostics(self) -> None:
        loci = np.array([[255, 255], [0, 0]], dtype=np.uint8)
        inoculum = np.array([[255, 0], [255, 0]], dtype=np.uint8)
        target, diagnostics = compose_multiclass_mask(loci, inoculum)
        np.testing.assert_array_equal(target, np.array([[2, 1], [2, 0]], dtype=np.uint8))
        self.assertEqual(diagnostics["overlap_pixels"], 1)
        self.assertEqual(diagnostics["overlap_fraction"], 0.25)

    def test_union_filter_keeps_inoculum_only_patch_and_dataset_is_long_hw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.png"
            loci_path = root / "loci.png"
            inoculum_path = root / "inoculum.png"
            save_image(image_path, np.zeros((8, 8, 3), dtype=np.uint8))
            save_image(loci_path, np.zeros((8, 8), dtype=np.uint8))
            inoculum = np.zeros((8, 8), dtype=np.uint8)
            inoculum[:4, :4] = 255
            save_image(inoculum_path, inoculum)
            originals = build_original_image_records([
                (image_path, {"loci": loci_path, "inoculum": inoculum_path})
            ])
            records = build_patch_records(originals, {
                "patch_size": 8, "stride": 8, "filter_empty_patches": True,
                "mask_threshold": 127, "min_foreground_pixels": 1,
            })
            self.assertEqual(len(records), 1)
            sample = SegmentationPatchDataset(
                records, mask_threshold=127, segmentation_mode="multiclass"
            )[0]
            self.assertEqual(sample["mask"].shape, (8, 8))
            self.assertEqual(sample["mask"].dtype, torch.long)
            self.assertEqual(set(sample["mask"].unique().tolist()), {0, 2})

    def test_join_only_patch_is_kept_and_merged_for_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.png"
            loci_path = root / "loci.png"
            inoculum_path = root / "inoculum.png"
            join_path = root / "join.png"
            save_image(image_path, np.zeros((4, 4, 3), dtype=np.uint8))
            save_image(loci_path, np.zeros((4, 4), dtype=np.uint8))
            save_image(inoculum_path, np.zeros((4, 4), dtype=np.uint8))
            join = np.zeros((4, 4), dtype=np.uint8)
            join[1:3, 1:3] = 255
            save_image(join_path, join)
            originals = build_original_image_records([(image_path, {
                "loci": loci_path, "inoculum": inoculum_path, "join": join_path,
            })])
            records = build_patch_records(originals, {
                "patch_size": 4, "stride": 4, "filter_empty_patches": True,
                "mask_threshold": 127, "min_foreground_pixels": 1,
                "include_join_masks": True,
            })
            sample = SegmentationPatchDataset(
                records,
                mask_threshold=127,
                segmentation_mode="multiclass",
                merge_join_masks=True,
            )[0]

        self.assertEqual(len(records), 1)
        self.assertEqual(int((sample["mask"] == 1).sum().item()), 4)

    def test_unetplusplus_model_outputs_three_logits_per_pixel(self) -> None:
        model = build_model({
            "name": "unetplusplus_resnet34", "encoder_weights": None,
            "in_channels": 3, "num_classes": 3,
            "decoder_channels": [256, 128, 64, 32, 16],
            "decoder_normalization": "batchnorm",
            "decoder_attention_type": None,
        }).eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(output.shape, (1, 3, 64, 64))

    def test_multiclass_loss_components_are_finite_and_loci_target_drives_cldice(self) -> None:
        torch.manual_seed(4)
        logits = torch.randn(2, 3, 12, 12, requires_grad=True)
        targets = torch.zeros((2, 12, 12), dtype=torch.long)
        targets[:, 3:9, 5:7] = 1
        targets[:, :3, :3] = 2
        loss_fn = MulticlassCEDiceLociCLDiceLoss(iterations=3)
        parts = loss_fn.components(logits, targets)
        for value in parts.values():
            self.assertTrue(torch.isfinite(value))
        loss = loss_fn(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

        changed_non_loci = targets.clone()
        changed_non_loci[:, 9:, 9:] = 2
        parts_changed = loss_fn.components(logits.detach(), changed_non_loci)
        self.assertTrue(torch.equal(targets == 1, changed_non_loci == 1))
        self.assertAlmostEqual(
            parts["loci_cldice"].item(), parts_changed["loci_cldice"].item(), places=7
        )

    def test_adaptive_patch_loss_applies_each_patch_formula_before_batch_mean(self) -> None:
        torch.manual_seed(8)
        logits = torch.randn(4, 3, 4, 4, requires_grad=True)
        targets = torch.zeros(4, 4, 4, dtype=torch.long)
        targets[1, 0, 0] = 2
        targets[2, 1, 1] = 1
        targets[3, 1, 1] = 1
        targets[3, 2, 2] = 2
        iterations = torch.tensor([1, 2, 3, 7])
        loss_fn = MulticlassAdaptivePatchLoss(
            ADAPTIVE_PATCH_WEIGHTS, iterations=1
        )

        with patch(
            "src.losses.combined.soft_cldice_scores_from_probabilities",
            return_value=torch.tensor([0.2, 0.6]),
        ) as score_mock:
            total, parts = loss_fn.forward_with_components(
                logits, targets, soft_cldice_iterations=iterations
            )

        probabilities = torch.softmax(logits.float(), dim=1)
        ce = torch.nn.functional.cross_entropy(
            logits.float(), targets, reduction="none"
        ).reshape(4, -1).mean(dim=1)

        def dice_loss(class_id: int) -> torch.Tensor:
            prediction = probabilities[:, class_id].reshape(4, -1)
            target = (targets == class_id).float().reshape(4, -1)
            intersection = (prediction * target).sum(dim=1)
            denominator = prediction.sum(dim=1) + target.sum(dim=1)
            return 1.0 - (
                (2.0 * intersection + 1.0e-6)
                / (denominator + 1.0e-6)
            )

        expected_ce = (ce[0] + 0.5 * ce[1] + 0.25 * ce[2] + 0.25 * ce[3]) / 4
        expected_loci_dice = (0.5 * dice_loss(1)[2] + 0.25 * dice_loss(1)[3]) / 4
        expected_inoculum_dice = (
            0.5 * dice_loss(2)[1] + 0.25 * dice_loss(2)[3]
        ) / 4
        expected_loci_cldice = (0.25 * 0.8 + 0.25 * 0.4) / 4

        torch.testing.assert_close(parts["cross_entropy"], ce.mean())
        torch.testing.assert_close(parts["weighted_cross_entropy"], expected_ce)
        torch.testing.assert_close(parts["weighted_loci_dice"], expected_loci_dice)
        torch.testing.assert_close(
            parts["weighted_inoculum_dice"], expected_inoculum_dice
        )
        torch.testing.assert_close(
            parts["weighted_loci_cldice"],
            torch.tensor(expected_loci_cldice),
        )
        torch.testing.assert_close(
            total,
            expected_ce + expected_loci_dice
            + expected_inoculum_dice + expected_loci_cldice,
        )
        for patch_type in ADAPTIVE_PATCH_WEIGHTS:
            self.assertAlmostEqual(
                parts[f"patch_fraction_{patch_type}"].item(), 0.25
            )
        self.assertEqual(score_mock.call_args.args[0].shape[0], 2)
        self.assertEqual(
            score_mock.call_args.kwargs["iterations"].tolist(), [3, 7]
        )
        total.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[0].abs().sum().item(), 0.0)

    def test_multiclass_config_selects_valid_adaptive_patch_loss(self) -> None:
        config = load_config("multiclass-config.yaml")
        loss = build_loss(config["loss"])

        self.assertIsInstance(loss, MulticlassAdaptivePatchLoss)
        self.assertEqual(
            set(config["loss"]["patch_type_weights"]),
            set(ADAPTIVE_PATCH_WEIGHTS),
        )

    def test_fixed_loss_matches_explicit_formula_on_all_patch_types(self) -> None:
        from src.metrics.segmentation import soft_cldice_scores_from_probabilities
        from src.utils.config import config_for_persistence

        torch.manual_seed(17)
        config = load_config("multiclass-config-segformer.yaml")
        self.assertEqual(build_loss(config["loss"]).weighting, "adaptive")
        config["loss"]["weighting"] = "fixed"
        for weights in (
            dict.fromkeys(MulticlassAdaptivePatchLoss._TERMS[:4], 0.25),
            dict(zip(MulticlassAdaptivePatchLoss._TERMS[:4], (0.1, 0.2, 0.3, 0.4))),
        ):
            config["loss"]["fixed_weights"] = weights
            persisted = config_for_persistence(config)
            self.assertEqual(persisted["loss"]["fixed_weights"], weights)
            self.assertIn("patch_type_weights", persisted["loss"])
            loss_fn = build_loss(persisted["loss"])
            logits = torch.randn(4, 3, 8, 8, requires_grad=True)
            targets = torch.zeros(4, 8, 8, dtype=torch.long)
            targets[1, 1:4, 1:4] = 2
            targets[2:, 1:4, 1:4] = 1
            targets[3, 5:7, 5:7] = 2
            iterations = torch.tensor([1, 2, 3, 4])
            probabilities = logits.softmax(1)
            ce = torch.nn.functional.cross_entropy(logits, targets)
            dice = []
            for class_id in (1, 2):
                p = probabilities[:, class_id].flatten(1)
                y = (targets == class_id).float().flatten(1)
                dice.append((1 - (2 * (p * y).sum(1) + 1e-6)
                             / (p.sum(1) + y.sum(1) + 1e-6)).mean())
            cldice = (1 - soft_cldice_scores_from_probabilities(
                probabilities[:, 1:2], (targets == 1).float().unsqueeze(1),
                iterations=iterations, smooth=1.0,
            )).mean()
            expected = sum(w * term for w, term in zip(weights.values(), (ce, *dice, cldice)))
            actual, parts = loss_fn.forward_with_components(
                logits, targets, iterations,
                soft_cldice_sample_mask=torch.tensor([False, False, True, True]),
            )
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual, sum(v for k, v in parts.items() if k.startswith("weighted_")))
            grad = torch.autograd.grad(actual, logits, retain_graph=True)[0]
            torch.testing.assert_close(grad, torch.autograd.grad(expected, logits)[0])
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad.flatten(1).abs().sum(1) > 0).all())

    def test_fixed_loss_rejects_invalid_weights_and_selector(self) -> None:
        config = load_config("multiclass-config-segformer.yaml")["loss"]
        with self.assertRaisesRegex(ValueError, "weighting"):
            build_loss(dict(config, weighting="typo"))
        for weights in ({}, {"cross_entropy": 1.0},
                        dict.fromkeys(MulticlassAdaptivePatchLoss._TERMS, 0.5),
                        dict.fromkeys(MulticlassAdaptivePatchLoss._TERMS, float("nan")),
                        dict.fromkeys(MulticlassAdaptivePatchLoss._TERMS, -0.25)):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "fixed_weights"):
                build_loss(dict(config, weighting="fixed", fixed_weights=weights))

    def test_focal_formula_gradients_and_gamma_zero(self) -> None:
        torch.manual_seed(92)
        logits = torch.randn(4, 3, 5, 6, requires_grad=True)
        targets = torch.randint(0, 3, (4, 5, 6))
        rows = {name: dict.fromkeys(MulticlassAdaptivePatchLoss._TERMS, 0.0)
                for name in MulticlassAdaptivePatchLoss._PATCH_TYPES}
        for row in rows.values():
            row["focal"] = 1.0
        for gamma, alpha in ((0.0, None), (2.0, None), (2.0, [0.2, 0.3, 0.5])):
            with self.subTest(gamma=gamma, alpha=alpha):
                loss_fn = MulticlassAdaptivePatchLoss(rows, focal_gamma=gamma, focal_alpha=alpha)
                actual, parts = loss_fn.forward_with_components(logits, targets)
                pt = logits.softmax(1).gather(1, targets[:, None]).squeeze(1)
                expected = -(1 - pt).pow(gamma) * pt.log()
                if alpha is not None:
                    expected = expected * torch.tensor(alpha)[targets]
                expected = expected.mean()
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(parts["focal"], expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, logits, retain_graph=True)[0],
                    torch.autograd.grad(expected, logits, retain_graph=True)[0],
                )
                if gamma == 0:
                    torch.testing.assert_close(actual, torch.nn.functional.cross_entropy(logits, targets))

    def test_zero_weight_terms_are_not_computed(self) -> None:
        logits = torch.randn(4, 3, 4, 4, requires_grad=True)
        targets = torch.zeros(4, 4, 4, dtype=torch.long)
        targets[1] = 2
        targets[2] = 1
        targets[3, :2] = 1
        targets[3, 2:] = 2
        rows = {name: dict.fromkeys(MulticlassAdaptivePatchLoss._TERMS, 0.0)
                for name in MulticlassAdaptivePatchLoss._PATCH_TYPES}
        for row in rows.values():
            row["focal"] = 1.0
        for mode in ("adaptive", "fixed"):
            loss_fn = MulticlassAdaptivePatchLoss(rows, weighting=mode, fixed_weights=rows["background_only"])
            with patch("src.losses.combined.F.cross_entropy", side_effect=AssertionError("CE called")), \
                 patch.object(loss_fn, "_dice_losses", side_effect=AssertionError("Dice called")), \
                 patch("src.losses.combined.soft_cldice_scores_from_probabilities", side_effect=AssertionError("clDice called")), \
                 patch("src.losses.combined.torch.softmax", side_effect=AssertionError("overlap softmax called")):
                total, parts = loss_fn.forward_with_components(logits, targets)
                total.backward()
                self.assertEqual(parts["cross_entropy"].item(), 0.0)
        # Mixed rows must compute each classification loss only on enabled samples.
        rows["background_only"]["cross_entropy"] = 1.0
        rows["background_only"]["focal"] = 0.0
        loss_fn = MulticlassAdaptivePatchLoss(rows)
        with patch("src.losses.combined.F.cross_entropy", wraps=torch.nn.functional.cross_entropy) as ce, \
             patch.object(loss_fn, "_focal_losses", wraps=loss_fn._focal_losses) as focal:
            loss_fn(logits, targets)
            self.assertEqual(ce.call_args.args[0].shape[0], 1)
            self.assertEqual(focal.call_args.args[0].shape[0], 3)
        for row in rows.values():
            row["cross_entropy"], row["focal"] = 1.0, 0.0
        loss_fn = MulticlassAdaptivePatchLoss(rows)
        with patch.object(loss_fn, "_focal_losses", side_effect=AssertionError("focal called")):
            loss_fn(logits, targets)

    def test_focal_config_validation_and_extreme_logits(self) -> None:
        config = load_config("multiclass-config-segformer.yaml")
        from src.utils.config import config_for_persistence
        persisted = config_for_persistence(config)["loss"]
        self.assertEqual(persisted["focal_gamma"], 2.0)
        self.assertIsNone(persisted["focal_alpha"])
        for options in ({"focal_gamma": -1}, {"focal_gamma": float("nan")},
                        {"focal_alpha": 0.25}, {"focal_alpha": [1, 2]},
                        {"focal_alpha": [1, -1, 1]}, {"focal_alpha": [1, float("inf"), 1]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_loss(dict(persisted, **options))
        rows = {name: dict.fromkeys(MulticlassAdaptivePatchLoss._TERMS, 0.0)
                for name in MulticlassAdaptivePatchLoss._PATCH_TYPES}
        for row in rows.values():
            row["focal"] = 1.0
        logits = torch.tensor([[[[1000., -1000.]], [[-1000., 1000.]], [[0., 0.]]]], requires_grad=True)
        for gamma in (0.0, 0.5, 2.0):
            loss = MulticlassAdaptivePatchLoss(rows, focal_gamma=gamma)(
                logits, torch.zeros(1, 1, 2, dtype=torch.long)
            )
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_adaptive_patch_loss_rejects_zero_total_weights(self) -> None:
        invalid = {
            patch_type: dict(weights)
            for patch_type, weights in ADAPTIVE_PATCH_WEIGHTS.items()
        }
        invalid["background_only"]["cross_entropy"] = 0.0

        with self.assertRaisesRegex(ValueError, "positive total weight"):
            MulticlassAdaptivePatchLoss(invalid)

    def test_softmax_stitching_argmax_and_per_class_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "image.png"
            save_image(image_path, np.zeros((9, 11, 3), dtype=np.uint8))
            config = {
                "segmentation": {"mode": "multiclass"},
                "model": {"num_classes": 3},
                "data": {"image_size": None},
                "augmentations": {},
                "patching": {"patch_size": 8, "stride": 4},
            }
            probabilities = predict_probabilities_on_image(
                ConstantMulticlassModel(), image_path, config, torch.device("cpu")
            )
            self.assertEqual(probabilities.shape, (3, 9, 11))
            np.testing.assert_allclose(probabilities.sum(axis=0), 1.0, atol=1e-6)
            prediction = torch.from_numpy(probabilities.argmax(axis=0))
            metrics = multiclass_metrics_from_masks(prediction, prediction)
            self.assertAlmostEqual(metrics["dice_loci"], 1.0)
            self.assertAlmostEqual(metrics["dice_inoculum"], 1.0)
            self.assertAlmostEqual(metrics["dice_macro_foreground"], 1.0)

    def test_multiclass_test_evaluation_writes_argmax_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "test.png"
            loci_path = root / "loci.png"
            inoculum_path = root / "inoculum.png"
            join_path = root / "join.png"
            image = np.zeros((6, 7, 3), dtype=np.uint8)
            loci = np.zeros((6, 7), dtype=np.uint8)
            inoculum = np.zeros((6, 7), dtype=np.uint8)
            loci[2:, :3] = 255
            inoculum[:2, 4:] = 255
            join = np.zeros((6, 7), dtype=np.uint8)
            join[4:, 5:] = 255
            save_image(image_path, image)
            save_image(loci_path, loci)
            save_image(inoculum_path, inoculum)
            save_image(join_path, join)
            record = OriginalImageRecord(
                "test.png", image_path, loci_path, 7, 6,
                {"loci": loci_path, "inoculum": inoculum_path, "join": join_path},
            )
            target, _ = compose_multiclass_mask(
                loci, inoculum, join_mask=join, merge_join_masks=True
            )
            probabilities = np.eye(3, dtype=np.float32)[target].transpose(2, 0, 1)
            config = {
                "segmentation": {"mode": "multiclass"},
                "patching": {"patch_size": 4, "stride": 4, "mask_threshold": 127},
                "inference": {"decision": "argmax", "save_probabilities": True},
                "join_masks": {"enabled": True, "masks_dir": str(root), "merge_with_loci": True},
                "test_evaluation": {"threshold_sweep": False},
                "loss": {"cldice_smooth": 1.0},
            }
            config["validation"] = {"full_image": {"composite_metrics": {"balanced": {"weights": {
                "dice_loci_per_image": .4, "dice_inoculum_per_image": .2, "cldice_per_image": .4,
            }}}}}
            with patch("src.inference.test_evaluation.resolve_test_records", return_value=[record]):
                result = run_test_evaluation(
                    root / "best.pt", config, root / "evaluation", torch.device("cpu"),
                    model=torch.nn.Identity(),
                    predictor=lambda *_: probabilities,
                )
            self.assertAlmostEqual(result["mean_dice"], 1.0)
            self.assertAlmostEqual(result["mean_dice_join"], 1.0)
            self.assertAlmostEqual(result["mean_iou_join"], 1.0)
            self.assertEqual(result["num_join_images"], 1)
            self.assertEqual(result["threshold"], "argmax")
            with (root / "evaluation" / "test_metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for name in ("balanced", "f1_loci", "f1_inoculum", "precision_macro_foreground",
                         "recall_macro_foreground", "f1_macro_foreground"):
                self.assertAlmostEqual(result[f"mean_{name}"], 1.0)
                self.assertAlmostEqual(float(rows[0][name]), 1.0)
                self.assertAlmostEqual(float(rows[-1][name]), 1.0)
            for relative in (
                "masks/test_mask.png", "overlays/test_overlay.png",
                "probabilities/test_prob_loci.png",
                "probabilities/test_prob_inoculum.png",
                "test_metrics.csv", "threshold_metrics.csv",
                "multiclass_metrics.png", "summary.json",
            ):
                self.assertTrue((root / "evaluation" / relative).is_file(), relative)

    def test_evaluation_only_join_masks_do_not_change_ordinary_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "test.png"
            loci_path = root / "loci.png"
            inoculum_path = root / "inoculum.png"
            join_path = root / "join.png"
            image = np.zeros((4, 4, 3), dtype=np.uint8)
            empty_mask = np.zeros((4, 4), dtype=np.uint8)
            join = np.zeros((4, 4), dtype=np.uint8)
            join[1, 1] = 255
            save_image(image_path, image)
            save_image(loci_path, empty_mask)
            save_image(inoculum_path, empty_mask)
            save_image(join_path, join)
            record = OriginalImageRecord(
                "test.png",
                image_path,
                loci_path,
                4,
                4,
                {"loci": loci_path, "inoculum": inoculum_path, "join": join_path},
            )
            prediction = np.zeros((4, 4), dtype=np.uint8)
            prediction[1, 1] = 1
            probabilities = np.eye(3, dtype=np.float32)[prediction].transpose(2, 0, 1)
            config = {
                "segmentation": {"mode": "multiclass"},
                "patching": {"patch_size": 4, "stride": 4, "mask_threshold": 127},
                "inference": {"decision": "argmax", "save_probabilities": False},
                "join_masks": {
                    "enabled": False,
                    "masks_dir": str(root),
                    "merge_with_loci": False,
                    "evaluation_enabled": True,
                },
                "test_evaluation": {"threshold_sweep": False},
                "loss": {"cldice_smooth": 1.0},
            }

            with patch(
                "src.inference.test_evaluation.resolve_test_records",
                return_value=[record],
            ):
                result = run_test_evaluation(
                    root / "best.pt",
                    config,
                    root / "evaluation",
                    torch.device("cpu"),
                    model=torch.nn.Identity(),
                    predictor=lambda *_: probabilities,
                )

        self.assertLess(result["mean_dice_loci"], 1.0e-5)
        self.assertEqual(result["mean_join_pixels"], 1.0)
        self.assertAlmostEqual(result["mean_dice_join"], 1.0)
        self.assertAlmostEqual(result["mean_iou_join"], 1.0)
        self.assertEqual(result["num_join_images"], 1)


    def test_multiclass_overlay_marks_correct_and_wrong_class_overlap(self) -> None:
        image = np.zeros((2, 4, 3), dtype=np.uint8)
        target = np.array([[1, 2, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
        prediction = np.array([[1, 2, 2, 2], [0, 0, 0, 0]], dtype=np.uint8)

        overlay = create_test_evaluation_overlay(
            image, target, prediction, multiclass=True, include_legend=False
        )

        scale = 0.65
        np.testing.assert_array_equal(
            overlay[0, 0],
            (_MULTICLASS_OVERLAY_COLORS["Loci correct overlap"] * scale).astype(np.uint8),
        )
        np.testing.assert_array_equal(
            overlay[0, 1],
            (_MULTICLASS_OVERLAY_COLORS["Inoculum correct overlap"] * scale).astype(np.uint8),
        )
        np.testing.assert_array_equal(
            overlay[0, 2],
            (_MULTICLASS_OVERLAY_COLORS["Wrong-class overlap"] * scale).astype(np.uint8),
        )
        np.testing.assert_array_equal(
            overlay[0, 3],
            (_MULTICLASS_OVERLAY_COLORS["Inoculum prediction only"] * scale).astype(np.uint8),
        )

    def test_multiclass_overlay_marks_join_mask_boundary_in_red(self) -> None:
        image = np.zeros((5, 5, 3), dtype=np.uint8)
        target = np.ones((5, 5), dtype=np.uint8)
        join = np.ones((5, 5), dtype=np.uint8)

        overlay = create_test_evaluation_overlay(
            image,
            target,
            target,
            multiclass=True,
            join_mask=join,
            include_legend=False,
        )

        scale = 0.65
        correct_color = (
            _MULTICLASS_OVERLAY_COLORS["Loci correct overlap"] * scale
        ).astype(np.uint8)
        expected_boundary = (
            (1.0 - scale) * correct_color
            + scale * _JOIN_MASK_BOUNDARY_COLOR
        ).astype(np.uint8)
        np.testing.assert_array_equal(overlay[0, 2], expected_boundary)
        np.testing.assert_array_equal(overlay[2, 2], correct_color)

    def test_multiclass_config_uses_resnet50_encoder_and_join_masks(self) -> None:
        config = load_config("multiclass-config.yaml")

        self.assertEqual(config["model"]["name"], "unetplusplus_resnet50")
        self.assertEqual(config["model"]["encoder_name"], "resnet50")
        self.assertEqual(
            config["join_masks"],
            {
                "enabled": False,
                "masks_dir": "data/join_masks",
                "merge_with_loci": False,
                "evaluation_enabled": True,
            },
        )

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

    def test_multiclass_qualitative_evaluation_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "test.png"
            loci_path = root / "loci.png"
            inoculum_path = root / "inoculum.png"
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            loci = np.zeros((8, 8), dtype=np.uint8)
            inoculum = np.zeros((8, 8), dtype=np.uint8)
            loci[2:6, 2:4] = 255
            inoculum[:2, 5:] = 255
            save_image(image_path, image)
            save_image(loci_path, loci)
            save_image(inoculum_path, inoculum)
            target, _ = compose_multiclass_mask(loci, inoculum)
            probabilities = np.eye(3, dtype=np.float32)[target].transpose(2, 0, 1)
            config = {
                "segmentation": {"mode": "multiclass"},
                "model": {"num_classes": 3},
                "data": {"image_size": None},
                "augmentations": {},
                "patching": {"patch_size": 8, "stride": 8, "mask_threshold": 127},
                "train": {"device": "cpu", "mixed_precision": False},
                "inference": {"decision": "argmax", "save_probabilities": True},
                "qualitative_evaluation": {
                    "crop_patch_grid": [1, 1], "min_foreground_ratio": 0.1,
                    "max_foreground_ratio": 0.3, "selection_seed": 1,
                },
                "split": {"mode": "csv"},
            }
            entry = CheckpointEntry(
                fold=0, checkpoint="best.pt", path=root / "best.pt",
                reason="global_best", epoch=1, epoch_start=1, epoch_end=1,
                monitor="val_dice_macro_foreground", monitor_value=1.0,
            )
            output = root / "qualitative"
            with (
                patch("src.inference.qualitative_evaluation.load_config", return_value=config),
                patch(
                    "src.inference.qualitative_evaluation.resolve_qualitative_pairs",
                    return_value=(
                        [(image_path, {"loci": loci_path, "inoculum": inoculum_path})],
                        {"missing_masks": {}, "missing_images": {}},
                        "test",
                    ),
                ),
                patch("src.inference.qualitative_evaluation.discover_manifest_checkpoints", return_value=[entry]),
                patch("src.inference.qualitative_evaluation.build_model", return_value=torch.nn.Identity()),
                patch("src.inference.qualitative_evaluation.load_checkpoint"),
                patch("src.inference.qualitative_evaluation.predict_crop_probabilities", return_value=probabilities),
            ):
                result = run_qualitative_evaluation(
                    root, output_dir=output, crop_patch_grid=(1, 1),
                    min_foreground_ratio=0.1, max_foreground_ratio=0.3,
                    device_name="cpu",
                )
            self.assertFalse(result["skipped"])
            crop = result["selected_crops"][image_path.stem]
            self.assertEqual(crop.selection_reason, "in_range")
            self.assertAlmostEqual(crop.foreground_ratio, 14.0 / 64.0)
            self.assertTrue((output / "grids" / "test.png").is_file())
            self.assertTrue((output / "eval_metrics.csv").is_file())
            self.assertTrue((output / "selected_crops.csv").is_file())
            self.assertTrue((output / "summary.json").is_file())
            self.assertTrue(any((output / "masks").glob("*_mask.png")))
            self.assertEqual(len(list((output / "probabilities").glob("*.png"))), 2)


class LociTverskyTests(unittest.TestCase):
    @staticmethod
    def rows(weight: float = 1.0) -> dict:
        # Non-loci rows intentionally carry a nonzero weight to test the gate.
        return {name: dict(cross_entropy=0.0, dice_loci=0.0,
                           dice_inoculum=0.0, loci_cldice=0.0, tversky_loci=weight)
                for name in MulticlassAdaptivePatchLoss._PATCH_TYPES}

    @staticmethod
    def targets() -> torch.Tensor:
        targets = torch.zeros(4, 3, 4, dtype=torch.long)
        targets[1] = 2
        targets[2, :2] = 1
        targets[3, :1] = 1
        targets[3, 1:] = 2
        return targets

    def test_matches_smp_per_sample_and_gradients(self):
        from segmentation_models_pytorch.losses import TverskyLoss
        targets = self.targets()
        logits = torch.randn(4, 3, 3, 4, generator=torch.Generator().manual_seed(18),
                             requires_grad=True)
        reference = TverskyLoss(mode="multiclass", classes=[1],
                                alpha=.3, beta=.7, smooth=1e-6, eps=1e-7)
        for mode in ("adaptive", "fixed"):
            loss_fn = MulticlassAdaptivePatchLoss(
                self.rows(), weighting=mode, fixed_weights=self.rows()["loci_only"])
            actual, parts = loss_fn.forward_with_components(logits, targets)
            expected = sum(reference(logits[i:i+1], targets[i:i+1]) for i in (2, 3)) / 4
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(parts["loci_tversky"], expected)
            torch.testing.assert_close(parts["weighted_loci_tversky"], expected)
            grad = torch.autograd.grad(actual, logits, retain_graph=True)[0]
            ref_grad = torch.autograd.grad(expected, logits, retain_graph=True)[0]
            torch.testing.assert_close(grad, ref_grad)
            self.assertEqual(grad[:2].count_nonzero().item(), 0)
            self.assertGreater(grad[2:].abs().sum().item(), 0)
            singles = torch.stack([loss_fn(logits[i:i+1], targets[i:i+1]) for i in range(4)]).mean()
            torch.testing.assert_close(actual, singles)
            torch.testing.assert_close(
                grad, torch.autograd.grad(singles, logits, retain_graph=True)[0])

    def test_weighting_metrics_and_inoculum_is_negative_for_loci(self):
        from src.metrics.loss_components import loss_component_metrics
        targets = self.targets()
        logits = torch.randn(4, 3, 3, 4, requires_grad=True)
        rows = self.rows()
        for row in rows.values():
            row["cross_entropy"] = .4
        rows["loci_only"]["tversky_loci"] = .2
        rows["loci_and_inoculum"]["tversky_loci"] = .8
        config = {"name": "multiclass_adaptive_patch_ce_dice_loci_cldice",
                  "patch_type_weights": rows}
        loss_fn = build_loss(config)
        total, parts = loss_fn.forward_with_components(logits, targets)
        raw = loss_fn._tversky_losses(
            logits[2:].softmax(1)[:, 1:2], (targets[2:] == 1).float().unsqueeze(1))
        torch.testing.assert_close(parts["weighted_loci_tversky"], (.2 * raw[0] + .8 * raw[1]) / 4)
        torch.testing.assert_close(total, sum(v for k, v in parts.items() if k.startswith("weighted_")))
        metrics = loss_component_metrics(logits, targets, config)
        self.assertAlmostEqual(metrics["weighted_loci_tversky_loss"],
                               parts["weighted_loci_tversky"].item())
        changed = targets.clone()
        changed[changed == 2] = 0
        # On the mixed patch, class 2 and background are both non-loci pixels.
        torch.testing.assert_close(loss_fn(logits[3:], targets[3:]) - .4 * torch.nn.functional.cross_entropy(logits[3:], targets[3:]),
                                   4 * parts["weighted_loci_tversky"] - .2 * raw[0])
        torch.testing.assert_close(
            loss_fn._tversky_losses(logits[3:].softmax(1)[:, 1:2], (targets[3:] == 1).float().unsqueeze(1)),
            loss_fn._tversky_losses(logits[3:].softmax(1)[:, 1:2], (changed[3:] == 1).float().unsqueeze(1)))

    def test_zero_weight_and_empty_loci_skip_computation(self):
        logits = torch.full((2, 3, 3, 4), float("nan"), requires_grad=True)
        loss_fn = MulticlassAdaptivePatchLoss(self.rows())
        with patch.object(loss_fn, "_tversky_losses", side_effect=AssertionError("evaluated")):
            loss = loss_fn(logits, self.targets()[:2])
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
        rows = self.rows(0)
        for row in rows.values():
            row["cross_entropy"] = 1
        loss_fn = MulticlassAdaptivePatchLoss(rows)
        with patch.object(loss_fn, "_tversky_losses", side_effect=AssertionError("evaluated")):
            loss_fn(torch.randn(4, 3, 3, 4), self.targets())

    def test_tversky_smoothing_dice_equivalence_and_extremes(self):
        loss_fn = MulticlassAdaptivePatchLoss(
            self.rows(), tversky_alpha=.5, tversky_beta=.5,
            smooth=1e-6, tversky_smooth=5e-7)
        target = (self.targets()[2:] == 1).float().unsqueeze(1)
        probability = torch.rand_like(target)
        torch.testing.assert_close(loss_fn._tversky_losses(probability, target),
                                   loss_fn._dice_losses(probability, target))
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            logits = torch.tensor([[[[1000., -1000.]], [[-1000., 1000.]],
                                    [[0., 0.]]]], dtype=dtype, requires_grad=True)
            loss = loss_fn(logits, torch.tensor([[[1, 0]]]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_parameters_validation_persistence_and_old_config_compatibility(self):
        from src.utils.config import config_for_persistence
        persisted = config_for_persistence(load_config("multiclass-config-segformer.yaml"))["loss"]
        for key, value in (("tversky_alpha", .3), ("tversky_beta", .7),
                           ("tversky_smooth", 1e-6), ("tversky_eps", 1e-7)):
            self.assertEqual(persisted[key], value)
        for kwargs in ({"tversky_alpha": -1}, {"tversky_beta": float("nan")},
                       {"tversky_alpha": 0, "tversky_beta": 0},
                       {"tversky_smooth": -1}, {"tversky_eps": 0},
                       {"tversky_eps": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MulticlassAdaptivePatchLoss(self.rows(), **kwargs)
        legacy = MulticlassAdaptivePatchLoss(ADAPTIVE_PATCH_WEIGHTS)
        explicit = {name: dict(row, focal=0., tversky_loci=0.)
                    for name, row in ADAPTIVE_PATCH_WEIGHTS.items()}
        logits = torch.randn(4, 3, 3, 4)
        torch.testing.assert_close(legacy(logits, self.targets()),
                                   MulticlassAdaptivePatchLoss(explicit)(logits, self.targets()))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import yaml

from src.train import segmentation_summary_metadata
from src.utils.config import config_for_persistence, load_config, resolve_mask_dir


class ConfigTests(unittest.TestCase):
    def test_early_stopping_validation_and_persistence(self) -> None:
        from src.utils.config import normalize_early_stopping_config
        self.assertFalse(normalize_early_stopping_config(None)["enabled"])
        for overrides in ({"patience": 0}, {"patience": 1.5}, {"start_epoch": 0},
                          {"mode": "auto"}, {"min_delta": -1}, {"min_delta": float("nan")},
                          {"min_delta": float("inf")}, {"monitor": ""}, {"enabled": "true"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                normalize_early_stopping_config(overrides)
        raw = yaml.safe_load(Path("multiclass-config-segformer.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.yaml"
            path.write_text(yaml.safe_dump(raw))
            config = load_config(path)
            self.assertEqual(config_for_persistence(config)["early_stopping"], config["early_stopping"])
            raw["early_stopping"]["monitor"] = "missing_metric"
            path.write_text(yaml.safe_dump(raw))
            with self.assertRaisesRegex(ValueError, "early_stopping.monitor"):
                load_config(path)

    def test_deeplabv3plus_config_is_exact_model_variant(self) -> None:
        base = yaml.safe_load(Path("multiclass-config.yaml").read_text(encoding="utf-8"))
        deeplab = yaml.safe_load(
            Path("multiclass-config-deeplabV3+.yaml").read_text(encoding="utf-8")
        )

        self.assertEqual(deeplab.pop("model"), {
            "name": "deeplabv3plus_resnet50",
            "in_channels": 3,
            "num_classes": 3,
            "encoder_name": "resnet50",
            "encoder_weights": "imagenet",
        })
        base.pop("model")
        self.assertTrue(deeplab["data"].pop("drop_last"))
        self.assertEqual(deeplab, base)

        persisted = config_for_persistence(
            load_config("multiclass-config-deeplabV3+.yaml")
        )
        self.assertTrue(persisted["data"]["drop_last"])
        for key in (
            "decoder_normalization",
            "decoder_channels",
            "decoder_attention_type",
            "refinement",
            "shallow_channels",
            "refine_half_channels",
            "refine_full_channels",
        ):
            self.assertNotIn(key, persisted["model"])

    def test_hrnet_config_is_exact_model_variant(self) -> None:
        base = yaml.safe_load(Path("multiclass-config.yaml").read_text(encoding="utf-8"))
        hrnet = yaml.safe_load(
            Path("multiclass-config-HRNet.yaml").read_text(encoding="utf-8")
        )

        self.assertEqual(hrnet.pop("model"), {
            "name": "hrnetv2_w32",
            "in_channels": 3,
            "num_classes": 3,
            "encoder_name": "hrnetv2_w32",
            "encoder_weights": "imagenet",
        })
        base.pop("model")
        self.assertEqual(hrnet, base)

        persisted = config_for_persistence(
            load_config("multiclass-config-HRNet.yaml")
        )
        self.assertEqual(persisted["model"], {
            "name": "hrnetv2_w32",
            "in_channels": 3,
            "num_classes": 3,
            "encoder_name": "hrnetv2_w32",
            "encoder_weights": "imagenet",
        })

    def test_segformer_b3_config_is_exact_model_variant(self) -> None:
        segformer = yaml.safe_load(
            Path("multiclass-config-segformer.yaml").read_text(encoding="utf-8")
        )

        self.assertEqual(segformer.pop("model"), {
            "name": "segformer_mit_b3",
            "in_channels": 3,
            "num_classes": 3,
            "encoder_name": "mit_b3",
            "encoder_weights": "imagenet",
            "encoder_depth": 5,
            "decoder_segmentation_channels": 256,
            "upsampling": 4,
            "refinement": {
                "enabled": True,
                "shallow_channels": [16, 32],
                "refine_half_channels": [128, 64],
                "refine_full_channels": [32, 32],
            },
        })
        self.assertFalse(
            segformer["checkpointing"]["explicit_epochs"]["enabled"]
        )

    def test_tracin_checkpoint_settings_are_compatible_across_model_configs(self) -> None:
        filenames = (
            "multiclass-config.yaml",
            "multiclass-config-HRNet.yaml",
            "multiclass-config-deeplabV3+.yaml",
            "multiclass-config-segformer.yaml",
        )
        for filename in filenames:
            with self.subTest(config=filename):
                checkpointing = load_config(filename)["checkpointing"]
                epochs = checkpointing["explicit_epochs"]["epochs"]
                self.assertTrue(all(isinstance(epoch, int) and epoch > 0 for epoch in epochs))
                self.assertEqual(epochs, sorted(set(epochs)))
                self.assertIsInstance(checkpointing["explicit_epochs"]["enabled"], bool)
                self.assertEqual(
                    checkpointing["tracin_learning_rate"],
                    {
                        "group_name": "decoder",
                        "timing": "used_during_epoch",
                    },
                )

    def test_evaluation_only_join_masks_are_retained_for_test_evaluation(self) -> None:
        config = load_config("multiclass-config.yaml")

        persisted = config_for_persistence(config)

        self.assertEqual(
            persisted["join_masks"],
            {
                "enabled": False,
                "masks_dir": "data/join_masks",
                "merge_with_loci": False,
                "evaluation_enabled": True,
            },
        )
        self.assertEqual(config["split"]["mode"], "csv")
        self.assertEqual(persisted["split"]["mode"], "csv")
        self.assertEqual(persisted["split"]["csv_path"], "data/image_splits.csv")
        self.assertNotIn("cv", persisted)
        self.assertGreaterEqual(persisted["validation"]["start_epoch"], 1)
        self.assertLessEqual(
            persisted["validation"]["start_epoch"],
            persisted["train"]["epochs"],
        )
        self.assertGreater(
            persisted["validation"]["full_image"]["batch_size"], 0
        )
        self.assertEqual(
            config["scheduler"]["monitor"],
            "val_loss",
        )
        self.assertEqual(config["scheduler"]["mode"], "min")
        self.assertEqual(config["scheduler"]["threshold"], 0.001)
        self.assertEqual(config["scheduler"]["threshold_mode"], "abs")
        self.assertFalse(config["checkpointing"]["interval"]["enabled"])
        self.assertTrue(config["checkpointing"]["save_last"])
        self.assertTrue(config["test_evaluation"]["include_last_checkpoint"])
        self.assertEqual(
            set(config["validation"]["full_image"]["composite_metrics"]),
            {"balanced"},
        )
        self.assertEqual(
            config["validation"]["full_image"]["composite_metrics"]["balanced"]
            ["weights"],
            {
                "dice_loci_per_image": 1 / 3,
                "dice_inoculum_per_image": 1 / 3,
                "cldice_per_image": 1 / 3,
            },
        )
        self.assertEqual(config["checkpointing"]["primary"], "balanced")
        self.assertEqual(
            {
                name: (entry["filename"], entry["monitor"])
                for name, entry in config["checkpointing"]["selections"].items()
                if entry["enabled"]
            },
            {"balanced": ("best_balanced.pt", "val_balanced")},
        )
        self.assertFalse(config["qualitative_evaluation"]["enabled"])

    def test_last_checkpoint_test_evaluation_requires_saved_last(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "checkpointing:\n"
                "  primary: current\n"
                "  save_last: false\n"
                "  selections:\n"
                "    current:\n"
                "      enabled: true\n"
                "      filename: best.pt\n"
                "      monitor: val_dice_per_image\n"
                "      mode: max\n"
                "test_evaluation:\n"
                "  include_last_checkpoint: true\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "requires checkpointing.save_last: true"
            ):
                load_config(config_path)


    def test_b2_refinement_config_persists_only_its_model_options(self) -> None:
        config = load_config("multiclass-segformer-mit-b2-refinement-config.yaml")

        persisted = config_for_persistence(config)

        self.assertEqual(
            persisted["join_masks"],
            {
                "enabled": True,
                "masks_dir": "data/join_masks",
                "merge_with_loci": True,
            },
        )
        self.assertEqual(
            persisted["model"],
            {
                "name": "segformer_mit_b2_refinement",
                "in_channels": 3,
                "num_classes": 3,
                "encoder_name": "mit_b2",
                "encoder_weights": "imagenet",
                "encoder_depth": 5,
                "decoder_segmentation_channels": 256,
                "shallow_channels": [16, 32],
                "refine_half_channels": [128, 64],
                "refine_full_channels": [32, 32],
            },
        )

    def test_refinement_config_persists_only_its_model_options(self) -> None:
        config = load_config("multiclass-segformer-mit-b1-refinement-config.yaml")

        persisted = config_for_persistence(config)

        self.assertEqual(
            persisted["model"],
            {
                "name": "segformer_mit_b1_refinement",
                "in_channels": 3,
                "num_classes": 3,
                "encoder_name": "mit_b1",
                "encoder_weights": "imagenet",
                "encoder_depth": 5,
                "decoder_segmentation_channels": 256,
                "shallow_channels": [16, 32],
                "refine_half_channels": [128, 64],
                "refine_full_channels": [32, 32],
            },
        )
        self.assertNotIn("decoder_normalization", persisted["model"])
        self.assertNotIn("decoder_channels", persisted["model"])
        self.assertNotIn("decoder_attention_type", persisted["model"])
        self.assertNotIn("upsampling", persisted["model"])

    def test_resolves_configured_segmentation_target_mask_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "\n".join(
                    [
                        "segmentation:",
                        "  target: inoculum",
                        "paths:",
                        "  images_dir: data/images",
                        "  mask_dirs:",
                        "    loci: data/loci_masks",
                        "    inoculum: data/inoculum_masks",
                    ]
                ),
                encoding="utf-8",
            )

            config = load_config(config_path)

        self.assertEqual(resolve_mask_dir(config), Path("data/inoculum_masks"))

    def test_legacy_masks_dir_is_preserved_for_old_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "\n".join(
                    [
                        "paths:",
                        "  images_dir: data/images-small",
                        "  masks_dir: data/masks-small",
                    ]
                ),
                encoding="utf-8",
            )

            config = load_config(config_path)

        self.assertEqual(config["segmentation"]["target"], "legacy")
        self.assertEqual(resolve_mask_dir(config), Path("data/masks-small"))

    def test_persisted_multiclass_segformer_config_contains_only_relevant_options(self) -> None:
        config = load_config("multiclass-segformer-config.yaml")

        persisted = config_for_persistence(config, training_date="2026-07-29")

        self.assertEqual(persisted["training_date"], "2026-07-29")
        self.assertNotIn("target", persisted["segmentation"])
        self.assertNotIn("masks_dir", persisted["paths"])
        self.assertNotIn("decoder_normalization", persisted["model"])
        self.assertNotIn("decoder_channels", persisted["model"])
        self.assertNotIn("decoder_attention_type", persisted["model"])
        self.assertEqual(
            set(persisted["loss"]),
            {
                "name",
                "cross_entropy_weight",
                "dice_weight",
                "loci_cldice_weight",
                "iterations",
                "iterations_csv",
                "static_patch_iterations",
                "smooth",
                "cldice_smooth",
            },
        )
        self.assertNotIn("threshold", persisted["train"])
        self.assertNotIn("threshold", persisted["inference"])
        self.assertNotIn("threshold_start", persisted["test_evaluation"])
        self.assertNotIn("threshold_stop", persisted["test_evaluation"])
        self.assertNotIn("threshold_step", persisted["test_evaluation"])
        self.assertNotIn("threshold_sweep", persisted["test_evaluation"])
        self.assertNotIn("cv", persisted)
        self.assertEqual(persisted["validation"], config["validation"])

        self.assertIn("bce_weight", config["loss"])
        self.assertIn("decoder_channels", config["model"])

    def test_geometry_config_persists_geometry_loss_and_validation_subset(self) -> None:
        config = load_config("multiclass-segformer-mit-b3-geometry-config.yaml")

        persisted = config_for_persistence(config)

        self.assertEqual(config["model"]["encoder_name"], "mit_b3")
        self.assertEqual(
            persisted["loss"]["name"],
            "multiclass_geometry_ce_dice_loci_cldice",
        )
        self.assertEqual(
            persisted["loss"]["geometry_aware_ce"]["separator_radius_multipliers"],
            [0.5, 1.0, 1.5],
        )
        self.assertEqual(
            persisted["validation"]["full_image"],
            {
                "enabled": True,
                "batch_size": 1,
                "interval_epochs": 1,
                "selection": "smallest_area",
                "max_images": 3,
                "soft_cldice_foreground_only": True,
                "patch_cache": {"enabled": True},
                "loss": {"patch_selection": "non_overlapping"},
                "composite_metrics": {
                    "dice_cldice_per_image": {
                        "weights": {"dice_per_image": 0.7, "cldice_per_image": 0.3}
                    },
                    "dice_low_cldice_per_image": {
                        "weights": {"dice_per_image": 0.9, "cldice_per_image": 0.1}
                    },
                    "inoculum_compensated_per_image": {
                        "weights": {
                            "dice_loci_per_image": 0.3,
                            "dice_inoculum_per_image": 0.5,
                            "cldice_per_image": 0.2,
                        }
                    },
                },
            },
        )

    def test_smallest_area_validation_requires_positive_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "train:\n  full_image_validation:\n    selection: smallest_area\n    max_images: 0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "max_images must be positive"):
                load_config(config_path)

    def test_full_image_validation_batch_size_must_be_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "validation:\n  full_image:\n    batch_size: 0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "batch_size must be positive"):
                load_config(config_path)

    def test_validation_start_epoch_must_not_exceed_training_epochs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "validation:\n  start_epoch: 3\ntrain:\n  epochs: 2\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must not exceed train.epochs"):
                load_config(config_path)

    def test_checked_in_configs_enable_background_patches(self) -> None:
        config_paths = (
            "config.yaml",
            "config_segformer_mit_b3.yaml",
            "multiclass-config.yaml",
            "multiclass-config-HRNet.yaml",
            "multiclass-config-deeplabV3+.yaml",
            "multiclass-segformer-config.yaml",
            "multiclass-segformer-mit-b1-refinement-config.yaml",
            "multiclass-segformer-mit-b2-refinement-config.yaml",
            "multiclass-segformer-mit-b3-geometry-config.yaml",
        )
        for config_path in config_paths:
            with self.subTest(config=config_path):
                background_config = load_config(config_path)["patching"]["train"][
                    "background_only"
                ]
                self.assertTrue(background_config["enabled"])
                percentage = background_config["percentage_of_background"]
                self.assertGreaterEqual(percentage, 0.0)
                self.assertLessEqual(percentage, 100.0)

    def test_old_background_percentage_requires_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "patching:\n  train:\n    background_only:\n"
                "      percentage_of_foreground: 10\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "replaced by percentage_of_background"):
                load_config(config_path)

    def test_background_patch_percentage_must_be_in_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                "patching:\n"
                "  train:\n"
                "    background_only:\n"
                "      enabled: true\n"
                "      percentage_of_background: 101\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "between 0 and 100"):
                load_config(config_path)

    def test_validation_section_omits_legacy_fast_config(self) -> None:
        config = load_config("multiclass-config.yaml")

        persisted = config_for_persistence(config)

        self.assertNotIn("fast", config["validation"])
        self.assertNotIn("fast", persisted["validation"])
        self.assertIn("full_image", persisted["validation"])

    def test_persisted_binary_config_removes_multiclass_defaults(self) -> None:
        config = load_config("config.yaml")

        persisted = config_for_persistence(config)

        self.assertNotIn("classes", persisted["segmentation"])
        self.assertNotIn("overlap_precedence", persisted["segmentation"])
        self.assertNotIn("decision", persisted["inference"])
        self.assertEqual(
            set(persisted["paths"]["mask_dirs"]),
            {persisted["segmentation"]["target"]},
        )

    def test_multiclass_summary_metadata_reports_mode_and_both_mask_dirs(self) -> None:
        config = load_config("multiclass-segformer-config.yaml")

        metadata = segmentation_summary_metadata(config, Path("data/loci_masks"))

        self.assertEqual(metadata["segmentation_mode"], "multiclass")
        self.assertIsNone(metadata["segmentation_target"])
        self.assertIsNone(metadata["mask_dir"])
        self.assertEqual(
            metadata["mask_dirs"],
            {
                "loci": "data/loci_masks",
                "inoculum": "data/inoculum_masks",
            },
        )


if __name__ == "__main__":
    unittest.main()

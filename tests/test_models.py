from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from src.losses.combined import (
    MulticlassCEDiceLociCLDiceLoss,
    MulticlassGeometryCEDiceLociCLDiceLoss,
)
from src.losses.factory import build_loss
from src.metrics.segmentation import multiclass_metrics_from_masks
from src.models.factory import build_model
from src.models.hrnet import (
    HRNETV2_W32_CHECKPOINT,
    HRNETV2_W40_CHECKPOINT,
    MMSegHRNetV2W32,
    MMSegHRNetV2W40,
)
from src.models.segformer_refinement import SegformerMitFullResolutionRefinement
from src.models.wrappers import extract_logits
from src.optim.factory import build_optimizer
from src.utils.config import config_for_persistence, load_config


class ModelFactoryTests(unittest.TestCase):
    def test_hrnet_ocr_forward_backward_optimizer_and_persistence(self) -> None:
        config = load_config("multiclassHRNetOCR.yaml")
        config["model"]["encoder_weights"] = None
        config["model"]["ocr"].update(
            channels=32, ocr_channels=16, coarse_channels=24, dropout=0.1,
        )
        persisted = config_for_persistence(config)
        self.assertEqual(persisted["model"]["ocr"], config["model"]["ocr"])
        self.assertNotIn("decoder_channels", persisted["model"])
        model = build_model(persisted["model"]).train()
        self.assertEqual(type(model.decoder).__name__, "OCRHead")
        self.assertEqual(type(model.coarse_head).__name__, "FCNHead")
        self.assertEqual(model.encoder.extra["stage4"]["num_channels"], (40, 80, 160, 320))
        self.assertIs(model.segmentation_head, model.decoder.conv_seg)
        inputs = torch.randn(2, 3, 64, 64)
        targets = torch.randint(0, 3, (2, 64, 64))
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 3, 64, 64))
        # Use the real experiment objective with a short skeletonization loop.
        loss_config = dict(config["loss"], iterations=2)
        loss = build_loss(loss_config)(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in (
            model.encoder.conv1.weight,
            model.coarse_head.conv_seg.weight,
            model.decoder.conv_seg.weight,
            model.decoder.object_context_block.key_project[0].conv.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        optimizer = build_optimizer(model, config["optimizer"])
        groups = {group["group_name"]: {id(p) for p in group["params"]}
                  for group in optimizer.param_groups}
        self.assertTrue({id(p) for p in model.coarse_head.parameters()} <= groups["decoder"])
        self.assertTrue({id(p) for p in model.decoder.parameters()} <= groups["decoder"])
        self.assertFalse(groups["encoder"] & groups["decoder"])
        self.assertEqual(groups["encoder"] | groups["decoder"], {id(p) for p in model.parameters()})
        model.eval()
        with torch.no_grad():
            reference = model(inputs[:1, :, :61, :59])
            self.assertEqual(tuple(reference.shape), (1, 3, 61, 59))
            restored = build_model(persisted["model"]).eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            torch.testing.assert_close(restored(inputs[:1, :, :61, :59]), reference)

    def test_hrnet_ocr_default_config_and_pretrained_backbone(self) -> None:
        from src.models.hrnet import _load_mmseg_hrnet_classes

        config = config_for_persistence(load_config("multiclassHRNetOCR.yaml"))
        backbone, _ = _load_mmseg_hrnet_classes()
        with patch.object(backbone, "init_weights"):
            model = build_model(config["model"]).eval()
        self.assertEqual(model.encoder.init_cfg["checkpoint"], HRNETV2_W40_CHECKPOINT)
        self.assertEqual(model.coarse_head.channels, 600)
        self.assertEqual(model.decoder.channels, 512)
        self.assertEqual(model.decoder.ocr_channels, 256)
        with torch.no_grad():
            logits = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))
        self.assertTrue(torch.isfinite(logits).all())

    def test_hrnet_ocr_binary_output(self) -> None:
        model = build_model({
            "name": "hrnetv2_w18", "encoder_weights": None,
            "decoder_type": "ocr", "num_classes": 1,
            "ocr": {"channels": 16, "ocr_channels": 8, "align_corners": True},
        }).eval()
        with torch.no_grad():
            logits = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(logits.shape), (1, 1, 64, 64))
        self.assertTrue(torch.isfinite(logits).all())

    def test_hrnet_ocr_invalid_settings(self) -> None:
        for options in ({"channels": 0}, {"ocr_channels": 1.5},
                        {"coarse_channels": True}, {"dropout": float("nan")},
                        {"dropout": 1.0}, {"align_corners": "false"}, {"scale": 2}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_model({"name": "hrnetv2_w40", "encoder_weights": None,
                             "decoder_type": "ocr", "ocr": options})
        with self.assertRaisesRegex(ValueError, "decoder_type"):
            build_model({"name": "hrnetv2_w40", "decoder_type": "unknown"})

    def test_xl_model_factories_and_persisted_configs(self) -> None:
        cases = (
            ("HRNet", "hrnetv2_w40", "hrnetv2_w40"),
            ("Unet++", "unetplusplus_resnet101", "resnet101"),
            ("deeplabV3+", "deeplabv3plus_resnet101", "resnet101"),
            ("segformer", "segformer_mit_b4", "mit_b4"),
        )
        for filename, name, encoder in cases:
            with self.subTest(model=name):
                config = load_config(
                    f"experiments/model_comparison_XL/multiclass-config-{filename}.yaml"
                )
                self.assertEqual(config["model"]["name"], name)
                self.assertEqual(config["model"]["encoder_name"], encoder)
                config["model"]["encoder_weights"] = None
                persisted = config_for_persistence(config)
                model = build_model(persisted["model"]).eval()
                with torch.no_grad():
                    logits = extract_logits(model(torch.zeros(1, 3, 64, 64)))
                self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))
                optimizer = build_optimizer(model, config["optimizer"])
                self.assertEqual(len(optimizer.param_groups), 2)
                if encoder == "hrnetv2_w40":
                    self.assertIsInstance(model, MMSegHRNetV2W40)
                    self.assertEqual(model.encoder.extra["stage4"]["num_channels"], (40, 80, 160, 320))
                    self.assertEqual(model.decoder.convs[0].conv.in_channels, 600)
                    self.assertFalse(any(
                        item["type"] == "Pretrained" for item in model.encoder.init_cfg
                    ))
                elif encoder == "resnet101":
                    self.assertEqual(len(model.encoder.layer3), 23)
                else:
                    self.assertEqual(len(model.encoder.block3), 27)

    def test_hrnet_w40_pretrained_checkpoint_and_mismatched_encoder(self) -> None:
        from src.models.hrnet import _load_mmseg_hrnet_classes

        backbone, _ = _load_mmseg_hrnet_classes()
        with patch.object(backbone, "init_weights"):
            model = build_model({"name": "hrnetv2_w40", "encoder_weights": "imagenet"})
        self.assertEqual(model.encoder.init_cfg["checkpoint"], HRNETV2_W40_CHECKPOINT)
        self.assertEqual(HRNETV2_W40_CHECKPOINT, "open-mmlab://msra/hrnetv2_w40")
        with self.assertRaisesRegex(ValueError, "requires encoder_name"):
            build_model({"name": "hrnetv2_w40", "encoder_name": "hrnetv2_w32"})

    def test_multiclass_hrnetv2_w32_pipeline(self) -> None:
        config = load_config("multiclass-config-HRNet.yaml")
        self.assertEqual(config["segmentation"]["mode"], "multiclass")
        self.assertEqual(config["model"]["name"], "hrnetv2_w32")
        self.assertEqual(config["model"]["encoder_name"], "hrnetv2_w32")
        self.assertEqual(config["model"]["encoder_weights"], "imagenet")
        self.assertEqual(config["model"]["num_classes"], 3)

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        self.assertIsInstance(model, MMSegHRNetV2W32)
        captured: dict[str, object] = {}
        model.encoder.register_forward_hook(
            lambda _module, _inputs, output: captured.__setitem__("encoder", output)
        )
        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 64, 64))

        encoder_features = captured["encoder"]
        self.assertIsInstance(encoder_features, list)
        self.assertEqual(
            [tuple(feature.shape) for feature in encoder_features],
            [
                (1, 32, 16, 16),
                (1, 64, 8, 8),
                (1, 128, 4, 4),
                (1, 256, 2, 2),
            ],
        )
        feature_conv = model.decoder.convs[0].conv
        classifier = model.decoder.conv_seg
        self.assertEqual(model.decoder.input_transform, "resize_concat")
        self.assertEqual(
            (feature_conv.in_channels, feature_conv.out_channels),
            (480, 480),
        )
        self.assertEqual(feature_conv.kernel_size, (1, 1))
        self.assertIsInstance(model.decoder.convs[0].norm, torch.nn.SyncBatchNorm)
        self.assertIsInstance(model.decoder.convs[0].activate, torch.nn.ReLU)
        self.assertEqual(
            (classifier.in_channels, classifier.out_channels),
            (480, 3),
        )
        self.assertEqual(classifier.kernel_size, (1, 1))
        self.assertFalse(model.decoder.concat_input)
        self.assertIsNone(model.decoder.dropout)
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

        optimizer = build_optimizer(model, config["optimizer"])
        groups = {group["group_name"]: group for group in optimizer.param_groups}
        encoder_ids = {id(parameter) for parameter in groups["encoder"]["params"]}
        decoder_ids = {id(parameter) for parameter in groups["decoder"]["params"]}
        self.assertEqual(
            encoder_ids,
            {id(parameter) for parameter in model.encoder.parameters()},
        )
        self.assertFalse(encoder_ids & decoder_ids)
        self.assertEqual(
            encoder_ids | decoder_ids,
            {id(parameter) for parameter in model.parameters()},
        )

    def test_hrnetv2_w32_maps_imagenet_weights_to_openmmlab_checkpoint(self) -> None:
        config = load_config("multiclass-config-HRNet.yaml")
        with patch("src.models.hrnet.MMSegHRNetV2W32") as model_class:
            build_model(config["model"])

        model_class.assert_called_once_with(
            in_channels=3,
            num_classes=3,
            encoder_weights="imagenet",
        )
        self.assertEqual(HRNETV2_W32_CHECKPOINT, "open-mmlab://msra/hrnetv2_w32")

    def test_multiclass_deeplabv3plus_resnet50_pipeline(self) -> None:
        config = load_config("multiclass-config-deeplabV3+.yaml")
        self.assertEqual(config["segmentation"]["mode"], "multiclass")
        self.assertEqual(config["model"]["name"], "deeplabv3plus_resnet50")
        self.assertEqual(config["model"]["encoder_name"], "resnet50")
        self.assertEqual(config["model"]["encoder_weights"], "imagenet")
        self.assertEqual(config["model"]["num_classes"], 3)

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        with torch.no_grad():
            logits = extract_logits(model(torch.zeros(1, 3, 64, 64)))
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

        optimizer = build_optimizer(model, config["optimizer"])
        groups = {group["group_name"]: group for group in optimizer.param_groups}
        encoder_ids = {id(parameter) for parameter in groups["encoder"]["params"]}
        decoder_ids = {id(parameter) for parameter in groups["decoder"]["params"]}
        self.assertEqual(
            encoder_ids,
            {id(parameter) for parameter in model.encoder.parameters()},
        )
        self.assertFalse(encoder_ids & decoder_ids)
        self.assertEqual(
            encoder_ids | decoder_ids,
            {id(parameter) for parameter in model.parameters()},
        )

    def test_multiclass_segformer_b3_pipeline(self) -> None:
        config = load_config("multiclass-config-segformer.yaml")
        self.assertEqual(config["model"]["name"], "segformer_mit_b3")
        self.assertEqual(config["model"]["encoder_name"], "mit_b3")
        self.assertEqual(config["model"]["num_classes"], 3)
        self.assertTrue(config["model"]["refinement"]["enabled"])

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        self.assertIsInstance(model, SegformerMitFullResolutionRefinement)
        with torch.no_grad():
            logits = extract_logits(model(torch.zeros(1, 3, 64, 64)))

        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

        config["model"]["refinement"]["enabled"] = False
        unrefined_model = build_model(config["model"])
        self.assertNotIsInstance(
            unrefined_model, SegformerMitFullResolutionRefinement
        )

    def test_multiclass_segformer_b2_refinement_pipeline(self) -> None:
        config = load_config("multiclass-segformer-mit-b2-refinement-config.yaml")

        self.assertEqual(config["model"]["name"], "segformer_mit_b2_refinement")
        self.assertEqual(config["model"]["encoder_name"], "mit_b2")
        self.assertEqual(config["model"]["encoder_weights"], "imagenet")
        self.assertEqual(config["model"]["shallow_channels"], [16, 32])
        self.assertEqual(config["model"]["refine_half_channels"], [128, 64])
        self.assertEqual(config["model"]["refine_full_channels"], [32, 32])

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 64, 64))

        self.assertEqual(
            tuple(model.encoder.out_channels[-4:]),
            (64, 128, 320, 512),
        )
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

    def test_multiclass_segformer_b1_refinement_pipeline(self) -> None:
        config = load_config("multiclass-segformer-mit-b1-refinement-config.yaml")

        self.assertEqual(config["segmentation"]["mode"], "multiclass")
        self.assertEqual(
            config["segmentation"]["classes"],
            {"background": 0, "loci": 1, "inoculum": 2},
        )
        self.assertEqual(config["patching"]["patch_size"], 1024)
        self.assertEqual(config["model"]["name"], "segformer_mit_b1_refinement")
        self.assertEqual(config["model"]["encoder_name"], "mit_b1")
        self.assertEqual(config["model"]["decoder_segmentation_channels"], 256)
        self.assertEqual(config["model"]["shallow_channels"], [16, 32])
        self.assertEqual(config["model"]["refine_half_channels"], [128, 64])
        self.assertEqual(config["model"]["refine_full_channels"], [32, 32])

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        captured: dict[str, object] = {}
        model.encoder.register_forward_hook(
            lambda _module, _inputs, output: captured.__setitem__("encoder", output)
        )
        for name in (
            "decoder",
            "shallow_full",
            "shallow_half",
            "refine_half",
            "refine_full",
        ):
            getattr(model, name).register_forward_hook(
                lambda _module, _inputs, output, name=name: captured.__setitem__(
                    name, tuple(output.shape)
                )
            )

        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 64, 64))

        encoder_features = captured["encoder"]
        self.assertIsInstance(encoder_features, list)
        self.assertEqual(
            [tuple(feature.shape) for feature in encoder_features[-4:]],
            [
                (1, 64, 16, 16),
                (1, 128, 8, 8),
                (1, 320, 4, 4),
                (1, 512, 2, 2),
            ],
        )
        self.assertEqual(captured["decoder"], (1, 256, 16, 16))
        self.assertEqual(captured["shallow_full"], (1, 16, 64, 64))
        self.assertEqual(captured["shallow_half"], (1, 32, 32, 32))
        self.assertEqual(captured["refine_half"], (1, 64, 32, 32))
        self.assertEqual(captured["refine_full"], (1, 32, 64, 64))
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

        expected_refinement_types = [
            torch.nn.Conv2d,
            torch.nn.BatchNorm2d,
            torch.nn.GELU,
            torch.nn.Conv2d,
            torch.nn.BatchNorm2d,
            torch.nn.GELU,
        ]
        self.assertEqual(
            [type(module) for module in model.refine_half],
            expected_refinement_types,
        )
        self.assertEqual(
            [type(module) for module in model.refine_full],
            expected_refinement_types,
        )
        self.assertEqual(
            (model.refine_half[0].in_channels, model.refine_half[0].out_channels),
            (288, 128),
        )
        self.assertEqual(
            (model.refine_half[3].in_channels, model.refine_half[3].out_channels),
            (128, 64),
        )
        self.assertEqual(
            (model.refine_full[0].in_channels, model.refine_full[0].out_channels),
            (80, 32),
        )
        self.assertEqual(
            (model.refine_full[3].in_channels, model.refine_full[3].out_channels),
            (32, 32),
        )

        optimizer = build_optimizer(model, config["optimizer"])
        groups = {group["group_name"]: group for group in optimizer.param_groups}
        encoder_ids = {id(parameter) for parameter in groups["encoder"]["params"]}
        decoder_ids = {id(parameter) for parameter in groups["decoder"]["params"]}
        self.assertEqual(groups["encoder"]["lr"], 1.0e-5)
        self.assertEqual(groups["decoder"]["lr"], 1.0e-4)
        self.assertEqual(
            encoder_ids,
            {id(parameter) for parameter in model.encoder.parameters()},
        )
        for module in (
            model.decoder,
            model.shallow_full,
            model.shallow_half,
            model.refine_half,
            model.refine_full,
            model.segmentation_head,
        ):
            self.assertTrue(
                {id(parameter) for parameter in module.parameters()} <= decoder_ids
            )
        self.assertFalse(encoder_ids & decoder_ids)
        self.assertEqual(
            encoder_ids | decoder_ids,
            {id(parameter) for parameter in model.parameters()},
        )

    def test_segformer_b1_refinement_rejects_invalid_channel_lists(self) -> None:
        with self.assertRaisesRegex(ValueError, "shallow_channels"):
            build_model(
                {
                    "name": "segformer_mit_b1_refinement",
                    "encoder_weights": None,
                    "shallow_channels": [16],
                }
            )

    def test_refinement_model_name_rejects_mismatched_encoder(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires encoder_name='mit_b2'"):
            build_model(
                {
                    "name": "segformer_mit_b2_refinement",
                    "encoder_name": "mit_b1",
                    "encoder_weights": None,
                }
            )

    def test_builds_segformer_mit_b3(self) -> None:
        config = load_config("config_segformer_mit_b3.yaml")
        config["model"]["encoder_weights"] = None

        model = build_model(config["model"])
        model.eval()

        with torch.no_grad():
            logits = extract_logits(model(torch.zeros(1, 3, 64, 64)))

        self.assertEqual(tuple(logits.shape), (1, 1, 64, 64))

    def test_multiclass_segformer_b3_geometry_config_builds_pipeline(self) -> None:
        config = load_config("multiclass-segformer-mit-b3-geometry-config.yaml")
        self.assertEqual(config["model"]["encoder_name"], "mit_b3")
        self.assertEqual(config["model"]["num_classes"], 3)
        self.assertEqual(config["optimizer"]["encoder_lr"], 1.0e-5)
        self.assertEqual(config["optimizer"]["decoder_lr"], 1.0e-4)
        self.assertEqual(
            config["validation"]["full_image"],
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

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        with torch.no_grad():
            logits = extract_logits(model(torch.zeros(1, 3, 64, 64)))
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))
        self.assertIsInstance(
            build_loss(config["loss"]),
            MulticlassGeometryCEDiceLociCLDiceLoss,
        )

    def test_multiclass_segformer_b5_config_builds_pipeline(self) -> None:
        config = load_config("multiclass-segformer-config.yaml")

        self.assertEqual(config["segmentation"]["mode"], "multiclass")
        self.assertEqual(config["project"]["name"], "fungi_multiclass_segmentation_segformer_mit_b5")
        self.assertEqual(config["model"]["name"], "segformer_mit_b5")
        self.assertEqual(config["model"]["encoder_name"], "mit_b5")
        self.assertEqual(config["model"]["num_classes"], 3)
        self.assertGreater(int(config["train"]["epochs"]), 0)
        self.assertEqual(
            config["scheduler"]["monitor"], "val_dice_cldice_per_image"
        )
        self.assertEqual(config["scheduler"]["mode"], "max")
        self.assertEqual(
            config["checkpointing"]["selections"]["current"]["monitor"],
            "val_dice_cldice_per_image",
        )
        self.assertEqual(
            set(config["scheduler"]["min_lr"]),
            {"encoder", "decoder"},
        )

        config["model"]["encoder_weights"] = None
        model = build_model(config["model"]).eval()
        with torch.no_grad():
            logits = extract_logits(model(torch.zeros(1, 3, 64, 64)))
        self.assertEqual(tuple(logits.shape), (1, 3, 64, 64))

        loss = build_loss(config["loss"])
        self.assertIsInstance(loss, MulticlassCEDiceLociCLDiceLoss)
        targets = torch.zeros((1, 64, 64), dtype=torch.long)
        targets[:, 16:48, 28:36] = 1
        targets[:, :16, :16] = 2
        self.assertTrue(torch.isfinite(loss(logits, targets)))

        predictions = logits.softmax(dim=1).argmax(dim=1)
        metrics = multiclass_metrics_from_masks(predictions, targets)
        self.assertEqual(
            set(metrics),
            {
                "dice_loci", "iou_loci", "precision_loci", "recall_loci",
                "dice_inoculum", "iou_inoculum", "precision_inoculum", "recall_inoculum",
                "dice_macro_foreground", "iou_macro_foreground", "cldice_loci",
            },
        )


if __name__ == "__main__":
    unittest.main()

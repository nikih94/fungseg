from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset
from PIL import Image

from src.analysis.tracin import (
    CATEGORIES,
    TracinAdaptiveLoss,
    aggregate_across_folds,
    build_patch_cache,
    build_patch_manifest,
    aggregate_influence_rows,
    discover_checkpoints,
    load_tracin_config,
    resolve_final_head_layers,
    select_stratified_candidates,
    strict_non_overlapping_positions,
    validate_sample_wise_layers,
    validate_tracin_loss_matches_training,
)
from src.utils.checkpoint import make_tracin_checkpoint_load_func
from src.patching import OriginalImageRecord


class _PixelLoss(nn.Module):
    def forward(self, logits, targets, iterations):
        return ((logits[:, 0] - targets.float()) ** 2).mean() + iterations.float().sum() * 0.0


class _TinySegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.segmentation_head = nn.Conv2d(1, 1, kernel_size=1, bias=False)

    def forward(self, inputs):
        return self.segmentation_head(inputs)


class TracinAnalysisTests(unittest.TestCase):
    def test_pre_boundary_fix_results_require_recomputation(self):
        import json
        from src.analysis.tracin import analyze_fold, analysis_signature
        config = load_tracin_config("tracin-config.yaml")
        old_signature = analysis_signature(config)
        old_signature.pop("soft_cldice_iteration_policy")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fold_0").mkdir()
            (root / "fold_0" / "summary.json").write_text(
                json.dumps({"analysis_signature": old_signature})
            )
            with self.assertRaisesRegex(ValueError, "different analysis settings"):
                analyze_fold(
                    fold=0, run_dir=root, output_dir=root, training_config={},
                    tracin_config=config, patches=[], splits={}, cache_paths=None,
                    device=torch.device("cpu"), force=False,
                )

    def test_strict_positions_never_append_overlapping_edge(self):
        self.assertEqual(strict_non_overlapping_positions(1600, 768), [0, 768])
        self.assertEqual(strict_non_overlapping_positions(700, 768), [0])
        self.assertEqual(strict_non_overlapping_positions(2304, 768), [0, 768, 1536])

    def test_sampling_redistributes_shortages_without_duplicates(self):
        candidates = []
        category_counts = {
            "background_only": 1,
            "inoculum_only": 0,
            "loci_and_inoculum": 5,
            "loci_only": 30,
        }
        index = 0
        for category, count in category_counts.items():
            for _ in range(count):
                candidates.append({"x": index, "y": 0, "category": category})
                index += 1
        kwargs = dict(
            source_id="one.png", seed=42, patches_per_image=24,
            quotas=dict(zip(CATEGORIES, (2, 1, 3, 18))),
            shortage_priority=("loci_only", "loci_and_inoculum", "background_only", "inoculum_only"),
        )
        first = select_stratified_candidates(candidates, **kwargs)
        second = select_stratified_candidates(candidates, **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 24)
        self.assertEqual(len({(row["x"], row["y"]) for row in first}), 24)
        self.assertEqual(sum(row["category"] == "background_only" for row in first), 1)
        self.assertEqual(sum(row["category"] == "loci_only" for row in first), 20)

    def test_adaptive_loss_decodes_iteration_row(self):
        adapter = TracinAdaptiveLoss(_PixelLoss(), reduction="none")
        logits = torch.ones((1, 1, 2, 2))
        encoded = torch.zeros((1, 3, 2), dtype=torch.long)
        encoded[:, -1, 0] = 10
        result = adapter(logits, encoded)
        self.assertEqual(result.shape, (1,))
        self.assertAlmostEqual(result.item(), 1.0)

    def test_equal_validation_image_weighting(self):
        rows = []
        for value, val_source in ((2.0, "v1"), (4.0, "v1"), (100.0, "v2")):
            rows.append({
                "training_patch_id": "p1", "training_source_id": "train",
                "training_category": "loci_only", "training_x": 0, "training_y": 0,
                "validation_source_id": val_source, "influence": value,
            })
        patch_rows, pair_rows, image_rows = aggregate_influence_rows(rows, 0)
        self.assertAlmostEqual(patch_rows[0]["mean_influence"], 51.5)
        self.assertAlmostEqual(image_rows[0]["mean_influence"], 51.5)
        self.assertEqual(len(pair_rows), 2)
        summary = aggregate_across_folds([
            image_rows[0], {**image_rows[0], "fold": 1, "mean_influence": 48.5}
        ])
        self.assertAlmostEqual(summary[0]["mean_influence"], 50.0)
        self.assertAlmostEqual(summary[0]["std_influence"], 1.5)

    def test_checkpoint_discovery_uses_unique_explicit_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fold = Path(tmp)
            for name in ("epoch_001.pt", "epoch_003.pt", "best.pt", "last.pt"):
                (fold / name).touch()
            training = {"checkpointing": {"explicit_epochs": {"epochs": [1, 3]}}}
            tracin = {"checkpoints": {"epochs": None, "require_all_configured": True}}
            selected = discover_checkpoints(fold, training, tracin)
            self.assertEqual([epoch for epoch, _ in selected], [1, 3])

    def test_monitor_trajectory_includes_best_and_excludes_later_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fold = Path(tmp)
            for epoch in (1, 3, 8):
                (fold / f"epoch_{epoch:03d}.pt").touch()
            torch.save({"epoch": 5}, fold / "best_balanced.pt")
            training = {"checkpointing": {
                "explicit_epochs": {"epochs": [1, 3, 8, 12]},
                "selections": {"balanced": {"enabled": True, "filename": "best_balanced.pt"}},
            }}
            analysis = {"checkpoints": {"epochs": None, "selection": "balanced", "require_all_configured": True}}
            selected = discover_checkpoints(fold, training, analysis)
            self.assertEqual([epoch for epoch, _ in selected], [1, 3, 5])
            self.assertEqual(selected[-1][1].name, "best_balanced.pt")
            # Scheduled and best checkpoint at the same epoch contribute once.
            torch.save({"epoch": 3}, fold / "best_balanced.pt")
            selected = discover_checkpoints(fold, training, analysis)
            self.assertEqual([epoch for epoch, _ in selected], [1, 3])
            self.assertEqual(selected[-1][1].name, "best_balanced.pt")
            # An early best still contributes even before the first requested epoch.
            analysis["checkpoints"]["epochs"] = [8, 12]
            self.assertEqual([epoch for epoch, _ in discover_checkpoints(fold, training, analysis)], [3])
            analysis["checkpoints"]["epochs"] = [1, 2, 3]
            with self.assertRaises(FileNotFoundError):
                discover_checkpoints(fold, training, analysis)
            analysis["checkpoints"]["selection"] = "unknown"
            with self.assertRaises(ValueError):
                discover_checkpoints(fold, training, analysis)

    def test_direct_captum_score_uses_one_learning_rate_factor(self):
        from captum.influence import TracInCP
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "epoch_001.pt"
            source_model = _TinySegmentationModel()
            source_model.segmentation_head.weight.data.fill_(2.0)
            torch.save({
                "model_state_dict": source_model.state_dict(),
                "learning_rate_metadata": {
                    "tracin_learning_rates": {
                        "timing": "used_during_epoch", "values_by_group": {"decoder": 0.25},
                        "default_group_name": "decoder", "default_value": 0.25,
                    }
                },
            }, checkpoint)
            # L=(wx-y)^2. Gradients are 4 and 16, giving 0.25*4*16 = 16.
            train = TensorDataset(torch.tensor([[[[1.0]]]]), torch.tensor([[[0]]]))
            validation = TensorDataset(torch.tensor([[[[2.0]]]]), torch.tensor([[[0]]]))
            model = _TinySegmentationModel().eval()
            analysis = TracInCP(
                model, train, [str(checkpoint)],
                checkpoints_load_func=make_tracin_checkpoint_load_func("decoder"),
                layers=["segmentation_head"], loss_fn=lambda output, target: ((output[:, 0] - target.float()) ** 2).flatten(1).mean(1),
                batch_size=1, sample_wise_grads_per_batch=False,
            )
            result = analysis.influence((validation.tensors[0], validation.tensors[1]))
            self.assertAlmostEqual(result.item(), 16.0)

    def test_manifest_cache_and_dataset_use_selected_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "sample.png"
            loci_path = root / "sample_loci.png"
            inoculum_path = root / "sample_inoculum.png"
            Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(image_path)
            loci = np.zeros((4, 4), dtype=np.uint8)
            loci[:2, :2] = 255
            Image.fromarray(loci).save(loci_path)
            Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(inoculum_path)
            record = OriginalImageRecord(
                "sample.png", image_path, loci_path, 4, 4,
                {"loci": loci_path, "inoculum": inoculum_path},
            )
            training = {
                "patching": {"patch_size": 2, "mask_threshold": 127},
                "loss": {"iterations_csv": None, "static_patch_iterations": {"margin_iterations": 1, "round_up_to": 1}},
                "augmentations": {"normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}},
                "join_masks": {"enabled": False, "merge_with_loci": False},
            }
            analysis = {"seed": 42, "loss": training["loss"], "sampling": {
                "patches_per_image": 2,
                "category_quotas": dict(zip(CATEGORIES, (1, 0, 0, 1))),
                "shortage_priority": list(CATEGORIES),
            }}
            patches, summary = build_patch_manifest([record], training, analysis)
            self.assertEqual(len(patches), 2)
            self.assertEqual({patch.category for patch in patches}, {"background_only", "loci_only"})
            analysis['sampling']['mode'] = 'all'
            exhaustive, all_summary = build_patch_manifest([record], training, analysis)
            self.assertEqual([(p.x, p.y) for p in exhaustive], [(0, 0), (2, 0), (0, 2), (2, 2)])
            self.assertEqual(all_summary[0]['selected_background_only'], 3)
            self.assertTrue({p.patch_id for p in patches} < {p.patch_id for p in exhaustive})
            analysis['seed'] = 999
            self.assertEqual(exhaustive, build_patch_manifest([record], training, analysis)[0])
            cache = build_patch_cache(patches, root / "cache", training)
            self.assertEqual(np.load(cache[0], mmap_mode="r").shape, (2, 2, 2, 3))
            self.assertEqual(summary[0]["spatial_candidates"], 4)


    def test_analysis_sampling_and_checkpoint_validation(self):
        import yaml
        from copy import deepcopy
        baseline = yaml.safe_load(Path('tracin-hrnet/tracin-config.yaml').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'analysis.yaml'
            for settings in [None, [], {'enabled': 1}, {'enabled': 'false'},
                             {'iterations_per_checkpoint': 0}, {'iterations_per_checkpoint': True},
                             {'iterations_per_checkpoint': 1.5}]:
                config = deepcopy(baseline)
                config['loss']['soft_skeleton_checkpointing'] = settings
                path.write_text(yaml.safe_dump(config))
                with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, 'soft_skeleton_checkpointing'):
                    load_tracin_config(path)
            baseline['sampling']['mode'] = 'invalid'
            path.write_text(yaml.safe_dump(baseline))
            with self.assertRaisesRegex(ValueError, 'sampling.mode'):
                load_tracin_config(path)
            del baseline['sampling']['mode']
            path.write_text(yaml.safe_dump(baseline))
            self.assertEqual(load_tracin_config(path)['sampling']['mode'], 'stratified')

    def test_dedicated_hrnet_workflow(self):
        from types import SimpleNamespace
        from src.data.training_setup import build_splits
        from src.utils.config import load_config
        from src.analysis.tracin import build_analysis_model
        from src.analysis.tracin_layers import resolve_layers, layer_catalog
        training = load_config('tracin-hrnet/hrnetv2-w32-fcn.yaml')
        analysis = load_tracin_config('tracin-hrnet/tracin-config.yaml')
        validate_tracin_loss_matches_training(training, analysis)
        sources = [SimpleNamespace(source_id=f'image_{i}') for i in range(40)]
        splits, mode = build_splits(training, sources)
        self.assertEqual(mode, 'kfold')
        self.assertEqual(splits, build_splits(training, sources)[0])
        self.assertEqual(len(splits), 5)
        validation = []
        for split in splits:
            self.assertEqual((len(split.train_sources), len(split.val_sources)), (32, 8))
            self.assertFalse(set(split.train_sources) & set(split.val_sources))
            self.assertEqual(split.test_sources, [])
            validation.extend(split.val_sources)
        self.assertCountEqual(validation, [r.source_id for r in sources])
        self.assertEqual(training['train']['epochs'], 30)
        self.assertFalse(training['early_stopping']['enabled'])
        self.assertFalse(training['test_evaluation']['enabled'])
        self.assertFalse(training['join_masks']['evaluation_enabled'])
        checkpoints = training['checkpointing']
        self.assertEqual(checkpoints['primary'], 'val_loss')
        self.assertEqual([k for k, v in checkpoints['selections'].items() if v['enabled']], ['val_loss'])
        epochs = [1, 2, 3, 5, 8, 12, 17, 21, 25, 30]
        self.assertEqual(checkpoints['explicit_epochs']['epochs'], epochs)
        self.assertTrue(checkpoints['explicit_epochs']['enabled'])
        self.assertFalse(checkpoints['interval']['enabled'])
        self.assertFalse(checkpoints['save_last'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for epoch in epochs:
                (root / f'epoch_{epoch:03d}.pt').touch()
            (root / 'best_val_loss.pt').touch()
            self.assertEqual([e for e, _ in discover_checkpoints(root, training, analysis)], epochs)
        model = build_analysis_model(training)
        names = resolve_layers(model, analysis['layers'])
        self.assertEqual(names, ['decoder.conv_seg', 'decoder.convs.0.conv',
                                'encoder.stage4.2.branches.0.3.conv2',
                                'encoder.stage4.2.branches.3.3.conv2'])
        catalog = {r['name']: r for r in layer_catalog(model, training['optimizer'])}
        self.assertEqual([catalog[n]['optimizer_group'] for n in names],
                         ['decoder', 'decoder', 'encoder', 'encoder'])

    def test_hrnet_adaptive_checkpointed_sample_gradients(self):
        from copy import deepcopy
        from src.losses.factory import build_loss
        from src.analysis.tracin_layers import batch_layer_gradients
        torch.manual_seed(18)
        model = nn.Sequential(nn.Conv2d(3, 3, 1)).eval()
        inputs = torch.randn(4, 3, 12, 12)
        encoded = torch.zeros(4, 13, 12, dtype=torch.long)
        encoded[1, :12] = 2
        encoded[2, 3:9, 3:9] = 1
        encoded[3, 3:9, 3:9] = 1
        encoded[3, :3] = 2
        encoded[:, -1, 0] = 13
        config = load_tracin_config('tracin-hrnet/tracin-config.yaml')['loss']
        gradients = []
        for enabled in (False, True):
            loss_config = deepcopy(config)
            loss_config['soft_skeleton_checkpointing']['enabled'] = enabled
            loss = TracinAdaptiveLoss(build_loss(loss_config))
            gradients.append(batch_layer_gradients(model, ['0'], inputs, encoded, loss)['0'])
        for ordinary, checkpointed in zip(*gradients):
            torch.testing.assert_close(ordinary, checkpointed, rtol=1e-6, atol=1e-7)

    def test_config_rejects_non_positive_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("batch_size: 0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch_size"):
                load_tracin_config(path)

    def test_mean_adapter_equals_mean_of_individual_losses(self):
        logits = torch.tensor([
            [[[1.0, 2.0], [3.0, 4.0]]],
            [[[2.0, 4.0], [6.0, 8.0]]],
        ])
        encoded = torch.zeros((2, 3, 2), dtype=torch.long)
        batched = TracinAdaptiveLoss(_PixelLoss(), reduction="mean")(
            logits, encoded
        )
        individual = torch.stack([
            TracinAdaptiveLoss(_PixelLoss(), reduction="mean")(
                logits[index:index + 1], encoded[index:index + 1]
            )
            for index in range(2)
        ]).mean()
        torch.testing.assert_close(batched, individual)

    def test_tracin_tversky_parameters_must_match_training(self):
        defaults = {"tversky_alpha": .3, "tversky_beta": .7,
                    "tversky_smooth": 1e-6, "tversky_eps": 1e-7}
        validate_tracin_loss_matches_training({"loss": {}}, {"loss": defaults})
        for key, value in defaults.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_tracin_loss_matches_training(
                    {"loss": defaults}, {"loss": dict(defaults, **{key: value * 2})})

    def test_tracin_focal_parameters_must_match_training(self):
        validate_tracin_loss_matches_training(
            {"loss": {}}, {"loss": {"focal_gamma": 2.0, "focal_alpha": None}}
        )
        for key, value in (("focal_gamma", 1.0), ("focal_alpha", [1.0, 2.0, 3.0])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_tracin_loss_matches_training(
                    {"loss": {}}, {"loss": {key: value}}
                )

    def test_tracin_loss_must_match_training_loss(self):
        loss = {
            "name": "adaptive", "patch_type_weights": {}, "iterations": 4,
            "iterations_csv": None, "static_patch_iterations": {},
            "smooth": 1.0e-6, "cldice_smooth": 1.0,
        }
        validate_tracin_loss_matches_training(
            {"loss": loss}, {"loss": dict(loss)}
        )
        changed = dict(loss, iterations=5)
        with self.assertRaisesRegex(ValueError, "iterations"):
            validate_tracin_loss_matches_training(
                {"loss": loss}, {"loss": changed}
            )

    def test_resolves_refinement_classifier(self):
        model = _TinySegmentationModel()
        layers = resolve_final_head_layers(model)
        self.assertEqual(layers, ["segmentation_head"])
        validate_sample_wise_layers(model, layers)

    def test_tracin_checks_fixed_weighting_and_preserves_legacy_adaptive(self):
        validate_tracin_loss_matches_training({"loss": {}}, {"loss": {"weighting": "adaptive"}})
        with self.assertRaisesRegex(ValueError, "weighting"):
            validate_tracin_loss_matches_training(
                {"loss": {}}, {"loss": {"weighting": "fixed"}}
            )
        with self.assertRaisesRegex(ValueError, "fixed_weights"):
            validate_tracin_loss_matches_training(
                {"loss": {"weighting": "fixed"}},
                {"loss": {"weighting": "fixed", "fixed_weights": {}}},
            )


if __name__ == "__main__":
    unittest.main()

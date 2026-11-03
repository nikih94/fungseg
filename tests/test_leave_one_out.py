from __future__ import annotations

from copy import deepcopy
import csv
import json
import logging
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.data.leave_one_out import build_manifest, group_directory, stage_seed
from src.data.training_setup import prepare_training_inputs
from src.leave_one_out import execute, fingerprint, StageStore
from src.schedulers.factory import build_scheduler
from src.schedulers.fixed import expand_schedule, validate_schedule
from src.utils.config import load_config
from src.utils.io import save_csv, save_json, save_yaml
from src.utils.leave_one_out import fast_policy, initial_rates, nested_policy, validate_config


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 4, 1)
        self.head = torch.nn.Conv2d(4, 3, 1)

    def forward(self, value):
        return self.head(torch.relu(self.encoder(value)))


def tiny_inputs(root: Path, mode: str = "fast"):
    config = load_config("leave-one-out.yaml")
    for name in ("images", "loci", "inoculum"):
        (root / name).mkdir()
    rows = []
    for index in range(6):
        name = f"image_{index}.png"
        Image.fromarray(np.full((8, 8, 3), 60 + index, dtype=np.uint8)).save(root / "images" / name)
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[1:4, 1:4] = 255
        Image.fromarray(mask).save(root / "loci" / name)
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[5:7, 5:7] = 255
        Image.fromarray(mask).save(root / "inoculum" / name)
        rows.append({"filename": name, "split": "train" if index < 4 else ("val" if index == 4 else "test"),
                     "strain": "A" if index < 3 else "B", "medium": "X" if index % 2 else "Y"})
    save_csv(root / "metadata.csv", rows)
    config["paths"].update(images_dir=str(root / "images"), mask_dirs={"loci": str(root / "loci"), "inoculum": str(root / "inoculum")}, runs_dir=str(root / "runs"), outputs_dir=str(root / "outputs"))
    config["split"]["csv_path"] = str(root / "metadata.csv")
    config["leave_one_out"]["mode"] = mode
    config["cv"]["n_splits"] = 2
    config["train"].update(epochs=2, device="cpu", use_tqdm=False, mixed_precision=False)
    config["data"].update(num_workers=0, batch_size=2, pin_memory=False)
    config["patching"].update(patch_size=8, overlap=4, stride=4, min_foreground_pixels=0, filter_empty_patches=False)
    config["patching"]["train"]["scaled_context"]["enabled"] = False
    config["loss"]["iterations"] = 1
    config["loss"]["static_patch_iterations"]["enabled"] = False
    config["join_masks"].update(enabled=False, evaluation_enabled=False)
    config["augmentations"] = {"train": {}, "normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}}
    config["validation"]["full_image"]["batch_size"] = 2
    config["early_stopping"]["enabled"] = False
    inputs = prepare_training_inputs(config, logging.getLogger("loo_test"), discover_only=True)
    return config, inputs


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config("leave-one-out.yaml")

    def test_generated_config_defaults_and_full_schedule(self):
        validate_config(self.config)
        self.assertEqual(self.config["leave_one_out"]["mode"], "fast")
        self.assertEqual(self.config["split"]["group_column"], "strain")
        policy = fast_policy(self.config)
        model = TinyModel()
        from src.optim.factory import build_optimizer
        optimizer = build_optimizer(model, self.config["optimizer"])
        scheduler = build_scheduler(optimizer, {"name": "fixed", "schedule": policy["schedule"]})
        for epoch in range(1, 46):
            factor = 1 if epoch < 27 else (0.5 if epoch < 39 else 0.25)
            self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-5 * factor, 1e-4 * factor])
            scheduler.step()
        self.assertEqual(len(policy["per_epoch_rates"]), 40)
        self.config["train"]["epochs"] = 26
        self.assertEqual(fast_policy(self.config)["per_epoch_rates"][-1]["decoder"], 1e-4)
        self.config["train"]["epochs"] = 45
        self.assertEqual(fast_policy(self.config)["per_epoch_rates"][-1]["decoder"], 2.5e-5)

    def test_invalid_schedules(self):
        rates = initial_rates(self.config)
        for schedule in ([], [{"start_epoch": 2, "rates": rates}],
                         [{"start_epoch": 1, "rates": {"wrong": 1}}],
                         [{"start_epoch": 1, "rates": {"encoder": float("nan"), "decoder": 1e-4}}],
                         [{"start_epoch": 1, "rates": rates}, {"start_epoch": 1, "rates": rates}],
                         [{"start_epoch": 1, "rates": {"encoder": 1e-6, "decoder": 1e-4}}]):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                validate_schedule(schedule, rates)

    def test_nested_mean_ties_missing_and_reductions(self):
        self.config["leave_one_out"]["mode"] = "nested"
        histories = [[{"epoch": 1, "val_balanced": 0.1}, {"epoch": 4, "val_balanced": 0.8},
                      {"epoch": 5, "val_balanced": 0.8}] for _ in range(4)]
        histories[0].append({"epoch": 2, "val_balanced": 1})
        events = [[{"epoch": 1}, {"epoch": 2}], [{"epoch": 2}, {"epoch": 2}],
                  [{"epoch": 2}, {"epoch": 2}], []]
        policy = nested_policy(self.config, histories, events)
        self.assertEqual(policy["final_epoch"], 4)
        self.assertEqual([row["epoch"] for row in policy["mean_validation_curve"]], [1, 4, 5])
        self.assertEqual([row["support"] for row in policy["reductions"]], [3, 3])
        self.assertEqual(policy["per_epoch_rates"][1]["decoder"], 1e-4)
        self.assertEqual(policy["per_epoch_rates"][2]["decoder"], 2.5e-5)
        with self.assertRaises(ValueError):
            nested_policy(self.config, [histories[0]], [[]])

    def test_nested_median_rounding_floor_epsilon_and_no_support(self):
        histories = [[{"epoch": 10, "val_balanced": 1}] for _ in range(4)]
        events = [[{"epoch": epoch}] for epoch in (1, 2, 3, 4)]
        policy = nested_policy(self.config, histories, events)
        self.assertEqual(policy["reductions"][0]["epoch"], 3)
        self.config["scheduler"]["min_lr"] = {"encoder": 9e-6, "decoder": 9e-5}
        policy = nested_policy(self.config, histories, events)
        self.assertEqual(policy["per_epoch_rates"][3]["encoder"], 9e-6)
        self.config["scheduler"]["eps"] = 1
        self.assertEqual(nested_policy(self.config, histories, events)["per_epoch_rates"][-1]["decoder"], 1e-4)
        self.assertEqual(len(nested_policy(self.config, histories, [events[0], [], [], []])["schedule"]), 1)

    def test_mode_specific_validation(self):
        self.config["cv"]["n_splits"] = 999
        validate_config(self.config)
        self.config["leave_one_out"]["mode"] = "invalid"
        with self.assertRaises(ValueError):
            validate_config(self.config)


class MembershipTests(unittest.TestCase):
    def test_both_groupings_and_nested_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, inputs = tiny_inputs(Path(temporary), "nested")
            for column in ("strain", "medium"):
                config["split"]["group_column"] = column
                manifest = build_manifest(config, inputs.original_records)
                self.assertEqual(manifest, build_manifest(config, inputs.original_records))
                for group in manifest["outer_groups"]:
                    covered = []
                    for fold in group["inner"]:
                        self.assertFalse(set(fold["train"] + fold["validation"]) & set(group["test"]))
                        self.assertFalse(set(fold["train"]) & set(fold["validation"]))
                        covered.extend(fold["validation"])
                    self.assertEqual(sorted(covered), sorted(group["development"]))
            config["leave_one_out"]["mode"] = "fast"
            config["cv"]["n_splits"] = 999
            self.assertTrue(all(not group["inner"] for group in build_manifest(config, inputs.original_records)["outer_groups"]))
            self.assertNotEqual(group_directory("a/b"), group_directory("a b"))
            self.assertEqual(stage_seed(1, "A", "refit"), stage_seed(1, "A", "refit"))

    def test_metadata_errors_and_unavailable_warning(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, inputs = tiny_inputs(root)
            path = root / "metadata.csv"
            original = path.read_text()
            for contents in (original.replace(",A,", ",,", 1), original + original.splitlines()[1] + "\n",
                             "\n".join(original.splitlines()[:-1]), original.replace(",B,", ",A,")):
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    build_manifest(config, inputs.original_records)
            path.write_text(original + "future.png,test,C,Z\n")
            with self.assertWarnsRegex(RuntimeWarning, "future.png"):
                manifest = build_manifest(config, inputs.original_records)
            self.assertEqual(len(manifest["outer_groups"]), 2)


class WorkflowTests(unittest.TestCase):
    def test_real_fast_and_nested_workflows_and_resume(self):
        torch.set_num_threads(1)
        for mode in ("fast", "nested"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config, inputs = tiny_inputs(root, mode)
                manifest = build_manifest(config, inputs.original_records)
                run = root / "run"
                store = StageStore(run, fingerprint(config), False)
                models = []
                def model_factory(_):
                    model = TinyModel()
                    models.append(model)
                    return model
                from src.engine.trainer import Trainer
                original_validation = Trainer._evaluate_full_images
                validations = []
                def validation(trainer, *args, **kwargs):
                    self.assertFalse(trainer.refit)
                    validations.append(1)
                    return original_validation(trainer, *args, **kwargs)
                with patch("src.train.build_model", side_effect=model_factory), patch("src.inference.test_evaluation.build_model", side_effect=lambda _: TinyModel()), patch.object(Trainer, "_evaluate_full_images", validation):
                    execute(config, inputs, manifest, run, store, torch.device("cpu"), logging.getLogger("loo_test"))
                # Queue completion validation uses the holdout artifacts for both modes.
                save_yaml(run / "config.yaml", config)
                (run / "metadata.csv").write_bytes(Path(config["split"]["csv_path"]).read_bytes())
                save_json(run / "split_manifest.json", manifest)
                from src.utils.experiment_runner import validate_run_artifacts
                validate_run_artifacts(run, config)
                self.assertEqual(len(models), 2 if mode == "fast" else 6)
                self.assertEqual(bool(validations), mode == "nested")
                for group in manifest["outer_groups"]:
                    outer = run / "outer_groups" / group["directory"]
                    history = json.loads((outer / "refit" / "metrics.json").read_text())["history"]
                    policy = json.loads((outer / "policy" / "refit_policy.json").read_text())
                    self.assertEqual(len(history), policy["final_epoch"])
                    self.assertTrue(all(not any(key.startswith("val_") for key in row) for row in history))
                    self.assertTrue((outer / "refit" / "final.pt").is_file())
                    self.assertFalse((outer / "refit" / "best_balanced.pt").exists())
                    if mode == "fast":
                        self.assertFalse((outer / "inner").exists())
                        self.assertFalse((outer / "policy" / "mean_validation_curve.csv").exists())
                def unexpected(*args, **kwargs):
                    self.fail("Completed stage reran")
                execute(config, inputs, manifest, run, StageStore(run, fingerprint(config), True),
                        torch.device("cpu"), logging.getLogger("loo_test"), train_fn=unexpected, evaluate_fn=unexpected)
                self.assertTrue((run / "comparison" / "per_image_comparison.csv").is_file())
                with self.assertRaises(ValueError):
                    StageStore(run, "changed", True)

    def test_interrupted_stage_restarts_and_completed_sibling_survives(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = StageStore(root, "signature", False)
            def succeed(path):
                (path / "done").write_text("ok")
                return {"seed": 42}
            store.run("first", root / "first", succeed, ["done"])
            def fail(path):
                (path / "partial").write_text("partial")
                raise RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                store.run("second", root / "second", fail, ["done"])
            store = StageStore(root, "signature", True)
            store.run("second", root / "second", succeed, ["done"])
            self.assertFalse((root / "second" / "partial").exists())
            self.assertTrue((root / "first" / "done").exists())

    def test_ordinary_training_still_runs_after_stage_extraction(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _ = tiny_inputs(root)
            config["split"]["mode"] = "csv"
            save_yaml(root / "config.yaml", config)
            from src.train import main
            with patch("sys.argv", ["train", "--config", str(root / "config.yaml"), "--run-dir", str(root / "ordinary")]), patch("src.train.build_model", side_effect=lambda _: TinyModel()), patch("src.inference.test_evaluation.build_model", side_effect=lambda _: TinyModel()):
                main()
            with (root / "ordinary" / "fold_metrics.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertGreater(int(rows[0]["num_train_patches"]), 0)

    def test_cli_saved_config_roundtrip_and_policy_tampering(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _ = tiny_inputs(root)
            config["data"]["train_patch_cache"]["enabled"] = False
            config_path = root / "config.yaml"
            save_yaml(config_path, config)
            from src.leave_one_out import main
            run = root / "queue" / "assigned"
            with patch("sys.argv", ["leave_one_out", "--config", str(config_path), "--run-dir", str(run)]), patch("src.train.build_model", side_effect=lambda _: TinyModel()), patch("src.inference.test_evaluation.build_model", side_effect=lambda _: TinyModel()):
                main()
            from src.utils.experiment_runner import validate_run_artifacts
            validate_run_artifacts(run, config)
            with patch("sys.argv", ["leave_one_out", "--config", str(config_path), "--run-dir", str(run)]), self.assertRaises(FileExistsError):
                main()
            with patch("sys.argv", ["leave_one_out", "--resume-run", str(run), "--run-dir", str(run)]), self.assertRaises(SystemExit):
                main()
            with patch("sys.argv", ["leave_one_out", "--resume-run", str(run)]), patch("src.train.build_model", side_effect=AssertionError("Unexpected training")):
                main()
            policy_file = next((run / "outer_groups").glob("*/policy/refit_policy.json"))
            policy = json.loads(policy_file.read_text())
            policy["final_epoch"] += 1
            save_json(policy_file, policy)
            with patch("sys.argv", ["leave_one_out", "--resume-run", str(run)]), self.assertRaisesRegex(ValueError, "Frozen policy"):
                main()

    def test_explicit_evaluation_uses_optional_join_masks_and_ignores_csv_split(self):
        from src.inference.test_evaluation import run_test_evaluation
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, inputs = tiny_inputs(root)
            (root / "join").mkdir()
            join = np.zeros((8, 8), dtype=np.uint8)
            join[1:4, 1:4] = 255
            Image.fromarray(join).save(root / "join" / "image_0.png")
            config["join_masks"].update(evaluation_enabled=True, masks_dir=str(root / "join"))
            result = run_test_evaluation(root / "unused.pt", config, root / "evaluation", torch.device("cpu"),
                                         model=TinyModel(), records=[inputs.original_records[0]])
            self.assertEqual(result["num_test_images"], 1)
            self.assertEqual(result["num_join_images"], 1)
            with (root / "evaluation" / "test_metrics.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["source_id"], inputs.original_records[0].source_id)
            self.assertTrue(list((root / "evaluation").rglob("*.png")))

    def test_inner_scores_are_averaged_per_image_before_pooling(self):
        from src.analysis.leave_one_out import comparison_rows
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evaluations = []
            for group, sources in (("A", ["one"]), ("B", ["two", "three", "four"])):
                for model, value in (("inner_0", 1.0 if group == "A" else 0.0), ("inner_1", 0.0), ("refit", 0.5)):
                    directory = root / group / model
                    save_csv(directory / "test_metrics.csv", [{"source_id": name, "dice": value} for name in sources])
                    evaluations.append({"group": group, "model": model, "epoch": 1, "training_seconds": 1,
                                        "result": {"output_dir": str(directory), "num_test_images": len(sources), "mean_dice": value}})
            rows, images = comparison_rows(evaluations)
            pooled = next(row for row in rows if row["group"] == "pooled_image_mean" and row["model"] == "inner_mean")
            self.assertEqual(pooled["dice"], 0.125)
            self.assertEqual(len([row for row in images if row["model"] == "inner_mean"]), 4)

    def test_group_and_image_weighting(self):
        from src.analysis.leave_one_out import comparison_rows
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evaluations = []
            for group, values in (("A", [1.0]), ("B", [0.0, 0.0, 0.0])):
                path = root / group
                save_csv(path / "test_metrics.csv", [{"source_id": str(i), "dice": value} for i, value in enumerate(values)])
                evaluations.append({"group": group, "model": "refit", "epoch": 1, "training_seconds": 1,
                                    "result": {"output_dir": str(path), "num_test_images": len(values), "mean_dice": sum(values) / len(values)}})
            rows, _ = comparison_rows(evaluations)
            self.assertEqual(next(row["dice"] for row in rows if row["group"] == "group_mean"), 0.5)
            self.assertEqual(next(row["dice"] for row in rows if row["group"] == "pooled_image_mean"), 0.25)


class MinimumRateRegressionTests(unittest.TestCase):
    def test_list_scalar_and_mapping_floors_are_equivalent(self):
        from src.utils.leave_one_out import minimum_rates
        config = load_config('leave-one-out.yaml')
        config['leave_one_out']['mode'] = 'nested'
        config['cv']['n_splits'] = 2
        config['scheduler'].update(name='reduce_on_plateau', monitor='val_loss', factor=0.5)
        config['scheduler']['min_lr'] = [1e-6, 2e-5]
        validate_config(config)
        expected = {'encoder': 1e-6, 'decoder': 2e-5}
        self.assertEqual(minimum_rates(config), expected)
        histories = [[{'epoch': 1, 'val_balanced': 0.2}, {'epoch': 2, 'val_balanced': 0.8}]] * 2
        events = [[{'epoch': 1}]] * 2
        list_policy = nested_policy(config, histories, events)
        config['scheduler']['min_lr'] = expected
        self.assertEqual(list_policy, nested_policy(config, histories, events))
        config['scheduler']['min_lr'] = 1e-6
        self.assertEqual(minimum_rates(config), {'encoder': 1e-6, 'decoder': 1e-6})
        for value in ([1e-6], [1e-6, float('nan')], [-1, 0], {'wrong': 0}):
            config['scheduler']['min_lr'] = value
            with self.assertRaises(ValueError):
                validate_config(config)



if __name__ == "__main__":
    unittest.main()

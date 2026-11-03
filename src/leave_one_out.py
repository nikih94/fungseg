"""Nested or fixed-policy fast leave-one-group-out evaluation CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from src.data.folds import SplitDefinition
from src.data.leave_one_out import build_manifest
from src.data.training_setup import prepare_training_inputs, SOFT_CLDICE_LOSS_NAMES
from src.utils.config import load_config
from src.utils.io import save_csv, save_yaml
from src.utils.leave_one_out import validate_config, fast_policy, nested_policy, stage_config
from src.utils.logging import setup_logger
from src.utils.run_resume import atomic_json


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class StageStore:
    """Commit stage completion only after all outputs have been successfully written."""

    def __init__(self, run: Path, signature: str, resume: bool):
        self.path = run / "run_state.json"
        if resume:
            self.state = json.loads(self.path.read_text())
            if self.state["signature"] != signature:
                raise ValueError("Saved configuration, metadata, or memberships changed; cannot resume.")
        else:
            self.state = {"signature": signature, "completed": {}, "status": "running"}
            atomic_json(self.path, self.state)

    def run(self, key: str, directory: Path, action, required: list[str]) -> dict:
        if key in self.state["completed"]:
            if not all((directory / name).is_file() for name in required + ["stage_result.json"]):
                raise RuntimeError(f"Completed stage has missing artifacts: {key}")
            return json.loads((directory / "stage_result.json").read_text())
        self.state.update(status="running", active_stage=key)
        atomic_json(self.path, self.state)
        # Only the current incomplete stage is disposable; successful siblings survive.
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        try:
            result = action(directory)
            if not all((directory / name).is_file() for name in required):
                raise RuntimeError(f"Stage did not produce required artifacts: {key}")
            atomic_json(directory / "stage_result.json", result)
            self.state["completed"][key] = True
            self.state.update(active_stage=None)
            atomic_json(self.path, self.state)
            return result
        except BaseException:
            self.state.update(status="failed")
            atomic_json(self.path, self.state)
            raise


def train_stage(config: dict, inputs, group: dict, split: SplitDefinition, directory: Path,
                device, logger, *, policy: dict | None, seed: int) -> dict:
    from src.data.patch_cache import build_static_patch_cache
    from src.train import run_training_stage
    from src.utils.seed import set_seed

    cfg = stage_config(config, seed, policy)
    set_seed(seed)
    cache = None
    started = time.perf_counter()
    try:
        if cfg["data"]["train_patch_cache"]["enabled"]:
            # Never decode/cache a held-out source, even when sharing inner setup.
            records = [record for record in inputs.original_records if record.source_id in set(split.train_sources)]
            static = cfg["loss"].get("static_patch_iterations", {})
            merge = bool(cfg.get("join_masks", {}).get("merge_with_loci", False))
            cache = build_static_patch_cache(
                records, directory, {**cfg["patching"], "include_join_masks": merge},
                segmentation_mode=cfg["segmentation"]["mode"], merge_join_masks=merge,
                compute_soft_cldice_iterations=(inputs.soft_cldice_iterations is None
                    and cfg["loss"]["name"].lower() in SOFT_CLDICE_LOSS_NAMES
                    and bool(static.get("enabled", True))),
                iteration_margin=int(static.get("margin_iterations", 10)),
                iteration_round_up_to=int(static.get("round_up_to", 10)))
        result = run_training_stage(
            cfg, inputs.original_records, split, directory, device, logger,
            fives_patch_records=inputs.fives_patch_records,
            soft_cldice_iterations=inputs.soft_cldice_iterations, static_cache=cache,
            refit=policy is not None)
        events_file = directory / "lr_reductions.json"
        result["lr_reductions"] = json.loads(events_file.read_text())["events"] if events_file.exists() else []
        if not events_file.exists():
            atomic_json(events_file, {"events": []})
            save_csv(directory / "lr_reductions.csv", [])
        result["training_seconds"] = time.perf_counter() - started
        result["seed"] = seed
        return result
    finally:
        if cache is not None:
            cache.cleanup()


def execute(config: dict, inputs, manifest: dict, run: Path, store: StageStore, device, logger,
            *, train_fn=train_stage, evaluate_fn=None) -> None:
    from src.analysis.leave_one_out import write_comparison, write_policy_plot
    if evaluate_fn is None:
        from src.inference.test_evaluation import run_test_evaluation
        evaluate_fn = run_test_evaluation
    all_evaluations = []
    mode = config["leave_one_out"]["mode"]
    for group in manifest["outer_groups"]:
        root = run / "outer_groups" / group["directory"]
        prefix = group["directory"]
        inner = []
        for fold in group["inner"]:
            directory = root / "inner" / f"fold_{fold['fold']}"
            split = SplitDefinition(fold["train"], fold["validation"], [])
            name = config["checkpointing"]["selections"]["balanced"]["filename"]
            result = store.run(f"{prefix}/inner/{fold['fold']}", directory,
                lambda path: train_fn(config, inputs, group, split, path, device, logger,
                                      policy=None, seed=fold["seed"]),
                ["metrics.csv", "metrics.json", name])
            inner.append((directory, result))

        def freeze(path: Path) -> dict:
            policy = (fast_policy(config) if mode == "fast" else nested_policy(
                config, [result["history"] for _, result in inner],
                [result["lr_reductions"] for _, result in inner]))
            policy.update(group=group["group"], seed=group["refit_seed"],
                          development=group["development"], test=group["test"])
            atomic_json(path / "refit_policy.json", policy)
            save_csv(path / "fixed_lr_schedule.csv", [
                {"epoch": row["epoch"], "lr": row.get("decoder", row.get("default")),
                 **{f"{key}_lr": value for key, value in row.items() if key != "epoch"}}
                for row in policy["per_epoch_rates"]])
            if mode == "nested":
                save_csv(path / "mean_validation_curve.csv", policy["mean_validation_curve"])
                write_policy_plot(path, policy["mean_validation_curve"])
            return policy

        policy = store.run(f"{prefix}/policy", root / "policy", freeze,
                           ["refit_policy.json", "fixed_lr_schedule.csv"] +
                           (["mean_validation_curve.csv", "mean_validation_curve.png"] if mode == "nested" else []))
        expected = fast_policy(config) if mode == "fast" else nested_policy(
            config, [result["history"] for _, result in inner], [result["lr_reductions"] for _, result in inner])
        saved_policy = json.loads((root / "policy" / "refit_policy.json").read_text())
        if saved_policy != policy or any(policy.get(key) != value for key, value in expected.items()):
            raise ValueError("Frozen policy does not match saved training inputs.")
        evaluations = []
        held_out = [record for record in inputs.original_records if record.source_id in set(group["test"])]

        def evaluate(directory: Path, result: dict, checkpoint: str, model_name: str, epoch: int) -> None:
            evaluation = store.run(f"{prefix}/evaluate/{model_name}", directory / "test-evaluation",
                lambda path: evaluate_fn(directory / checkpoint, config, path, device, records=held_out),
                ["summary.json", "test_metrics.csv"])
            evaluations.append({"group": group["group"], "model": model_name, "epoch": epoch,
                                "training_seconds": result["training_seconds"],
                                "history": result["history"], "result": evaluation})

        if config["leave_one_out"]["evaluate_inner_checkpoints"]:
            for index, (directory, result) in enumerate(inner):
                evaluate(directory, result, config["checkpointing"]["selections"]["balanced"]["filename"],
                         f"inner_{index}", result["best_epoch"])
        split = SplitDefinition(group["development"], [], [])
        directory = root / "refit"
        result = store.run(f"{prefix}/refit", directory,
            lambda path: train_fn(config, inputs, group, split, path, device, logger,
                                  policy=policy, seed=group["refit_seed"]),
            ["final.pt", "metrics.csv", "metrics.json"])
        evaluate(directory, result, "final.pt", "refit", policy["final_epoch"])
        write_comparison(root / "comparison", evaluations, mode)
        all_evaluations.extend(evaluations)
        write_comparison(run / "comparison", all_evaluations, mode)
    store.state.update(status="complete", active_stage=None)
    atomic_json(store.path, store.state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config")
    source.add_argument("--resume-run")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--run-dir", type=Path, help="Exact new run directory (used by experiment queues)")
    args = parser.parse_args()
    if args.run_dir is not None and args.resume_run:
        parser.error("--run-dir cannot be combined with --resume-run")
    resume = Path(args.resume_run).resolve() if args.resume_run else None
    config = load_config(resume / "config.yaml" if resume else args.config or "leave-one-out.yaml")
    validate_config(config)
    assigned_run = args.run_dir.resolve() if args.run_dir is not None else None
    if assigned_run is not None:
        if assigned_run.exists():
            raise FileExistsError(f"Run directory already exists: {assigned_run}")
        config["paths"]["runs_dir"] = str(assigned_run.parent)
        config["paths"]["outputs_dir"] = str(assigned_run / "outputs")
    import logging
    inputs = prepare_training_inputs(config, logging.getLogger(__name__), discover_only=True)
    manifest = build_manifest(config, inputs.original_records)
    metadata = Path(config["split"]["csv_path"]).read_bytes()
    signature = fingerprint({"config": config, "metadata": hashlib.sha256(metadata).hexdigest(),
                             "manifest": manifest})
    if args.validate_only:
        if resume:
            StageStore(resume, signature, True)
        print(json.dumps({"mode": manifest["mode"], "group_column": manifest["group_column"],
                          "training_jobs": sum(1 + len(group["inner"]) for group in manifest["outer_groups"]),
                          "policy": fast_policy(config) if manifest["mode"] == "fast" else "inner-CV derived",
                          "groups": [{"group": group["group"], "train_images": len(group["development"]),
                                      "test_images": len(group["test"])} for group in manifest["outer_groups"]]}, indent=2))
        return
    from src.train import create_run_dir, configure_torch_multiprocessing, resolve_device
    if assigned_run is not None:
        assigned_run.mkdir(parents=True, exist_ok=False)
    run = assigned_run or resume or create_run_dir(Path(config["paths"]["runs_dir"]), config["project"]["name"])
    if resume:
        if json.loads((run / "split_manifest.json").read_text()) != manifest or (run / "metadata.csv").read_bytes() != metadata:
            raise ValueError("Saved metadata or split membership differs from current inputs.")
    else:
        save_yaml(run / "config.yaml", config)
        (run / "metadata.csv").write_bytes(metadata)
        atomic_json(run / "split_manifest.json", manifest)
    store = StageStore(run, signature, resume is not None)
    configure_torch_multiprocessing()
    logger = setup_logger("leave_one_out", run / "logs")
    logger.info("Leave-one-group-out %s run: %s", manifest["mode"], run)
    execute(config, inputs, manifest, run, store, resolve_device(config["train"]["device"]), logger)


if __name__ == "__main__":
    main()

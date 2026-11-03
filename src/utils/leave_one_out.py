"""Configuration and frozen refit policies for leave-one-group-out runs."""
from __future__ import annotations

from copy import deepcopy
import math
import statistics
from pathlib import Path

from src.schedulers.fixed import expand_schedule, validate_schedule

DEFAULT_LEAVE_ONE_OUT = {
    "mode": "nested",
    "epoch_selection": {"monitor": "balanced", "mode": "max"},
    "lr_schedule": {"aggregation": "median", "minimum_fold_fraction": 0.75},
    "evaluate_inner_checkpoints": True,
    "fast": {"lr_schedule": []},
}


def initial_rates(config: dict) -> dict[str, float]:
    optimizer = config["optimizer"]
    if "encoder_lr" in optimizer:
        return {"encoder": float(optimizer["encoder_lr"]), "decoder": float(optimizer["decoder_lr"])}
    return {"default": float(optimizer["lr"])}


def minimum_rates(config: dict) -> dict[str, float]:
    names = list(initial_rates(config))
    value = config["scheduler"].get("min_lr", 0)
    if isinstance(value, (list, tuple)):
        if len(value) != len(names):
            raise ValueError("Nested min_lr must have one value per optimizer group.")
        value = dict(zip(names, value))
    elif not isinstance(value, dict):
        value = dict.fromkeys(names, value)
    if set(value) != set(names):
        raise ValueError("Nested minimum learning-rate groups must match the optimizer.")
    try:
        floors = {name: float(value[name]) for name in names}
    except (TypeError, ValueError) as error:
        raise ValueError("Nested min_lr values must be finite non-negative numbers.") from error
    if any(not math.isfinite(v) or v < 0 for v in floors.values()):
        raise ValueError("Nested min_lr values must be finite non-negative numbers.")
    return floors


def fast_schedule(config: dict) -> list[dict]:
    entries = config["leave_one_out"]["fast"]["lr_schedule"]
    if not isinstance(entries, list):
        raise ValueError("leave_one_out.fast.lr_schedule must be a list.")
    schedule = []
    for entry in entries:
        if not isinstance(entry, dict) or "start_epoch" not in entry:
            raise ValueError("Every fast LR schedule entry requires start_epoch.")
        if set(entry) - {"start_epoch", "lr", "encoder_lr", "decoder_lr"}:
            raise ValueError("Fast schedule supports lr or encoder_lr/decoder_lr only.")
        schedule.append({"start_epoch": entry["start_epoch"],
                         "rates": {("default" if key == "lr" else key.removesuffix("_lr")): value
                                   for key, value in entry.items() if key != "start_epoch"}})
    return schedule


def validate_config(config: dict) -> None:
    settings = config["leave_one_out"]
    if config["split"]["mode"] != "leave_one_group_out":
        raise ValueError("This workflow requires split.mode: leave_one_group_out.")
    if settings["mode"] not in {"fast", "nested"}:
        raise ValueError("leave_one_out.mode must be fast or nested.")
    epochs = config["train"]["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("train.epochs must be a positive integer.")
    if settings["mode"] == "fast":
        validate_schedule(fast_schedule(config), initial_rates(config))
    else:
        minimum_rates(config)
        if config["scheduler"]["name"] != "reduce_on_plateau" or config["scheduler"].get("monitor") != "val_loss":
            raise ValueError("Nested training requires ReduceLROnPlateau monitoring val_loss.")
        if settings["epoch_selection"] != {"monitor": "balanced", "mode": "max"}:
            raise ValueError("Nested epoch selection requires balanced/max.")
        fraction = float(settings["lr_schedule"]["minimum_fold_fraction"])
        if not 0 < fraction <= 1 or settings["lr_schedule"]["aggregation"] != "median":
            raise ValueError("Nested LR aggregation requires median and a fraction in (0, 1].")
        balanced = config["checkpointing"]["selections"].get("balanced", {})
        if not balanced.get("enabled") or balanced.get("monitor") != "val_balanced" or balanced.get("mode") != "max":
            raise ValueError("Nested training requires an enabled balanced/max checkpoint.")


def fast_policy(config: dict) -> dict:
    schedule = fast_schedule(config)
    validate_schedule(schedule, initial_rates(config))
    epochs = config["train"]["epochs"]
    return {"mode": "fast", "provenance": "user_supplied_previous_training",
            "final_epoch": epochs, "schedule": schedule,
            "per_epoch_rates": expand_schedule(schedule, epochs)}


def nested_policy(config: dict, histories: list[list[dict]], events: list[list[dict]]) -> dict:
    if len(histories) != int(config["cv"]["n_splits"]) or len(events) != len(histories):
        raise ValueError("Policy derivation requires all inner folds.")
    by_epoch = [{int(row["epoch"]): row for row in history} for history in histories]
    curve = []
    for epoch in sorted(set().union(*(set(fold) for fold in by_epoch))):
        values = [float(fold[epoch]["val_balanced"]) for fold in by_epoch
                  if epoch in fold and fold[epoch].get("val_balanced") is not None]
        if len(values) != len(histories) or not all(math.isfinite(value) for value in values):
            continue
        curve.append({"epoch": epoch, "mean": statistics.mean(values),
                      "std": statistics.pstdev(values), "count": len(values)})
    if not curve:
        raise ValueError("No complete finite inner validation epoch is available.")
    final_epoch = max(curve, key=lambda row: (row["mean"], -row["epoch"]))["epoch"]
    required = math.ceil(float(config["leave_one_out"]["lr_schedule"]["minimum_fold_fraction"]) * len(histories))
    reductions = []
    for ordinal in range(max(map(len, events), default=0)):
        epochs = [int(fold[ordinal]["epoch"]) for fold in events if len(fold) > ordinal]
        if len(epochs) >= required:
            epoch = math.ceil(statistics.median(epochs))
            reductions.append({"ordinal": ordinal + 1, "epoch": epoch, "support": len(epochs),
                               "applied": epoch < final_epoch})
    rates = initial_rates(config)
    schedule = [{"start_epoch": 1, "rates": dict(rates)}]
    scheduler = config["scheduler"]
    floors = minimum_rates(config)
    factor, epsilon = float(scheduler["factor"]), float(scheduler.get("eps", 1e-8))
    for reduction in sorted(reductions, key=lambda row: (row["epoch"], row["ordinal"])):
        if not reduction["applied"]:
            continue
        for name, previous in rates.items():
            value = max(previous * factor, float(floors[name]))
            if previous - value > epsilon:
                rates[name] = value
        start = reduction["epoch"] + 1
        if schedule[-1]["start_epoch"] == start:
            schedule[-1]["rates"] = dict(rates)
        else:
            schedule.append({"start_epoch": start, "rates": dict(rates)})
    validate_schedule(schedule, initial_rates(config))
    return {"mode": "nested", "final_epoch": final_epoch, "mean_validation_curve": curve,
            "source_events": events, "reductions": reductions, "required_support": required,
            "schedule": schedule, "per_epoch_rates": expand_schedule(schedule, final_epoch)}


def stage_config(config: dict, seed: int, policy: dict | None = None) -> dict:
    result = deepcopy(config)
    result["train"]["seed"] = seed
    result["early_stopping"]["enabled"] = False
    if policy is not None:
        result["train"]["epochs"] = policy["final_epoch"]
        result["scheduler"] = {"name": "fixed", "schedule": policy["schedule"]}
    else:
        result["checkpointing"]["primary"] = "balanced"
    return result


def validate_run_artifacts(run: Path, config: dict) -> None:
    """Check completed holdout stages before a queue records or reuses success."""
    import csv
    import json

    state = json.loads((run / "run_state.json").read_text())
    manifest = json.loads((run / "split_manifest.json").read_text())
    if state.get("status") != "complete":
        raise ValueError("Leave-one-out run is not complete")
    if (manifest.get("mode") != config["leave_one_out"]["mode"]
            or manifest.get("group_column") != config["split"]["group_column"]):
        raise ValueError("Leave-one-out manifest does not match the configured workflow")
    groups = manifest.get("outer_groups", [])
    if len(groups) < 2 or len({group["directory"] for group in groups}) != len(groups):
        raise ValueError("Missing or duplicate leave-one-out groups")

    def require(directory, names):
        for name in names:
            if not (directory / name).is_file():
                raise FileNotFoundError(f"Missing leave-one-out artifact: {directory / name}")

    def stage(key, directory, names):
        if not state.get("completed", {}).get(key):
            raise ValueError(f"Incomplete leave-one-out stage: {key}")
        require(directory, [*names, "stage_result.json"])

    def evaluation(prefix, model, directory, source_ids):
        folder = directory / "test-evaluation"
        stage(f"{prefix}/evaluate/{model}", folder, ["summary.json", "test_metrics.csv"])
        summary = json.loads((folder / "summary.json").read_text())
        with (folder / "test_metrics.csv").open(newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("source_id") != "mean"]
        if (not source_ids or len(rows) != len(source_ids)
                or {row.get("source_id") for row in rows} != set(source_ids)
                or summary.get("num_test_images") != len(source_ids)):
            raise ValueError(f"Incomplete held-out image membership: {folder}")
        for row in rows:
            scores = [value for key, value in row.items()
                      if key.startswith(("dice", "iou", "f1", "precision", "recall")) and value not in (None, "")]
            if not scores or not all(math.isfinite(float(value)) for value in scores):
                raise ValueError(f"No finite held-out image scores: {folder}, {row.get('source_id')}")

    require(run, ["config.yaml", "metadata.csv", "comparison/report.json", "comparison/summary.csv"])
    for group in groups:
        prefix = group["directory"]
        root = run / "outer_groups" / prefix
        expected_folds = (int(config["cv"]["n_splits"]) if manifest["mode"] == "nested" else 0)
        folds = group["inner"]
        if len(folds) != expected_folds or {fold["fold"] for fold in folds} != set(range(expected_folds)):
            raise ValueError(f"Incomplete inner-fold membership: {prefix}")
        stage(f"{prefix}/policy", root / "policy", ["refit_policy.json", "fixed_lr_schedule.csv"])
        stage(f"{prefix}/refit", root / "refit", ["final.pt", "metrics.csv", "metrics.json"])
        evaluation(prefix, "refit", root / "refit", group["test"])
        for fold in folds:
            index = fold["fold"]
            directory = root / "inner" / f"fold_{index}"
            checkpoint = config["checkpointing"]["selections"]["balanced"]["filename"]
            stage(f"{prefix}/inner/{index}", directory, [checkpoint, "metrics.csv", "metrics.json"])
            if config["leave_one_out"]["evaluate_inner_checkpoints"]:
                evaluation(prefix, f"inner_{index}", directory, group["test"])

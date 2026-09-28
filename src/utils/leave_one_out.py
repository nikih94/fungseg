"""Configuration and frozen refit policies for leave-one-group-out runs."""
from __future__ import annotations

from copy import deepcopy
import math
import statistics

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

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch


def _optimizer_learning_rates(optimizer) -> dict[str, float]:
    if optimizer is None:
        return {}
    rates: dict[str, float] = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(
            group.get("group_name")
            or ("default" if len(optimizer.param_groups) == 1 else f"group_{index}")
        )
        rates[name] = float(group["lr"])
    return rates


def _epoch_learning_rates(metrics: dict[str, Any]) -> dict[str, float]:
    rates = {
        name: float(metrics[key])
        for name, key in (("encoder", "encoder_lr"), ("decoder", "decoder_lr"))
        if key in metrics
    }
    if not rates and "lr" in metrics:
        rates["default"] = float(metrics["lr"])
    return rates


def save_checkpoint(
    path: str | Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
    learning_rate_config: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    learning_rate_config = learning_rate_config or {
        "group_name": "default",
        "timing": "used_during_epoch",
    }
    group_name = str(learning_rate_config["group_name"])
    timing = str(learning_rate_config["timing"])
    used_during_epoch = _epoch_learning_rates(metrics)
    after_scheduler_step = _optimizer_learning_rates(optimizer)
    rates_for_timing = (
        used_during_epoch
        if timing == "used_during_epoch"
        else after_scheduler_step
    )
    if group_name not in rates_for_timing:
        raise ValueError(
            f"Checkpoint TracIn learning-rate group {group_name!r} is unavailable "
            f"for timing {timing!r}; available groups: "
            f"{', '.join(sorted(rates_for_timing)) or 'none'}."
        )
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "metrics": metrics,
        "train_config": config,
        "learning_rate_metadata": {
            "schema_version": 1,
            "used_during_epoch": used_during_epoch,
            "after_scheduler_step": after_scheduler_step,
            "tracin_learning_rates": {
                "timing": timing,
                "values_by_group": dict(rates_for_timing),
                "default_group_name": group_name,
                "default_value": rates_for_timing[group_name],
            },
        },
    }
    torch.save(payload, path)


def _tracin_learning_rate_from_payload(
    payload: dict[str, Any], group_name: str | None
) -> float:
    metadata = payload.get("learning_rate_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint has no learning_rate_metadata mapping.")
    tracin_rates = metadata.get("tracin_learning_rates")
    if not isinstance(tracin_rates, dict):
        raise ValueError(
            "Checkpoint has no learning_rate_metadata.tracin_learning_rates mapping."
        )
    values_by_group = tracin_rates.get("values_by_group")
    if not isinstance(values_by_group, dict) or not values_by_group:
        raise ValueError(
            "Checkpoint TracIn metadata has no non-empty values_by_group mapping."
        )
    selected_group = (
        str(group_name)
        if group_name is not None
        else str(tracin_rates.get("default_group_name", ""))
    )
    if selected_group not in values_by_group:
        raise ValueError(
            f"Checkpoint has no TracIn learning rate for group {selected_group!r}; "
            f"available groups: {', '.join(sorted(values_by_group))}."
        )
    return float(values_by_group[selected_group])


def make_tracin_checkpoint_load_func(
    group_name: str | None = None,
    *,
    map_location: str | torch.device = "cpu",
) -> Callable[[torch.nn.Module, str | Path], float]:
    """Build a Captum loader returning one selected optimizer-group LR."""

    def load_for_tracin(model: torch.nn.Module, checkpoint: str | Path) -> float:
        payload = torch.load(checkpoint, map_location=map_location)
        model.load_state_dict(payload["model_state_dict"])
        return _tracin_learning_rate_from_payload(payload, group_name)

    return load_for_tracin


def load_checkpoint(path: str | Path, model, optimizer=None, scheduler=None, map_location="cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload


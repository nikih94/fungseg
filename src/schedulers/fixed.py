"""Replay absolute named learning rates without consulting validation metrics."""
from __future__ import annotations

import math


def validate_schedule(schedule: list[dict], initial_rates: dict[str, float]) -> None:
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("Fixed LR schedule must be a nonempty list.")
    previous = 0
    for entry in schedule:
        epoch = entry.get("start_epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= previous:
            raise ValueError("Fixed LR start epochs must be positive and strictly increasing.")
        rates = entry.get("rates", {})
        if set(rates) != set(initial_rates):
            raise ValueError("Fixed LR group names must match optimizer groups exactly.")
        if any(isinstance(rate, bool) or not math.isfinite(float(rate)) or float(rate) <= 0 for rate in rates.values()):
            raise ValueError("Fixed learning rates must be positive and finite.")
        previous = epoch
    if schedule[0]["start_epoch"] != 1:
        raise ValueError("Fixed LR schedule must begin at epoch 1.")
    if any(float(schedule[0]["rates"][name]) != float(rate) for name, rate in initial_rates.items()):
        raise ValueError("First fixed LR entry must match initial optimizer rates.")


def expand_schedule(schedule: list[dict], epochs: int) -> list[dict]:
    rows = []
    index = 0
    for epoch in range(1, epochs + 1):
        while index + 1 < len(schedule) and schedule[index + 1]["start_epoch"] <= epoch:
            index += 1
        rows.append({"epoch": epoch, **schedule[index]["rates"]})
    return rows


class FixedLRScheduler:
    """step() ends one epoch and installs rates for the next; epoch 1 is initial."""

    def __init__(self, optimizer, schedule: list[dict]):
        self.optimizer = optimizer
        names = [group.get("group_name", "default") for group in optimizer.param_groups]
        if len(names) != len(set(names)):
            raise ValueError("Fixed LR scheduler requires unique optimizer group names.")
        validate_schedule(schedule, dict(zip(names, (group["lr"] for group in optimizer.param_groups))))
        self.schedule = schedule
        self.completed_epochs = 0

    def step(self) -> None:
        self.completed_epochs += 1
        entry = self.schedule[0]
        for candidate in self.schedule:
            if candidate["start_epoch"] > self.completed_epochs + 1:
                break
            entry = candidate
        for group in self.optimizer.param_groups:
            group["lr"] = float(entry["rates"][group.get("group_name", "default")])

    def state_dict(self) -> dict:
        return {"schedule": self.schedule, "completed_epochs": self.completed_epochs}

    def load_state_dict(self, state: dict) -> None:
        self.schedule = state["schedule"]
        self.completed_epochs = state["completed_epochs"]

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

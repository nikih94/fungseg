"""Nested experiment inventory, latest-success summaries, and scalable score plots."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re

import numpy as np
import yaml

from src.analysis.compare_experiments import (
    generate_flat_report, load_runs, natural_key, number, publish_report,
    summary_row, write_summary, plot_balanced_ranking, warn_composite_definitions,
)


def queue_inventory(group: Path, *, use_snapshots: bool = False) -> tuple[list[dict], dict]:
    """Use launch snapshots in a live queue and current configs for manual reports."""
    from src.utils.config import load_config
    from src.utils.experiment_runner import config_hash, discover_configs

    if not group.is_dir():
        raise ValueError(f"Experiment group does not exist: {group}")
    state_path = group / "queue_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"attempts": []}
    # Rebase run paths for copied/moved result trees without modifying queue state.
    for attempt in state["attempts"]:
        if attempt.get("run_dir"):
            attempt["run_dir"] = str(group / Path(attempt["config"]).parent / Path(attempt["run_dir"]).name)
    inventory = state.get("configs", [])
    source = Path(state.get("config_root", group.parent.parent / "experiments" / group.name))
    if not use_snapshots and source.is_dir():
        _, files = discover_configs(str(source), source.parent.parent)
        inventory = []
        for path in files:
            row = {"config": path.relative_to(source).as_posix(), "status": "invalid"}
            try:
                config = load_config(path)
                row.update(status="valid", config_hash=config_hash(config), model=config["model"])
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            inventory.append(row)
    if not inventory:
        latest = {attempt["config"]: attempt for attempt in state["attempts"]}
        inventory = [{"config": name, "config_hash": row.get("config_hash", ""), "status": "valid"}
                     for name, row in latest.items()]
    if not inventory:
        # Standalone saved runs without queue state remain comparable.
        for directory, dirs, files in os.walk(group):
            dirs[:] = [name for name in dirs if name not in {"batches", "comparison"}
                       and not (Path(directory) / name).is_symlink()]
            if "config.yaml" in files:
                run = Path(directory)
                name = re.sub(r"_\d{8}_\d{6}.*$", "", run.name) + ".yaml"
                identity = (run.parent.relative_to(group) / name).as_posix()
                state["attempts"].append({"config": identity, "config_hash": "",
                                          "status": "succeeded", "run_dir": str(run)})
                dirs[:] = []
        inventory = [{"config": name, "config_hash": "", "status": "valid"}
                     for name in dict.fromkeys(a["config"] for a in state["attempts"])]
    return sorted(inventory, key=lambda row: row["config"]), state


def generate_nested_report(group: Path, inventory: list[dict], state: dict, *,
                           checkpoint: str | None = None, output_dir: Path | None = None,
                           subgroup: str | None = None) -> Path:
    """Refresh independent subgroup reports, then publish an overall inventory."""
    output = output_dir or group / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    report = {"group": str(group), "warnings": [], "excluded": [], "report_errors": [],
              "attempts": state["attempts"], "runs": []}
    all_runs = []
    parents = sorted({Path(row["config"]).parent.as_posix() for row in inventory})
    for parent in parents:
        folder = group / parent
        folder.mkdir(parents=True, exist_ok=True)
        # Mixed layouts need a separate direct-root comparison to avoid overwriting the overall report.
        local_output = folder / "comparison" if parent != "." else output / "direct"
        if subgroup is None or subgroup == parent:
            try:
                generate_flat_report(folder, checkpoint=checkpoint, output_dir=local_output,
                                     attempts=state["attempts"])
            except Exception as exc:
                report["report_errors"].append(f"{parent}: {type(exc).__name__}: {exc}")
        try:
            runs, local = load_runs(folder, checkpoint, attempts=state["attempts"], allow_empty=True)
            all_runs.extend(runs)
            report["warnings"].extend(local["warnings"])
            report["excluded"].extend(local["excluded"])
        except Exception as exc:
            report["report_errors"].append(f"{parent}: metric loading: {exc}")
    by_path = {run["path"]: run for run in all_runs}
    rows, selected = [], []
    for config in inventory:
        name = config["config"]
        attempts = [a for a in state["attempts"] if a["config"] == name]
        latest = attempts[-1] if attempts else {}
        model = config.get("model", {})
        row = {"config": name, "subgroup": Path(name).parent.as_posix(),
               "config_hash": config.get("config_hash", ""),
               "model": model.get("name", ""), "backbone": model.get("encoder_name", ""),
               "status": "unavailable", "latest_attempt_status": latest.get("status", "not_started"),
               "error": config.get("error", latest.get("error", "")),
               "log_path": latest.get("log_path", ""), "selected_run_hash": ""}
        if config.get("status") == "invalid":
            row["status"] = "invalid"
        else:
            for attempt in reversed(attempts):
                if attempt.get("status") != "succeeded" or attempt.get("config_hash", "") != config.get("config_hash", ""):
                    continue
                run = by_path.get(attempt.get("run_dir"))
                if run is None:
                    continue
                chosen = dict(run, label=name, subgroup=row["subgroup"])
                row.update(summary_row(chosen), status="succeeded", selected_run_hash=attempt.get("config_hash", ""))
                row["model"] = run["model"].get("name", row["model"])
                row["backbone"] = run["model"].get("encoder_name", row["backbone"])
                selected.append(chosen)
                break
            if row["status"] == "unavailable":
                row["status"] = (latest.get("status", "not_started")
                                 if latest.get("status") != "succeeded" else "unavailable")
                row["error"] = row["error"] or "No completed test evaluation matching the current config hash"
        rows.append(row)
    warn_composite_definitions(selected, report["warnings"])
    report["runs"] = [{k: v for k, v in run.items() if k != "history"} for run in selected]
    report["configs"] = rows
    if selected and any(set(run["images"]) != set(selected[0]["images"]) for run in selected[1:]):
        report["warnings"].append("Test-image membership differs across subgroups; scores retain each run's own images")
    fields = ["config", "subgroup", "model", "backbone", "status", "latest_attempt_status",
              "config_hash", "selected_run_hash", "path", "checkpoint", "epochs", "num_folds", "num_images",
              "train_duration_seconds", "validation_duration_seconds", "error", "log_path"]
    write_summary(output / "summary.csv", rows, fields)
    report["artifacts"] = ["summary.csv", "report.json"]
    try:
        report["artifacts"].extend(plot_overall(selected, output, report["warnings"]))
    except Exception as exc:
        report["report_errors"].append(f"Overall plotting: {type(exc).__name__}: {exc}")
    publish_report(output, report)
    for message in report["report_errors"]:
        print(f"Warning: comparison report unavailable: {message}", flush=True)
    return output


def plot_overall(runs: list[dict], output: Path, warnings: list[str]) -> list[str]:
    """Page plots by 24 models, with consistent family colors and labeled scores."""
    if not runs:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = sorted({(run["mode"], run["target"] or "") for run in runs})
    if len(tasks) > 1:
        warnings.append("Incompatible segmentation modes/targets: overall plots are separated by task")
    families = sorted({run["subgroup"] for run in runs})
    colors = {family: plt.get_cmap("tab10")(i % 10) for i, family in enumerate(families)}
    artifacts = []

    def save(fig, name):
        try:
            fig.tight_layout()
            fig.savefig(output / name, dpi=150)
            artifacts.append(name)
        finally:
            plt.close(fig)

    for mode, target in tasks:
        members = sorted((r for r in runs if (r["mode"], r["target"] or "") == (mode, target)),
                         key=lambda r: natural_key(r["label"]))
        metrics = ([f"{m}_{label}" for label in ("loci", "inoculum")
                    for m in ("dice", "iou", "precision", "recall", "f1")] + ["cldice_loci"]
                   if mode == "multiclass" else ["dice", "iou", "precision", "recall", "f1", "cldice"])
        key_metrics = ["dice_loci", "dice_inoculum", "cldice_loci"] if mode == "multiclass" else ["dice", "cldice"]
        if any("balanced" in r.get("composite_metrics", {}) or "balanced" in r["scores"] for r in members):
            metrics.append("balanced")
            key_metrics.append("balanced")
        prefix = f"{mode}_{target or 'foreground'}_" if len(tasks) > 1 else ""
        artifacts.extend(plot_balanced_ranking(members, output, prefix=prefix, colors=colors))
        for offset in range(0, len(members), 24):
            page = members[offset:offset + 24]
            suffix = f"_{offset // 24 + 1:02d}" if len(members) > 24 else ""
            labels = [r["label"] for r in page]
            height = max(4, .38 * len(page) + 1.8)
            values = np.array([[r["scores"].get(m, np.nan) for m in metrics] for r in page])
            fig, ax = plt.subplots(figsize=(14, height))
            cmap = plt.get_cmap("viridis").with_extremes(bad="#dddddd")
            im = ax.imshow(np.ma.masked_invalid(values), vmin=0, vmax=1, aspect="auto", cmap=cmap)
            ax.set(xticks=range(len(metrics)), yticks=range(len(page)), yticklabels=labels,
                   title="Test metric means by model (gray = unavailable)")
            ax.set_xticklabels(metrics, rotation=40, ha="right")
            for y, x in np.ndindex(values.shape):
                if math.isfinite(values[y, x]):
                    ax.text(x, y, f"{values[y, x]:.3f}", ha="center", va="center", fontsize=8,
                            color="white" if values[y, x] < .5 else "black")
            fig.colorbar(im, ax=ax)
            save(fig, f"{prefix}metric_heatmap{suffix}.png")

            fig, axes = plt.subplots(1, len(key_metrics), figsize=(8 * len(key_metrics), height), squeeze=False)
            for ax, metric in zip(axes[0], key_metrics):
                ordered = sorted(members, key=lambda r: -number(r["scores"].get(metric))
                                 if math.isfinite(number(r["scores"].get(metric))) else math.inf)[offset:offset + 24]
                for i, run in enumerate(ordered):
                    value = run["scores"].get(metric, np.nan)
                    if math.isfinite(value):
                        ax.scatter(value, i, color=colors[run["subgroup"]])
                        ax.annotate(f"{value:.3f}", (value, i), xytext=(-5, 4), textcoords="offset points",
                                    ha="right", fontsize=8)
                ax.set(xlim=(0, 1), yticks=range(len(page)), yticklabels=[r["label"] for r in ordered],
                       title=f"{metric} (rank {offset + 1}–{offset + len(page)})")
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=.2)
            save(fig, f"{prefix}score_panels{suffix}.png")

            fig, axes = plt.subplots(1, len(key_metrics), figsize=(8 * len(key_metrics), height), squeeze=False)
            for ax, metric in zip(axes[0], key_metrics):
                for i, run in enumerate(page):
                    scores = [number(image.get(metric)) for image in run["images"].values()]
                    scores = [v for v in scores if math.isfinite(v)]
                    if scores:
                        ax.boxplot([scores], positions=[i], vert=False, widths=.5, showfliers=False,
                                   manage_ticks=False)
                        ax.scatter(scores, i + np.linspace(-.15, .15, len(scores)), s=12, alpha=.5,
                                   color=colors[run["subgroup"]])
                ax.set(xlim=(0, 1), yticks=range(len(page)), yticklabels=labels,
                       title=f"{metric}: distribution across test images")
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=.2)
            save(fig, f"{prefix}image_distributions{suffix}.png")

            time_metrics = [key_metrics[0], "cldice_loci" if mode == "multiclass" else "cldice"]
            fig, axes = plt.subplots(1, 3, figsize=(20, max(6, .3 * len(page) + 1.5)),
                                     gridspec_kw={"width_ratios": [1, 1, 1.4]}, squeeze=False)
            for ax, metric in zip(axes[0][:2], time_metrics):
                point_labels = {}
                for index, run in enumerate(page, 1):
                    seconds = number(summary_row(run)["train_duration_seconds"])
                    value = run["scores"].get(metric, np.nan)
                    if math.isfinite(seconds) and math.isfinite(value):
                        point = (seconds / 3600, value)
                        ax.scatter(*point, color=colors[run["subgroup"]])
                        point_labels.setdefault(point, []).append(str(index))
                for point, indices in point_labels.items():
                    ax.annotate(",".join(indices), point, fontsize=8,
                                xytext=(3, 3), textcoords="offset points")
                if not point_labels:
                    ax.text(.5, .5, "No recorded duration/score pairs", transform=ax.transAxes, ha="center")
                ax.set(xlabel="Training time (hours; excludes validation)", ylabel=metric, ylim=(0, 1))
                ax.grid(alpha=.2)
            legend = axes[0][2]
            legend.axis("off")
            legend.set_title("Model key (shared coordinates list all model numbers)", fontsize=10)
            for index, run in enumerate(page, 1):
                legend.text(0, 1 - index / (len(page) + 1), f"{index}: {run['label']}",
                            color=colors[run["subgroup"]], fontsize=8, transform=legend.transAxes)
            fig.suptitle("Training duration versus test score (not an inference benchmark)")
            save(fig, f"{prefix}training_time_scores{suffix}.png")
    return artifacts

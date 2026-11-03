"""Compare completed experiment runs using saved metrics only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
import re
import warnings

import numpy as np
import yaml

from src.metrics.composite import composite_definitions


def natural_key(value: str) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: object) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def average(values: list) -> float:
    finite = [number(value) for value in values if math.isfinite(number(value))]
    return float(np.mean(finite)) if finite else float("nan")


def evaluation_dir(run: Path, row: dict) -> Path:
    """Rebase saved absolute paths onto the supplied run directory."""
    parts = Path(row.get("output_dir", "")).parts
    if "test-evaluation" in parts:
        relative = Path(*parts[parts.index("test-evaluation"):])
        if ".." not in relative.parts:
            return run / relative
    raise ValueError("evaluation output_dir does not identify a run-relative test-evaluation directory")


def load_runs(group: Path, checkpoint: str | None = None, *,
              attempts: list[dict] | None = None, allow_empty: bool = False) -> tuple[list[dict], dict]:
    group = group.resolve()
    if not group.is_dir():
        raise ValueError(f"Experiment group does not exist: {group}")
    report = {"group": str(group), "warnings": [], "excluded": [], "runs": []}

    def warn(message: str) -> None:
        report["warnings"].append(message)
        warnings.warn(message, stacklevel=2)

    state = group / "queue_state.json"
    from_queue = attempts is None
    if from_queue:
        # A subgroup shares its enclosing queue's state.
        state = next((parent / "queue_state.json" for parent in (group, *group.parents)
                      if (parent / "queue_state.json").is_file()), state)
        attempts = json.loads(state.read_text()).get("attempts", []) if state.exists() else []
    by_name = {Path(a["run_dir"]).name: a for a in attempts
               if a.get("run_dir") and
               ((state.parent / Path(a["config"]).parent == group) if from_queue
                else Path(a["run_dir"]).parent == group)}
    runs = []
    for path in sorted(group.iterdir(), key=lambda p: natural_key(p.name)):
        if not path.is_dir() or not (path / "config.yaml").exists():
            continue
        try:
            attempt = by_name.get(path.name)
            completion = path / "run_state.json"
            if (attempt and attempt.get("status") != "succeeded") or (
                completion.exists() and json.loads(completion.read_text()).get("status") != "complete"
            ) or not (path / "cv_summary.json").exists():
                raise ValueError("run is not complete")
            config = yaml.safe_load((path / "config.yaml").read_text())
            if not isinstance(config, dict):
                raise ValueError("saved config must be a mapping")
            if attempt and attempt.get("config_hash"):
                from src.utils.config import load_config
                from src.utils.experiment_runner import validate_run_artifacts

                validate_run_artifacts(path, load_config(path / "config.yaml"))
            segmentation = config.get("segmentation", {})
            mode = segmentation.get("mode", "binary")
            target = segmentation.get("target", "loci") if mode == "binary" else None
            selections = config.get("checkpointing", {})
            selected = checkpoint or selections.get("selections", {}).get(
                selections.get("primary"), {}
            ).get("filename")
            if not selected:
                raise ValueError("no configured primary checkpoint; supply --checkpoint")
            rows = [row for row in read_csv(path / "test-evaluation/checkpoint_comparison.csv")
                    if row["checkpoint_name"] == selected]
            if not rows:
                raise ValueError(f"no test evaluation for {selected}")
            if len({r["fold"] for r in rows}) != len(rows):
                raise ValueError(f"duplicate fold rows for {selected}")
            images: dict[str, dict[str, list]] = {}
            memberships = []
            for row in rows:
                image_rows = read_csv(evaluation_dir(path, row) / "test_metrics.csv")
                image_rows = [r for r in image_rows if r.get("source_id") not in (None, "", "mean")]
                memberships.append(sorted(r["source_id"] for r in image_rows))
                for image in image_rows:
                    scores = images.setdefault(image["source_id"], {})
                    for metric, value in image.items():
                        if math.isfinite(number(value)):
                            scores.setdefault(metric, []).append(number(value))
            if not images:
                raise ValueError("no per-image test metrics")
            if any(m != memberships[0] for m in memberships[1:]):
                warn(f"{path.name}: test-image membership differs between folds")
            metric_names = sorted({k for row in rows for k in row if k.startswith("mean_")})
            scores = {k.removeprefix("mean_"): average([r.get(k) for r in rows]) for k in metric_names}
            expected = ([f"{metric}_{label}" for label in ("loci", "inoculum")
                         for metric in ("dice", "precision", "recall")] + ["cldice_loci"]
                        if mode == "multiclass" else ["dice", "precision", "recall", "cldice"])
            if "balanced" in composite_definitions(config):
                expected.append("balanced")
            missing = [metric for metric in expected if not math.isfinite(scores.get(metric, float("nan")))]
            if missing:
                warn(f"{path.name}: missing test metrics: {', '.join(missing)}; displayed as unavailable")
            counts = {k.removeprefix("mean_"): sum(math.isfinite(number(r.get(k))) for r in rows)
                      for k in metric_names}
            label = Path(attempt["config"]).stem if attempt else re.sub(r"_\d{8}_\d{6}.*$", "", path.name)
            history = read_csv(path / "epoch_metrics.csv") if (path / "epoch_metrics.csv").exists() else []
            if not history:
                warn(f"{path.name}: no epoch history; loss curves unavailable")
            run = {"path": str(path), "label": label, "mode": mode, "target": target,
                   "config": attempt.get("config", label) if attempt else label,
                   "config_hash": attempt.get("config_hash", "") if attempt else "",
                   "model": config.get("model", {}),
                   "composite_metrics": composite_definitions(config),
                   "checkpoint": selected, "epochs": {r["fold"]: r["selection_epoch"] for r in rows},
                   "num_folds": len(rows), "num_images": len(images), "scores": scores,
                   "metric_fold_counts": counts, "history": history,
                   "images": {name: {k: average(v) for k, v in values.items()} for name, values in images.items()},
                   "image_metric_fold_counts": {name: {k: len(v) for k, v in values.items()} for name, values in images.items()}}
            runs.append(run)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            report["excluded"].append({"path": str(path), "reason": str(exc)})
            warn(f"Skipping {path.name}: {exc}")
    if not runs and not allow_empty:
        raise ValueError("No completed runs with usable test evaluations found")
    if len({(r["mode"], r["target"]) for r in runs}) > 1:
        raise ValueError("Compare one segmentation mode and binary target at a time")
    labels = [r["label"] for r in runs]
    for run in runs:
        if labels.count(run["label"]) > 1:
            run["label"] = Path(run["path"]).name
    runs.sort(key=lambda r: natural_key(r["label"]))
    if any(set(r["images"]) != set(runs[0]["images"]) for r in runs[1:]):
        warn("Test-image membership differs across experiments; means use each run's own images, and missing heatmap cells are blank")
    warn_composite_definitions(runs, report["warnings"])
    report["runs"] = [{k: v for k, v in run.items() if k != "history"} for run in runs]
    return runs, report


def loss_curve(history: list[dict], metric: str) -> tuple[list[int], list[float]]:
    epochs: dict[int, list] = {}
    for row in history:
        epochs.setdefault(int(row["epoch"]), []).append(row.get(metric))
    if not epochs:
        return [], []
    x = list(range(min(epochs), max(epochs) + 1))
    return x, [average(epochs.get(epoch, [])) for epoch in x]


def generate_flat_report(group: Path, *, checkpoint: str | None = None,
                         output_dir: Path | None = None, attempts: list[dict] | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, report = load_runs(group.resolve(), checkpoint, attempts=attempts, allow_empty=True)
    output = output_dir or group / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    if not runs:
        write_summary(output / "summary.csv", [], ["label", "path", "checkpoint", "num_folds", "num_images"])
        report["artifacts"] = ["summary.csv", "report.json"]
        publish_report(output, report)
        return output
    colors = [plt.get_cmap("tab10")(i % 10) for i in range(len(runs))]
    labels = [r["label"] for r in runs]
    width = max(9, 1.6 * len(runs))
    artifacts = []
    provenance = "; ".join(f"{r['label']}: {r['checkpoint']} (epoch {','.join(r['epochs'].values())}; "
                           f"{r['num_folds']} folds, {r['num_images']} images)" for r in runs)

    def save(fig, name: str, *, test: bool = True) -> None:
        import textwrap
        if test:
            fig.text(0.01, 0.01, textwrap.fill(provenance, width=max(100, int(width * 16))), fontsize=7, va="bottom")
        fig.tight_layout(rect=(0, 0.15 if test else 0, 1, 1))
        fig.savefig(output / name, dpi=150)
        plt.close(fig)
        artifacts.append(name)

    fig, ax = plt.subplots(figsize=(width, 5))
    for run, color in zip(runs, colors):
        for metric, style in (("train_loss", "-"), ("val_loss", "--")):
            x, y = loss_curve(run["history"], metric)
            ax.plot(x, y, style, color=color, label=f"{run['label']} {metric}")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss (available-fold means)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    save(fig, "loss_curves.png", test=False)

    multiclass = runs[0]["mode"] == "multiclass"
    classes = ["loci", "inoculum"] if multiclass else [runs[0]["target"]]
    def score_figure(metrics: list[str], title: str, filename: str) -> None:
        fig, axes = plt.subplots(1, len(metrics), figsize=(width, 5), squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            for i, (run, color) in enumerate(zip(runs, colors)):
                values = [v.get(metric, float("nan")) for v in run["images"].values()]
                ax.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, color=color, alpha=0.3, s=18)
                value = run["scores"].get(metric, float("nan"))
                if math.isfinite(value):
                    ax.scatter(i, value, color=color, marker="D", s=50, edgecolors="black", linewidths=0.5)
                    ax.annotate(f"{value:.3f}", (i, value), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8)
            ax.set(ylim=(0, 1.04), title=metric.replace("_", " "), xticks=range(len(runs)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle(title + " — diamonds: fold-mean scores; dots: image scores")
        save(fig, filename)

    for target in classes:
        suffix = f"_{target}" if multiclass else ""
        score_figure([f"{m}{suffix}" for m in ("dice", "precision", "recall")],
                     f"Test {target}", f"{target}_scores.png")
    topology = "cldice_loci" if multiclass else "cldice"
    score_figure([topology], "Test topology", "cldice.png")
    metrics = ["dice_loci", "dice_inoculum", topology] if multiclass else ["dice", topology]
    if any("balanced" in r["composite_metrics"] for r in runs):
        metrics.append("balanced")
    artifacts.extend(plot_balanced_ranking(runs, output))
    names = sorted({name for run in runs for name in run["images"]}, key=natural_key)
    fig, axes = plt.subplots(1, len(metrics), figsize=(max(13, width), max(5, 0.35 * len(names) + 2)), squeeze=False)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#eeeeee")
    for ax, metric in zip(axes[0], metrics):
        values = np.array([[run["images"].get(name, {}).get(metric, np.nan) for run in runs] for name in names])
        ax.imshow(np.ma.masked_invalid(values), vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set(title=metric.replace("_", " "), xticks=range(len(runs)), yticks=range(len(names)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(names if ax is axes[0][0] else [""] * len(names), fontsize=8)
        for y, x in np.ndindex(values.shape):
            if math.isfinite(values[y, x]):
                ax.text(x, y, f"{values[y, x]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if values[y, x] < 0.5 else "black")
    fig.suptitle("Per-image test scores (0–1; gray = missing; averaged across available folds)")
    save(fig, "per_image_heatmap.png")
    write_summary(output / "summary.csv", [summary_row(run) for run in runs])
    report["artifacts"] = artifacts + ["summary.csv", "report.json"]
    publish_report(output, report)
    return output


def warn_composite_definitions(runs: list[dict], messages: list[str]) -> None:
    definitions = {json.dumps(run.get("composite_metrics", {}).get("balanced"), sort_keys=True)
                   for run in runs}
    if len(definitions) > 1:
        message = "Balanced definitions differ across runs; scores use each run's saved weights (see composite_metrics provenance)."
        if message not in messages:
            messages.append(message)


def balanced_order(runs: list[dict]) -> list[dict]:
    """Sort globally before pagination, with stable ties and missing scores last."""
    return sorted(runs, key=lambda run: (
        -number(run["scores"].get("balanced"))
        if math.isfinite(number(run["scores"].get("balanced"))) else math.inf,
        natural_key(run["label"]), str(run.get("path", "")),
    ))


def plot_balanced_ranking(runs: list[dict], output: Path, *, prefix: str = "",
                          colors: dict | None = None) -> list[str]:
    """A dedicated ranked chart, shared by flat and overall reports."""
    if not any("balanced" in r.get("composite_metrics", {}) or "balanced" in r["scores"] for r in runs):
        return []
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    ordered = balanced_order(runs)
    artifacts = []
    for offset in range(0, len(ordered), 24):
        page = ordered[offset:offset + 24]
        fig, ax = plt.subplots(figsize=(12, max(4, .4 * len(page) + 2)))
        try:
            for i, run in enumerate(page):
                score = number(run["scores"].get("balanced"))
                if math.isfinite(score):
                    color = colors[run["subgroup"]] if colors else "#3878a8"
                    ax.barh(i, score, color=color, alpha=.85)
                    ax.annotate(f"{score:.4f}", (score, i),
                                xytext=(-5 if score >= .12 else 5, 0),
                                textcoords="offset points", ha="right" if score >= .12 else "left",
                                va="center", fontsize=9)
                else:
                    ax.text(.02, i, "unavailable", color="gray", va="center")
            ax.set(xlim=(0, 1), yticks=range(len(page)),
                   yticklabels=[f"{offset + i + 1}. {run['label']}" for i, run in enumerate(page)],
                   xlabel="Test balanced score (equal-fold mean)",
                   title="Models ranked by test balanced score")
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
            if colors:
                ax.legend(handles=[Patch(color=colors[family], label=family)
                                   for family in sorted({r["subgroup"] for r in page})],
                          loc="upper center", bbox_to_anchor=(.5, -.12),
                          ncol=min(4, len(colors)), fontsize=8)
            fig.tight_layout()
            suffix = f"_{offset // 24 + 1:02d}" if len(ordered) > 24 else ""
            name = f"{prefix}balanced_ranking{suffix}.png"
            fig.savefig(output / name, dpi=150)
            artifacts.append(name)
        finally:
            plt.close(fig)
    return artifacts


def summary_row(run: dict) -> dict:
    row = {k: run[k] for k in ("label", "path", "checkpoint", "num_folds", "num_images")}
    row["epochs"] = json.dumps(run["epochs"], sort_keys=True)
    row.update(run["scores"])
    row.update({f"{k}_num_folds": v for k, v in run["metric_fold_counts"].items()})
    for metric in ("train_duration_seconds", "validation_duration_seconds"):
        values = [number(r.get(metric)) for r in run["history"]]
        row[metric] = sum(v for v in values if math.isfinite(v)) if any(map(math.isfinite, values)) else ""
    return {k: "" if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}


def write_summary(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """Atomically replace CSV so readers never see a partial report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys((fields or []) + [k for row in rows for k in row]))
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def publish_report(output: Path, report: dict) -> None:
    from src.utils.run_resume import atomic_json

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value

    previous = output / "report.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        for name in set(old.get("artifacts", [])) - set(report.get("artifacts", [])):
            # Only retire plots owned by the preceding report.
            if Path(name).name == name and name.endswith(".png"):
                (output / name).unlink(missing_ok=True)
    atomic_json(previous, clean(report))


def generate_report(group: Path, *, checkpoint: str | None = None,
                    output_dir: Path | None = None, subgroup: str | None = None,
                    use_snapshots: bool = False) -> Path:
    from src.analysis.experiment_summary import generate_nested_report, queue_inventory

    group = group.resolve()
    inventory, state = queue_inventory(group, use_snapshots=use_snapshots)
    if any(Path(row["config"]).parent != Path(".") for row in inventory):
        return generate_nested_report(group, inventory, state, checkpoint=checkpoint,
                                      output_dir=output_dir, subgroup=subgroup)
    return generate_flat_report(group, checkpoint=checkpoint, output_dir=output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=Path, help="Experiment results folder, e.g. runs/background_patch_sweep")
    parser.add_argument("--checkpoint", help="Checkpoint filename instead of each run's configured primary")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--backfill-composites", action="store_true",
                        help="Add configured composite scores to saved test artifacts before reporting")
    args = parser.parse_args()
    try:
        backfill_errors = []
        if args.backfill_composites:
            from src.analysis.backfill_composites import backfill_group
            result = backfill_group(args.group)
            print(f"Backfilled {result['evaluations']} evaluations in {result['runs']} runs")
            backfill_errors = result["errors"]
            for error in backfill_errors:
                print(f"Backfill failed: {error}")
        output = generate_report(args.group, checkpoint=args.checkpoint, output_dir=args.output_dir)
        print(f"Comparison report: {output}")
        if backfill_errors or json.loads((output / "report.json").read_text()).get("report_errors"):
            return 1
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Comparison error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

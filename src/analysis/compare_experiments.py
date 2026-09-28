"""Compare completed experiment runs using saved metrics only."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import warnings

import numpy as np
import yaml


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


def load_runs(group: Path, checkpoint: str | None = None) -> tuple[list[dict], dict]:
    if not group.is_dir():
        raise ValueError(f"Experiment group does not exist: {group}")
    report = {"group": str(group), "warnings": [], "excluded": [], "runs": []}

    def warn(message: str) -> None:
        report["warnings"].append(message)
        warnings.warn(message, stacklevel=2)

    state = group / "queue_state.json"
    attempts = json.loads(state.read_text()).get("attempts", []) if state.exists() else []
    by_name = {Path(a["run_dir"]).name: a for a in attempts}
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
                   "checkpoint": selected, "epochs": {r["fold"]: r["selection_epoch"] for r in rows},
                   "num_folds": len(rows), "num_images": len(images), "scores": scores,
                   "metric_fold_counts": counts, "history": history,
                   "images": {name: {k: average(v) for k, v in values.items()} for name, values in images.items()},
                   "image_metric_fold_counts": {name: {k: len(v) for k, v in values.items()} for name, values in images.items()}}
            runs.append(run)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            report["excluded"].append({"path": str(path), "reason": str(exc)})
            warn(f"Skipping {path.name}: {exc}")
    if not runs:
        raise ValueError("No completed runs with usable test evaluations found")
    if len({(r["mode"], r["target"]) for r in runs}) != 1:
        raise ValueError("Compare one segmentation mode and binary target at a time")
    labels = [r["label"] for r in runs]
    for run in runs:
        if labels.count(run["label"]) > 1:
            run["label"] = Path(run["path"]).name
    runs.sort(key=lambda r: natural_key(r["label"]))
    if any(set(r["images"]) != set(runs[0]["images"]) for r in runs[1:]):
        warn("Test-image membership differs across experiments; means use each run's own images, and missing heatmap cells are blank")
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


def generate_report(group: Path, *, checkpoint: str | None = None, output_dir: Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, report = load_runs(group.resolve(), checkpoint)
    output = output_dir or group / "comparison"
    output.mkdir(parents=True, exist_ok=True)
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
    rows = []
    for run in runs:
        row = {k: run[k] for k in ("label", "path", "checkpoint", "num_folds", "num_images")}
        row["epochs"] = json.dumps(run["epochs"], sort_keys=True)
        row.update(run["scores"])
        row.update({f"{k}_num_folds": v for k, v in run["metric_fold_counts"].items()})
        for metric in ("train_duration_seconds", "validation_duration_seconds"):
            values = [number(r.get(metric)) for r in run["history"]]
            row[metric] = sum(v for v in values if math.isfinite(v)) if any(map(math.isfinite, values)) else ""
        rows.append({k: "" if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()})
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value
    report["artifacts"] = artifacts + ["summary.csv", "report.json"]
    (output / "report.json").write_text(json.dumps(clean(report), indent=2, allow_nan=False) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=Path, help="Experiment results folder, e.g. runs/background_patch_sweep")
    parser.add_argument("--checkpoint", help="Checkpoint filename instead of each run's configured primary")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        print(f"Comparison report: {generate_report(args.group, checkpoint=args.checkpoint, output_dir=args.output_dir)}")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Comparison error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

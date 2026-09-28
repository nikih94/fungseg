"""Reports from explicit outer-evaluation manifests; never select checkpoints."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import statistics

from src.analysis.compare_experiments import loss_curve, number, read_csv
from src.utils.io import save_csv, save_json


def comparison_rows(evaluations: list[dict]) -> tuple[list[dict], list[dict]]:
    summaries, images = [], []
    for item in evaluations:
        metrics = {key.removeprefix("mean_"): value for key, value in item["result"].items()
                   if key.startswith("mean_")}
        summaries.append({"group": item["group"], "model": item["model"],
                          "epoch": item["epoch"], "num_images": item["result"]["num_test_images"],
                          "training_seconds": item["training_seconds"], **metrics})
        for row in read_csv(Path(item["result"]["output_dir"]) / "test_metrics.csv"):
            if row["source_id"] == "mean":
                continue
            # Multiclass summaries retain the ordinary dice/iou compatibility aliases.
            for alias in ("dice", "iou"):
                if alias not in row and f"{alias}_macro_foreground" in row:
                    row[alias] = row[f"{alias}_macro_foreground"]
            images.append({"group": item["group"], "model": item["model"], "source_id": row["source_id"],
                           **{key: (number(row.get(key)) if row.get(key) not in (None, "") else None)
                              for key in metrics if key in row}})
    metric_keys = sorted({key for row in summaries for key in row} -
                         {"group", "model", "epoch", "num_images", "training_seconds"})
    for group in sorted({row["group"] for row in summaries}):
        inner = [row for row in summaries if row["group"] == group and row["model"].startswith("inner_")]
        if not inner:
            continue
        for label, operation in (("inner_mean", statistics.mean), ("inner_std", statistics.pstdev)):
            row = {"group": group, "model": label, "num_images": inner[0]["num_images"]}
            for key in metric_keys:
                values = [float(item[key]) for item in inner if item.get(key) is not None and math.isfinite(float(item[key]))]
                row[key] = operation(values) if values else None
            summaries.append(row)
        by_image = defaultdict(list)
        for row in images:
            if row["group"] == group and row["model"].startswith("inner_"):
                by_image[row["source_id"]].append(row)
        final = {row["source_id"]: row for row in images if row["group"] == group and row["model"] == "refit"}
        for source_id, rows in by_image.items():
            mean = {"group": group, "model": "inner_mean", "source_id": source_id}
            delta = {"group": group, "model": "refit_minus_inner_mean", "source_id": source_id}
            for key in metric_keys:
                values = [float(row[key]) for row in rows if row.get(key) is not None and math.isfinite(float(row[key]))]
                mean[key] = statistics.mean(values) if values else None
                value = final.get(source_id, {}).get(key)
                delta[key] = value - mean[key] if value is not None and mean[key] is not None else None
            images.extend([mean, delta])
    for model in ("refit", "inner_mean"):
        selected = [row for row in summaries if row["model"] == model]
        if not selected:
            continue
        for label, source in (("group_mean", selected), ("pooled_image_mean", [row for row in images if row["model"] == model])):
            row = {"group": label, "model": model, "num_images": sum(item["num_images"] for item in selected)}
            for key in metric_keys:
                values = [float(item[key]) for item in source if item.get(key) is not None and math.isfinite(float(item[key]))]
                row[key] = statistics.mean(values) if values else None
            summaries.append(row)
    return summaries, images


def write_comparison(output: Path, evaluations: list[dict], mode: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    summaries, images = comparison_rows(evaluations)
    save_csv(output / "summary.csv", summaries)
    save_csv(output / "per_image_comparison.csv", images)
    artifacts = ["summary.csv", "per_image_comparison.csv"]
    if evaluations:
        fig, axis = plt.subplots(figsize=(max(8, len(evaluations) * 1.2), 5))
        metrics = [key for key in ("dice_loci", "dice_inoculum", "cldice_loci", "dice", "cldice")
                   if any(key in row for row in summaries)]
        for key in metrics:
            axis.plot(range(len(evaluations)), [row.get(key) for row in summaries[:len(evaluations)]], "o-", label=key)
        axis.set_xticks(range(len(evaluations)), [f"{item['group']} / {item['model']}" for item in evaluations], rotation=35, ha="right")
        axis.set(ylabel="Held-out score", ylim=(0, 1))
        if metrics:
            axis.legend()
        fig.tight_layout()
        fig.savefig(output / "metric_comparison.png", dpi=150)
        plt.close(fig)
        artifacts.append("metric_comparison.png")
        fig, axis = plt.subplots(figsize=(10, 5))
        for item in evaluations:
            for metric, style in (("train_loss", "-"), ("val_loss", "--")):
                history = item["history"]
                if any(row.get(metric) is not None for row in history):
                    x, y = loss_curve(history, metric)
                    axis.plot(x, y, style, label=f"{item['group']}/{item['model']} {metric}")
        axis.set(xlabel="Epoch", ylabel="Loss")
        if axis.lines:
            axis.legend(fontsize="x-small")
        fig.tight_layout()
        fig.savefig(output / "loss_curves.png", dpi=150)
        plt.close(fig)
        artifacts.append("loss_curves.png")
    save_json(output / "report.json", {"mode": mode, "evaluations": evaluations,
                                       "summary": summaries, "artifacts": artifacts,
                                       "inner_aggregation": "metric average, not prediction ensemble"})


def write_policy_plot(output: Path, curve: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots()
    x = [row["epoch"] for row in curve]
    axis.plot(x, [row["mean"] for row in curve])
    axis.fill_between(x, [row["mean"] - row["std"] for row in curve],
                      [row["mean"] + row["std"] for row in curve], alpha=0.2)
    axis.set(xlabel="Epoch", ylabel="Inner validation balanced score")
    fig.tight_layout()
    fig.savefig(output / "mean_validation_curve.png", dpi=150)
    plt.close(fig)

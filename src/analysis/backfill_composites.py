"""Enrich saved test artifacts without loading models, masks, or checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

import yaml

from src.metrics.composite import composite_definitions, evaluation_composites
from src.utils.run_resume import atomic_json


def backfill_run(run: Path) -> int:
    """Validate an entire run before atomically replacing its affected files.

    Publication is atomic per file; interrupted multi-file updates are repairable
    by rerunning this idempotent operation.
    """
    from src.analysis.compare_experiments import evaluation_dir, read_csv, write_summary

    config = yaml.safe_load((run / "config.yaml").read_text())
    definitions = composite_definitions(config)
    if not definitions:
        return 0
    root = run / "test-evaluation"
    tables = sorted(root.rglob("test_metrics.csv"))
    if not tables:
        return 0
    pending: dict[Path, object] = {}
    evaluations: dict[Path, dict] = {}
    for table in tables:
        rows = read_csv(table)
        images = [row for row in rows if row.get("source_id") not in (None, "", "mean")]
        if not images or sum(row.get("source_id") == "mean" for row in rows) != 1:
            raise ValueError(f"{table}: expected image rows and exactly one mean row")
        for row in images:
            try:
                row.update(evaluation_composites(row, config))
            except ValueError as exc:
                raise ValueError(f"{table}: {row['source_id']}: {exc}") from exc
        means = {name: statistics.mean(row[name] for row in images) for name in definitions}
        next(row for row in rows if row.get("source_id") == "mean").update(means)
        scores = {f"mean_{name}": value for name, value in means.items()}
        evaluations[table.parent] = scores
        pending[table] = rows
        summary_path = table.parent / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary.update(scores)
        pending[summary_path] = summary
        threshold_path = table.parent / "threshold_metrics.csv"
        if threshold_path.exists():
            thresholds = read_csv(threshold_path)
            if thresholds:
                for row in thresholds:
                    row.update(evaluation_composites(row, config))
                pending[threshold_path] = thresholds

    def enrich_fold_rows(rows: list[dict]) -> None:
        for row in rows:
            directory = evaluation_dir(run, row)
            if directory not in evaluations:
                raise ValueError(f"{run}: missing saved evaluation {directory}")
            row.update(evaluations[directory])

    comparison_path = root / "checkpoint_comparison.csv"
    comparison = read_csv(comparison_path) if comparison_path.exists() else []
    if comparison:
        enrich_fold_rows(comparison)
        pending[comparison_path] = comparison
    by_checkpoint: dict[str, dict] = {}
    for name in dict.fromkeys(row["checkpoint_name"] for row in comparison):
        selected = [row for row in comparison if row["checkpoint_name"] == name]
        values = {}
        for metric in definitions:
            key = f"mean_{metric}"
            scores = [row[key] for row in selected]
            values.update({key: statistics.mean(scores), f"{key}_std": statistics.pstdev(scores),
                           f"{key}_num_folds": len(scores)})
        by_checkpoint[name] = values

    def enrich_monitor_rows(rows: list[dict]) -> None:
        for row in rows:
            row.update(by_checkpoint[row["checkpoint_name"]])

    for path in root.glob("fold_*/checkpoint_comparison.csv"):
        rows = read_csv(path)
        enrich_fold_rows(rows)
        pending[path] = rows
    monitor_path = root / "monitor_comparison_summary.csv"
    if monitor_path.exists():
        rows = read_csv(monitor_path)
        enrich_monitor_rows(rows)
        pending[monitor_path] = rows

    def enrich_cross_summary(payload: dict) -> None:
        enrich_fold_rows(payload["folds"])
        for name in definitions:
            key = f"mean_{name}"
            values = [row[key] for row in payload["folds"]]
            if not values:
                raise ValueError(f"{run}: empty cross-fold test summary")
            payload["metrics"][key] = {"mean": statistics.mean(values),
                                       "std": statistics.pstdev(values), "num_folds": len(values)}

    cross_path = root / "summary.json"
    if cross_path.exists():
        payload = json.loads(cross_path.read_text())
        enrich_cross_summary(payload)
        pending[cross_path] = payload
        summary_csv = root / "summary.csv"
        if summary_csv.exists():
            rows = read_csv(summary_csv)
            by_metric = {row["metric"]: row for row in rows}
            for name in definitions:
                key = f"mean_{name}"
                if key not in by_metric:
                    by_metric[key] = {"metric": key}
                    rows.append(by_metric[key])
                by_metric[key].update(payload["metrics"][key])
            pending[summary_csv] = rows
    folds_path = root / "fold_metrics.csv"
    if folds_path.exists():
        rows = read_csv(folds_path)
        enrich_fold_rows(rows)
        pending[folds_path] = rows
    cv_path = run / "cv_summary.json"
    if cv_path.exists():
        payload = json.loads(cv_path.read_text())
        if payload.get("checkpoint_test_comparison"):
            enrich_monitor_rows(payload["checkpoint_test_comparison"])
        if payload.get("test_evaluation"):
            enrich_cross_summary(payload["test_evaluation"])
        pending[cv_path] = payload

    # All required inputs and references have now been checked. Keep unrelated
    # fields intact rather than reconstructing historical schemas with defaults.
    for path, payload in pending.items():
        if path.suffix == ".csv":
            write_summary(path, payload)
        else:
            atomic_json(path, payload)
    return len(tables)


def backfill_group(group: Path) -> dict:
    """Process historical attempts too; reporting eligibility is independent."""
    group = group.resolve()
    if not group.is_dir():
        raise ValueError(f"Experiment group does not exist: {group}")
    result = {"evaluations": 0, "runs": 0, "errors": []}
    for config in sorted(group.rglob("config.yaml")):
        if not (config.parent / "test-evaluation").is_dir():
            continue
        try:
            count = backfill_run(config.parent)
            result["evaluations"] += count
            result["runs"] += bool(count)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            result["errors"].append(f"{config.parent}: {exc}")
    return result

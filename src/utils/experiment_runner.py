"""Sequential, restartable experiment queues (POSIX process groups and file locks)."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Callable, Iterator
import uuid
import warnings

from src.utils.config import load_config
from src.utils.run_resume import atomic_json


REPO_ROOT = Path(__file__).resolve().parents[2]


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def unique_name() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]


def discover_configs(group: str, root: Path) -> tuple[Path, list[Path]]:
    experiments = (root / "experiments").resolve()
    candidate = Path(group)
    if not candidate.is_absolute():
        candidate = root / candidate if candidate.parts[:1] == ("experiments",) else experiments / candidate
    folder = candidate.resolve()
    if folder.parent != experiments or not folder.is_dir():
        raise ValueError("Select an existing immediate subfolder of experiments/.")
    configs = []
    for directory, dirs, files in os.walk(folder, followlinks=False):
        dirs[:] = [name for name in dirs if not (Path(directory) / name).is_symlink()]
        configs.extend(Path(directory) / name for name in files
                       if Path(name).suffix.lower() in {".yaml", ".yml"}
                       and not (Path(directory) / name).is_symlink())
    configs.sort(key=lambda path: path.relative_to(folder).as_posix())
    # These directories hold queue metadata/reports, never training attempts.
    for path in configs:
        if any(part in {"batches", "comparison"} for part in path.relative_to(folder).parts[:-1]):
            raise ValueError("Experiment subfolders cannot be named batches or comparison.")
    if not configs:
        raise ValueError(f"No YAML configs found in {folder}")
    return folder, configs


def config_hash(config: dict) -> str:
    effective = deepcopy(config)
    settings = effective.get("loss", {}).get("soft_skeleton_checkpointing", {})
    if not settings.get("enabled", False):
        effective.get("loss", {}).pop("soft_skeleton_checkpointing", None)
    # These paths are assigned by the runner and do not affect training behavior.
    effective.get("paths", {}).pop("runs_dir", None)
    effective.get("paths", {}).pop("outputs_dir", None)
    return hashlib.sha256(json.dumps(effective, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def group_lock(group_root: Path) -> Iterator[None]:
    group_root.mkdir(parents=True, exist_ok=True)
    with (group_root / ".queue.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An experiment runner already holds the lock for {group_root.name}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def repository_cwd(root: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


@contextmanager
def interrupt_signals() -> Iterator[None]:
    def interrupt(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, interrupt)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def validate_training_config(config: dict, logger: logging.Logger) -> None:
    # Lazy import: orchestration tests and --help do not need the training stack.
    from src.data.training_setup import prepare_training_inputs

    if config.get("split", {}).get("mode") == "leave_one_group_out":
        from src.data.leave_one_out import build_manifest
        from src.utils.leave_one_out import validate_config

        validate_config(config)
        inputs = prepare_training_inputs(config, logger, discover_only=True)
        build_manifest(config, inputs.original_records)
    else:
        prepare_training_inputs(config, logger)


class WarningCollector(logging.Handler):
    def __init__(self, messages: list[str]):
        super().__init__(logging.WARNING)
        self.messages = messages

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def preflight(
    configs: list[Path], batch_dir: Path,
    validator: Callable[[dict, logging.Logger], None] = validate_training_config,
    *, config_root: Path | None = None,
) -> list[dict]:
    snapshots = batch_dir / "configs"
    snapshots.mkdir(parents=True)
    results = []
    for path in configs:
        relative = path.relative_to(config_root) if config_root else Path(path.name)
        row = {"config": relative.as_posix(), "status": "invalid", "warnings": []}
        logger = logging.getLogger("experiment_preflight")
        collector = WarningCollector(row["warnings"])
        logger.addHandler(collector)
        try:
            snapshot = snapshots / relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(path.read_bytes())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    config = load_config(snapshot)
                    fingerprint = config_hash(config)
                    row.update(config_hash=fingerprint, snapshot=str(snapshot),
                               model=config.get("model", {}))
                    validator(config, logger)
                finally:
                    row["warnings"].extend(str(item.message) for item in caught)
            row.update(status="valid", config_hash=fingerprint, snapshot=str(snapshot))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            logger.removeHandler(collector)
        results.append(row)
        print(f"[{row['status']}] {row['config']}" + (f": {row['error']}" if "error" in row else ""), flush=True)
        for message in row["warnings"]:
            print(f"  Warning: {message}", flush=True)
    atomic_json(batch_dir / "preflight.json", {"configs": results})
    return results


def stop_process_group(process: subprocess.Popen, grace_seconds: float = 10.0) -> None:
    """Terminate surviving descendants even when the direct child already exited."""
    def exists() -> bool:
        try:
            os.killpg(process.pid, 0)
            return True
        except ProcessLookupError:
            return False

    if exists():
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace_seconds
        while exists() and time.monotonic() < deadline:
            process.poll()  # Reap the direct child; otherwise its zombie keeps the group alive.
            time.sleep(0.05)
        if exists():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    process.wait()


def run_process(command: list[str], log_path: Path, root: Path, timeout: float | None) -> tuple[str, int | None]:
    process = None
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=timeout)
                return ("succeeded" if code == 0 else "failed"), code
            except subprocess.TimeoutExpired:
                return "timed_out", None
    finally:
        if process is not None:
            # Repeated Ctrl+C must not bypass worker cleanup.
            with ignored_interrupts():
                stop_process_group(process)


@contextmanager
def ignored_interrupts() -> Iterator[None]:
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def validate_run_artifacts(run: Path, config: dict) -> None:
    """Require workflow-specific completion and all required test evaluations."""
    if config.get("split", {}).get("mode") == "leave_one_group_out":
        from src.utils.leave_one_out import validate_run_artifacts as validate_holdout_artifacts

        validate_holdout_artifacts(run, config)
        return
    summary = json.loads((run / "cv_summary.json").read_text())
    completion = json.loads((run / "run_state.json").read_text())
    if (not isinstance(summary, dict) or not isinstance(completion, dict)
            or completion.get("status") != "complete"):
        raise ValueError("Training completion artifacts are incomplete")
    if not config.get("test_evaluation", {}).get("enabled", True):
        return
    if config.get("split", {}).get("mode", "csv") not in {"csv", "csv_kfold"}:
        return
    from src.analysis.compare_experiments import evaluation_dir, read_csv, number

    selections = config["checkpointing"]["selections"]
    expected = {item["filename"] for item in selections.values() if item.get("enabled", True)}
    if config["test_evaluation"].get("include_last_checkpoint", False):
        expected.add("last.pt")
    rows = read_csv(run / "test-evaluation" / "checkpoint_comparison.csv")
    folds = {str(item["fold"]) for item in summary.get("folds", [])}
    expected_folds = (int(config.get("cv", {}).get("n_splits", 5))
                      if config.get("split", {}).get("mode") == "csv_kfold" else 1)
    if folds != {str(index) for index in range(expected_folds)}:
        raise ValueError("Missing or unexpected completed folds in cv_summary.json")
    for fold in folds:
        for checkpoint in expected:
            matches = [r for r in rows if r.get("fold") == fold and r.get("checkpoint_name") == checkpoint]
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate test evaluation: fold {fold}, {checkpoint}")
            images = read_csv(evaluation_dir(run, matches[0]) / "test_metrics.csv")
            if not any(r.get("source_id") not in (None, "", "mean")
                       and any(math.isfinite(number(v)) for k, v in r.items()
                               if k.startswith(("dice", "iou", "f1", "precision", "recall")))
                       for r in images):
                raise ValueError(f"No usable test-image scores: fold {fold}, {checkpoint}")


def prior_success(attempts: list[dict], row: dict) -> dict | None:
    config = load_config(row["snapshot"])
    for attempt in reversed(attempts):
        if (attempt["config"] == row["config"] and attempt.get("config_hash") == row["config_hash"]
                and attempt["status"] == "succeeded"):
            try:
                validate_run_artifacts(Path(attempt["run_dir"]), config)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            return attempt
    return None


def training_command(snapshot: Path, run_dir: Path) -> list[str]:
    config = load_config(snapshot)
    module = "src.leave_one_out" if config["split"]["mode"] == "leave_one_group_out" else "src.train"
    return [sys.executable, "-u", "-m", module, "--config", str(snapshot), "--run-dir", str(run_dir)]


def refresh_comparison(group_root: Path, *, subgroup: str | None = None) -> list[str]:
    """Report failures separately without interrupting training."""
    try:
        from src.analysis.compare_experiments import generate_report

        output = generate_report(group_root, subgroup=subgroup, use_snapshots=True)
        report = json.loads((output / "report.json").read_text())
        print(f"Comparison report: {output}", flush=True)
        return report.get("report_errors", [])
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        print(f"Warning: comparison report unavailable: {message}", flush=True)
        return [message]


def run_queue(
    group: str, *, validate_only: bool = False, timeout_hours: float | None = None,
    force: bool = False, skip_comparison: bool = False, root: Path = REPO_ROOT,
    validator: Callable[[dict, logging.Logger], None] = validate_training_config,
    command_builder: Callable[[Path, Path], list[str]] = training_command,
) -> int:
    if timeout_hours is not None and (not math.isfinite(timeout_hours) or timeout_hours <= 0):
        raise ValueError("--timeout-hours must be a finite positive number")
    root = root.resolve()
    folder, configs = discover_configs(group, root)
    group_root = root / "runs" / folder.name
    with group_lock(group_root), repository_cwd(root), interrupt_signals():
        batch_dir = group_root / "batches" / unique_name()
        batch_dir.mkdir(parents=True)
        print(f"Reports: {batch_dir}", flush=True)
        rows = preflight(configs, batch_dir, validator, config_root=folder)
        invalid = any(row["status"] != "valid" for row in rows)
        if validate_only:
            print("Preflight finished; no training started.", flush=True)
            return 2 if invalid else 0
        state_path = group_root / "queue_state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"attempts": []}
        attempts = state["attempts"]
        state.update(configs=rows, config_root=str(folder), schema_version=2)
        # The group lock establishes that these records no longer have a live runner.
        for attempt in attempts:
            if attempt["status"] == "running":
                attempt.update(status="interrupted", finished_at=timestamp())
        atomic_json(state_path, state)
        summary = {"started_at": timestamp(), "jobs": [], "report_errors": [],
                   "skip_comparison": skip_comparison}
        exit_code = 1 if invalid else 0
        for index, row in enumerate(rows, 1):
            if row["status"] != "valid":
                rejected = {**row, "finished_at": timestamp(), "batch_dir": str(batch_dir)}
                attempts.append(rejected)
                summary["jobs"].append(rejected)
                atomic_json(state_path, state)
                atomic_json(batch_dir / "summary.json", summary)
                continue
            previous = prior_success(attempts, row)
            if previous and not force:
                summary["jobs"].append({"config": row["config"], "status": "skipped", "run_dir": previous["run_dir"]})
                print(f"[{index}/{len(rows)}] Skipped {row['config']} (previous success)", flush=True)
                atomic_json(batch_dir / "summary.json", summary)
                continue
            relative = Path(row["config"])
            run_dir = group_root / relative.parent / f"{relative.stem}_{unique_name()}"
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            # The trainer creates its run directory exclusively. Keep the launch log outside
            # until it finishes, including failures before that directory is created.
            log_path = batch_dir / "logs" / relative.parent / f"{index:03d}_{relative.name}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            attempt = {
                "config": row["config"], "config_hash": row["config_hash"],
                "run_dir": str(run_dir), "batch_dir": str(batch_dir),
                "started_at": timestamp(), "status": "running", "exit_code": None,
                "log_path": str(log_path),
            }
            attempts.append(attempt)
            summary["jobs"].append(attempt)
            atomic_json(state_path, state)
            atomic_json(batch_dir / "summary.json", summary)
            print(f"[{index}/{len(rows)}] Running {row['config']}\n  Log: {log_path}", flush=True)
            started = time.monotonic()
            try:
                status, code = run_process(command_builder(Path(row["snapshot"]), run_dir), log_path, root,
                                           None if timeout_hours is None else timeout_hours * 3600)
                attempt.update(status=status, exit_code=code)
                if status == "succeeded":
                    validate_run_artifacts(run_dir, load_config(row["snapshot"]))
                else:
                    attempt["error"] = ("Training process exceeded timeout" if status == "timed_out"
                                        else f"Training process exited with code {code}")
            except KeyboardInterrupt:
                attempt["status"] = "interrupted"
                exit_code = 130
            except Exception as exc:
                attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                attempt.update(finished_at=timestamp(), duration_seconds=time.monotonic() - started)
                run_dir.mkdir(parents=True, exist_ok=True)
                if attempt.get("error"):
                    with log_path.open("a") as log:
                        log.write(f"\nQueue error: {attempt['error']}\n")
                if log_path.exists():
                    log_path.replace(run_dir / "console.log")
                attempt["log_path"] = str(run_dir / "console.log")
                atomic_json(state_path, state)
                atomic_json(batch_dir / "summary.json", summary)
            print(f"  {attempt['status']}: {row['config']} ({attempt['duration_seconds']:.1f}s)", flush=True)
            if attempt.get("error"):
                print(f"  Error: {attempt['error']}\n  Log: {attempt['log_path']}", flush=True)
            if attempt["status"] == "succeeded" and not skip_comparison:
                errors = refresh_comparison(group_root, subgroup=relative.parent.as_posix())
                summary["report_errors"].extend(errors or [])
            if exit_code == 130:
                break
            if attempt["status"] != "succeeded":
                exit_code = 1
        if not skip_comparison:
            errors = refresh_comparison(group_root)
            summary["report_errors"].extend(errors or [])
        if summary["report_errors"] and exit_code != 130:
            exit_code = 1
        summary.update(finished_at=timestamp(), exit_code=exit_code)
        atomic_json(batch_dir / "summary.json", summary)
        counts = {status: sum(job["status"] == status for job in summary["jobs"])
                  for status in ("succeeded", "failed", "timed_out", "interrupted", "skipped", "invalid")}
        print("Queue finished: " + ", ".join(f"{n} {status}" for status, n in counts.items()), flush=True)
        return exit_code

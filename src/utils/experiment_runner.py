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
    configs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".yaml", ".yml"})
    if not configs:
        raise ValueError(f"No YAML configs found in {folder}")
    return folder, configs


def config_hash(config: dict) -> str:
    effective = deepcopy(config)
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
) -> list[dict]:
    snapshots = batch_dir / "configs"
    snapshots.mkdir(parents=True)
    results = []
    for path in configs:
        row = {"config": path.name, "status": "invalid", "warnings": []}
        logger = logging.getLogger("experiment_preflight")
        collector = WarningCollector(row["warnings"])
        logger.addHandler(collector)
        try:
            snapshot = snapshots / path.name
            snapshot.write_bytes(path.read_bytes())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    config = load_config(snapshot)
                    fingerprint = config_hash(config)
                    validator(config, logger)
                finally:
                    row["warnings"].extend(str(item.message) for item in caught)
            row.update(status="valid", config_hash=fingerprint, snapshot=str(snapshot))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            logger.removeHandler(collector)
        results.append(row)
        print(f"[{row['status']}] {path.name}" + (f": {row['error']}" if "error" in row else ""), flush=True)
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


def prior_success(attempts: list[dict], row: dict) -> dict | None:
    for attempt in reversed(attempts):
        if (attempt["config"] == row["config"] and attempt["config_hash"] == row["config_hash"]
                and attempt["status"] == "succeeded" and Path(attempt["run_dir"]).is_dir()
                and (Path(attempt["run_dir"]) / "cv_summary.json").is_file()):
            return attempt
    return None


def training_command(snapshot: Path, run_dir: Path) -> list[str]:
    return [sys.executable, "-u", "-m", "src.train", "--config", str(snapshot), "--run-dir", str(run_dir)]


def refresh_comparison(group_root: Path) -> None:
    """Reporting failures must not interrupt training or change its status."""
    try:
        from src.analysis.compare_experiments import generate_report

        print(f"Comparison report: {generate_report(group_root)}", flush=True)
    except Exception as exc:
        print(f"Warning: comparison report unavailable: {exc}", flush=True)


def run_queue(
    group: str, *, validate_only: bool = False, timeout_hours: float | None = None,
    force: bool = False, root: Path = REPO_ROOT,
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
        rows = preflight(configs, batch_dir, validator)
        if any(row["status"] != "valid" for row in rows):
            print("Preflight failed; no training started.", flush=True)
            return 2
        if validate_only:
            print("All configs passed preflight; no training started.", flush=True)
            return 0
        state_path = group_root / "queue_state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"attempts": []}
        attempts = state["attempts"]
        # The group lock establishes that these records no longer have a live runner.
        for attempt in attempts:
            if attempt["status"] == "running":
                attempt.update(status="interrupted", finished_at=timestamp())
        atomic_json(state_path, state)
        summary = {"started_at": timestamp(), "jobs": []}
        exit_code = 0
        for index, row in enumerate(rows, 1):
            previous = prior_success(attempts, row)
            if previous and not force:
                summary["jobs"].append({"config": row["config"], "status": "skipped", "run_dir": previous["run_dir"]})
                print(f"[{index}/{len(rows)}] Skipped {row['config']} (previous success)", flush=True)
                atomic_json(batch_dir / "summary.json", summary)
                continue
            run_dir = group_root / f"{Path(row['config']).stem}_{unique_name()}"
            # The trainer creates its run directory exclusively. Keep the launch log outside
            # until it finishes, including failures before that directory is created.
            log_path = batch_dir / f"{index:03d}_{row['config']}.log"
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
            except KeyboardInterrupt:
                attempt["status"] = "interrupted"
                exit_code = 130
            except Exception as exc:
                attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                attempt.update(finished_at=timestamp(), duration_seconds=time.monotonic() - started)
                run_dir.mkdir(parents=True, exist_ok=True)
                if log_path.exists():
                    log_path.replace(run_dir / "console.log")
                attempt["log_path"] = str(run_dir / "console.log")
                atomic_json(state_path, state)
                atomic_json(batch_dir / "summary.json", summary)
            print(f"  {attempt['status']}: {row['config']} ({attempt['duration_seconds']:.1f}s)", flush=True)
            if attempt["status"] == "succeeded":
                refresh_comparison(group_root)
            if exit_code == 130:
                break
            if attempt["status"] != "succeeded":
                exit_code = 1
        summary.update(finished_at=timestamp(), exit_code=exit_code)
        atomic_json(batch_dir / "summary.json", summary)
        counts = {status: sum(job["status"] == status for job in summary["jobs"])
                  for status in ("succeeded", "failed", "timed_out", "interrupted", "skipped")}
        print("Queue finished: " + ", ".join(f"{n} {status}" for status, n in counts.items()), flush=True)
        refresh_comparison(group_root)
        return exit_code

"""Deterministic source-level leave-one-group-out memberships."""
from __future__ import annotations

import csv
import hashlib
import re
import warnings
from pathlib import Path

from src.data.folds import make_grouped_kfold_splits


def stage_seed(seed: int, group: str, stage: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{group}\0{stage}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def group_directory(group: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", group).strip("_")[:60] or "group"
    return f"{slug}-{hashlib.sha256(group.encode()).hexdigest()[:12]}"


def build_manifest(config: dict, records: list) -> dict:
    column = config["split"].get("group_column", "strain")
    source_lookup = {Path(record.source_id).stem: record.source_id for record in records}
    if len(source_lookup) != len(records):
        raise ValueError("Ambiguous source filename stems.")
    assignments: dict[str, str] = {}
    unavailable = []
    with Path(config["split"]["csv_path"]).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"filename", column} <= set(reader.fieldnames or []):
            raise ValueError(f"Metadata requires filename and {column} columns.")
        for row in reader:
            filename = (row.get("filename") or "").strip()
            group = (row.get(column) or "").strip()
            if not filename or not group:
                raise ValueError(f"Empty filename or {column} in metadata: {row}")
            stem = Path(filename).stem
            if stem in assignments:
                raise ValueError(f"Duplicate metadata assignment: {filename}")
            assignments[stem] = group
            if stem not in source_lookup:
                unavailable.append(filename)
    if unavailable:
        warnings.warn("Ignoring unavailable metadata images: " + ", ".join(unavailable), RuntimeWarning)
    missing = set(source_lookup) - set(assignments)
    if missing:
        raise ValueError(f"Missing metadata assignments: {sorted(missing)}")
    grouped: dict[str, list[str]] = {}
    for stem, source_id in sorted(source_lookup.items()):
        grouped.setdefault(assignments[stem], []).append(source_id)
    if len(grouped) < 2:
        raise ValueError("Leave-one-group-out requires at least two usable groups.")
    mode = config["leave_one_out"]["mode"]
    seed = int(config["train"]["seed"])
    outer = []
    for group, held_out in sorted(grouped.items()):
        development = sorted(set(source_lookup.values()) - set(held_out))
        inner = []
        if mode == "nested":
            cv = config["cv"]
            folds = make_grouped_kfold_splits(
                development, int(cv["n_splits"]), bool(cv["shuffle_groups"]),
                stage_seed(int(cv["random_state"]), group, "inner_split"))
            inner = [{"fold": index, "train": train, "validation": validation,
                      "seed": stage_seed(seed, group, f"inner_{index}")}
                     for index, (train, validation) in enumerate(folds)]
        outer.append({"group": group, "directory": group_directory(group),
                      "development": development, "test": held_out, "inner": inner,
                      "refit_seed": stage_seed(seed, group, "refit")})
    return {"mode": mode, "group_column": column, "outer_groups": outer}

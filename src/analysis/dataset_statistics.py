"""CPU mask statistics for CSV splits and non-overlapping, partial-edge patches."""
from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.dataset import compose_multiclass_mask
from src.data.discovery import discover_image_mask_sets, discovery_diagnostic_messages
from src.data.folds import make_csv_train_val_test_split
from src.patching.core import PatchRecord, _retain_source_patch_records
from src.utils.config import load_config


CATEGORIES = ("background_only", "inoculum_only", "loci_only", "loci_and_inoculum")
PIXEL_KEYS = tuple(f"raw_{name}_pixels" for name in CATEGORIES) + (
    "effective_background_pixels", "effective_loci_pixels", "effective_inoculum_pixels",
)
PATCH_KEYS = tuple(f"{name}_patches" for name in CATEGORIES)
REPORTS = ("whole_images", "all_patches", "foreground_plus_background")
Row = dict[str, Any]


def pixel_counts(loci: np.ndarray, inoculum: np.ndarray, target: np.ndarray) -> dict[str, int]:
    """Count raw Boolean mask intersections separately from composed class IDs."""
    overlap = int(np.count_nonzero(loci & inoculum))
    loci_count = int(np.count_nonzero(loci))
    inoculum_count = int(np.count_nonzero(inoculum))
    effective = np.bincount(target.ravel(), minlength=3)
    return dict(zip(PIXEL_KEYS, (
        int(target.size) - loci_count - inoculum_count + overlap,
        inoculum_count - overlap, loci_count - overlap, overlap,
        *(int(value) for value in effective[:3]),
    )))


def _empty_counts(patches: bool) -> dict[str, int]:
    keys = ("image_count", "contributing_image_count", "counted_pixels", *PIXEL_KEYS)
    if patches:
        keys += ("candidate_patches", "retained_patches", "discarded_low_foreground_patches",
                 "discarded_background_patches", *PATCH_KEYS)
    return dict.fromkeys(keys, 0)


def image_statistics(
    loci_mask: np.ndarray, inoculum_mask: np.ndarray, *, image_path: Path,
    mask_path: Path, config: dict[str, Any], join_mask: np.ndarray | None = None,
) -> dict[str, dict[str, int]]:
    """Aggregate one image without storing pixel data for the entire dataset."""
    patching = config["patching"]
    size = int(patching["patch_size"])
    threshold = int(patching["mask_threshold"])
    minimum = max(1, int(patching["min_foreground_pixels"]))
    join = config["join_masks"]
    target, _ = compose_multiclass_mask(
        loci_mask, inoculum_mask, threshold, join_mask=join_mask,
        merge_join_masks=bool(join["enabled"] and join["merge_with_loci"]),
    )
    loci, inoculum = loci_mask > threshold, inoculum_mask > threshold
    whole = {**_empty_counts(False), **pixel_counts(loci, inoculum, target),
             "image_count": 1, "contributing_image_count": 1, "counted_pixels": int(target.size)}
    candidates: list[PatchRecord] = []
    counts: dict[tuple[int, int], dict[str, int]] = {}
    height, width = target.shape
    for y in range(0, height, size):
        for x in range(0, width, size):
            region = np.s_[y:y + size, x:x + size]
            values = pixel_counts(loci[region], inoculum[region], target[region])
            foreground = values["effective_loci_pixels"] + values["effective_inoculum_pixels"]
            candidates.append(PatchRecord(
                source_id=image_path.name, image_path=image_path, mask_path=mask_path,
                x=x, y=y, patch_size=size, foreground_pixels=foreground,
                is_background_only=foreground == 0,
            ))
            counts[x, y] = values
    # Use the training sampler, with analysis-specific filtering always enabled.
    selected = _retain_source_patch_records(
        candidates,
        {"background_only": {
            "enabled": True,
            "percentage_of_background": patching["train"]["background_only"]["percentage_of_background"],
        }},
        filter_empty_patches=True, min_foreground_pixels=minimum,
        base_seed=int(config["train"]["seed"]), epoch=1, source_id=image_path.name,
    )
    result = {"whole_images": whole}
    for report, records in (("all_patches", candidates), ("foreground_plus_background", selected)):
        row = _empty_counts(True)
        row.update(image_count=1, contributing_image_count=int(bool(records)),
                   candidate_patches=len(candidates), retained_patches=len(records))
        for record in records:
            values = counts[record.x, record.y]
            for key, value in values.items():
                row[key] += value
            row["counted_pixels"] += sum(values[key] for key in PIXEL_KEYS[:4])
            has_loci = values["effective_loci_pixels"] > 0
            has_inoculum = values["effective_inoculum_pixels"] > 0
            category = CATEGORIES[2 * int(has_loci) + int(has_inoculum)]
            row[f"{category}_patches"] += 1
        if report == "foreground_plus_background":
            row["discarded_low_foreground_patches"] = sum(
                0 < record.foreground_pixels < minimum for record in candidates
            )
            row["discarded_background_patches"] = (
                sum(record.is_background_only for record in candidates) - row["background_only_patches"]
            )
        result[report] = row
    return result


def _with_percentages(row: Row, patches: bool) -> Row:
    result = dict(row)
    for key in PIXEL_KEYS + (PATCH_KEYS if patches else ()):
        denominator = row["retained_patches"] if key in PATCH_KEYS else row["counted_pixels"]
        result[f"{key}_percent"] = 100.0 * row[key] / denominator if denominator else ""
    return result


def build_reports(config: dict[str, Any], split_csv: Path) -> dict[str, list[Row]]:
    """Read validated mask sets and return per-image and summed CSV rows."""
    segmentation = config["segmentation"]
    if segmentation["mode"] != "multiclass":
        raise ValueError("Dataset statistics requires segmentation.mode: multiclass.")
    if segmentation["overlap_precedence"] != "inoculum":
        raise ValueError("Dataset statistics supports only inoculum overlap precedence, like training.")
    paths = config["paths"]
    mask_dirs = paths["mask_dirs"]
    if not all(mask_dirs.get(name) for name in ("loci", "inoculum")):
        raise ValueError("Dataset statistics requires loci and inoculum mask directories.")
    join = config["join_masks"]
    merge_join = bool(join["enabled"] and join["merge_with_loci"])
    pairs, diagnostics = discover_image_mask_sets(
        paths["images_dir"], {name: mask_dirs[name] for name in ("loci", "inoculum")},
        config["data"]["image_extensions"],
        optional_mask_dirs={"join": join["masks_dir"]} if merge_join else None,
    )
    for message in discovery_diagnostic_messages(diagnostics):
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    splits = make_csv_train_val_test_split([path.name for path, _ in pairs], split_csv)
    membership = {
        source: split for split, sources in (
            ("train", splits.train_sources), ("validation", splits.val_sources), ("test", splits.test_sources)
        ) for source in sources
    }
    patching = config["patching"]
    metadata = {
        "split_csv": str(split_csv.resolve()), "mask_threshold": patching["mask_threshold"],
        "min_foreground_pixels": patching["min_foreground_pixels"],
        "background_percentage_of_background": patching["train"]["background_only"]["percentage_of_background"],
        "seed": config["train"]["seed"], "sampling_epoch": 1,
        "merge_join_masks": merge_join, "overlap_precedence": "inoculum",
    }
    reports: dict[str, list[Row]] = {name: [] for name in REPORTS}
    for image_path, masks in pairs:
        arrays = {}
        for name, path in masks.items():
            with Image.open(path) as mask:
                arrays[name] = np.asarray(mask.convert("L"))
        stats = image_statistics(
            arrays["loci"], arrays["inoculum"], image_path=image_path,
            mask_path=masks["loci"], config=config, join_mask=arrays.get("join"),
        )
        for report, counts in stats.items():
            reports[report].append({
                "row_type": "image", "source_id": image_path.name, "split": membership[image_path.name],
                **metadata, "patch_size": "" if report == "whole_images" else patching["patch_size"],
                **counts,
            })
    for report, rows in reports.items():
        patches = report != "whole_images"
        image_rows = list(rows)
        for split in ("train", "validation", "test", "all"):
            totals = _empty_counts(patches)
            for row in image_rows:
                if split == "all" or row["split"] == split:
                    for key in totals:
                        totals[key] += row[key]
            rows.append({
                "row_type": "overall" if split == "all" else "split", "source_id": "", "split": split,
                **metadata, "patch_size": patching["patch_size"] if patches else "", **totals,
            })
        reports[report] = [_with_percentages(row, patches) for row in rows]
    return reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    split_csv = args.split_csv or Path(config["split"].get("csv_path") or "data/image_splits.csv")
    reports = build_reports(config, split_csv)
    output_dir = args.output_dir or Path(config["paths"]["outputs_dir"]) / config["project"]["name"] / "dataset_statistics"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        path = output_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import math
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.io import load_rgb_image
from src.data.discovery import discover_image_mask_pairs
from src.data.patch_cache import (
    build_epoch_training_crop_records,
    build_static_patch_cache,
)
from src.data.folds import SplitDefinition, make_csv_train_val_test_split
from src.patching.core import (
    OriginalImageRecord,
    PatchRecord,
    _centered_source_bounds,
    build_original_image_records,
    build_patch_records,
)
from src.utils.config import load_config, resolve_mask_dir
from src.utils.io import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Explain dynamic patching for a config.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    parser.add_argument("--target", default=None, help="Optional segmentation target override, e.g. loci or inoculum.")
    parser.add_argument("--image", default=None, help="Optional image path to draw a patch overlay for.")
    parser.add_argument("--epoch", type=int, default=1, help="Epoch number used for deterministic training patching.")
    return parser.parse_args()


def _candidate_config(patching_config: dict[str, Any]) -> dict[str, Any]:
    config = _without_containment_config(patching_config)
    config["filter_empty_patches"] = False
    config["min_foreground_pixels"] = 0
    return config


def _without_containment_config(patching_config: dict[str, Any]) -> dict[str, Any]:
    config = deepcopy(patching_config)
    containment_config = (
        config.setdefault("train", {})
        .setdefault("scaled_context", {})
        .setdefault("containment_filter", {})
    )
    containment_config["enabled"] = False
    return config


def _scale_stats(records: list[PatchRecord]) -> dict[str, float]:
    scales = np.asarray([record.scale for record in records], dtype=np.float32)
    if scales.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0}
    return {
        "min": float(scales.min()),
        "max": float(scales.max()),
        "mean": float(scales.mean()),
        "p50": float(np.percentile(scales, 50)),
        "p90": float(np.percentile(scales, 90)),
        "p95": float(np.percentile(scales, 95)),
    }


def _resolution_bin_edges(
    patch_size: int,
    max_scale: float,
    num_scaled_bins: int = 10,
) -> list[int]:
    scale_span = max(0.0, float(max_scale) - 1.0)
    return [
        int(round(patch_size * (1.0 + scale_span * (index / num_scaled_bins))))
        for index in range(num_scaled_bins + 1)
    ]


def _resolution_bin_index(record: PatchRecord, bin_edges: list[int]) -> int:
    crop_size = int(record.source_crop_size or round(record.patch_size * record.scale))
    for index, edge in enumerate(bin_edges):
        if crop_size <= edge:
            return index
    return len(bin_edges) - 1


def _print_source_resolution_table(
    kept: list[PatchRecord],
    patch_size: int,
    max_scale: float,
    title: str = "Patches by source and source-crop resolution:",
) -> None:
    bin_edges = _resolution_bin_edges(patch_size, max_scale)
    source_rows: dict[str, list[int]] = {}
    background_by_source: Counter[str] = Counter()
    for record in kept:
        row = source_rows.setdefault(record.source_id, [0 for _ in bin_edges])
        row[_resolution_bin_index(record, bin_edges)] += 1
        if record.is_background_only:
            background_by_source[record.source_id] += 1

    source_header = "source"
    total_header = "total"
    background_header = "background"
    bin_headers = [f"<={edge}" for edge in bin_edges]
    bin_totals = [
        sum(row[index] for row in source_rows.values())
        for index in range(len(bin_edges))
    ]
    total_patches = sum(bin_totals)
    total_background = sum(background_by_source.values())
    background_percentage = (
        f"{(100.0 * total_background / total_patches):.1f}%"
        if total_patches
        else "0.0%"
    )
    percentage_values = [
        f"{(100.0 * value / total_patches):.1f}%" if total_patches else "0.0%"
        for value in bin_totals
    ]
    source_width = max(
        len(source_header),
        len("percent"),
        *(len(source_id) for source_id in source_rows),
    ) if source_rows else len(source_header)
    total_width = max(
        len(total_header),
        len("100.0%"),
        *(len(str(sum(row))) for row in source_rows.values()),
    ) if source_rows else len(total_header)
    background_width = max(
        len(background_header),
        len(background_percentage),
        *(
            len(str(background_by_source[source_id])) for source_id in source_rows
        ),
    ) if source_rows else len(background_header)
    bin_widths = [
        max(
            len(header),
            len(percentage_values[index]),
            *(len(str(row[index])) for row in source_rows.values()),
        )
        for index, header in enumerate(bin_headers)
    ]

    print(title)
    header = (
        f"  {source_header:<{source_width}}  "
        f"{total_header:>{total_width}}  "
        f"{background_header:>{background_width}}  "
        + "  ".join(
            f"{header:>{width}}"
            for header, width in zip(bin_headers, bin_widths)
        )
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for source_id in sorted(source_rows):
        row = source_rows[source_id]
        print(
            f"  {source_id:<{source_width}}  "
            f"{sum(row):>{total_width}}  "
            f"{background_by_source[source_id]:>{background_width}}  "
            + "  ".join(
                f"{value:>{width}}"
                for value, width in zip(row, bin_widths)
            )
        )
    print(
        f"  {'total':<{source_width}}  "
        f"{total_patches:>{total_width}}  "
        f"{total_background:>{background_width}}  "
        + "  ".join(
            f"{value:>{width}}"
            for value, width in zip(bin_totals, bin_widths)
        )
    )
    print(
        f"  {'percent':<{source_width}}  "
        f"{'100.0%':>{total_width}}  "
        f"{background_percentage:>{background_width}}  "
        + "  ".join(
            f"{value:>{width}}"
            for value, width in zip(percentage_values, bin_widths)
        )
    )


def _csv_split_definition(config: dict[str, Any], original_records: list[OriginalImageRecord]) -> SplitDefinition | None:
    split_cfg = config.get("split", {})
    if str(split_cfg.get("mode", "")).strip().lower() != "csv":
        return None
    csv_path = split_cfg.get("csv_path")
    if not csv_path:
        return None
    try:
        return make_csv_train_val_test_split(
            [record.source_id for record in original_records],
            csv_path=csv_path,
        )
    except (FileNotFoundError, ValueError):
        return None


def _print_split_resolution_tables(
    kept: list[PatchRecord],
    patch_size: int,
    max_scale: float,
    split: SplitDefinition | None,
) -> None:
    if split is None:
        return

    split_sources = [
        ("train", set(split.train_sources)),
        ("validation", set(split.val_sources)),
        ("test", set(split.test_sources)),
    ]
    for split_name, source_ids in split_sources:
        split_records = [record for record in kept if record.source_id in source_ids]
        print()
        _print_source_resolution_table(
            split_records,
            patch_size,
            max_scale,
            title=f"Patches by source and source-crop resolution ({split_name} split):",
        )


def _train_background_selection_counts(
    candidates: list[PatchRecord],
    split: SplitDefinition | None,
    percentages: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0),
) -> list[tuple[float, int]]:
    """Return hypothetical train-only quotas using the production per-source rule."""
    if split is None:
        return []

    train_sources = set(split.train_sources)
    available = Counter(
        record.source_id
        for record in candidates
        if record.source_id in train_sources and record.is_background_only
    )
    return [
        (
            percentage,
            sum(
                min(
                    count,
                    max(1, math.ceil(count * percentage / 100.0)),
                )
                for count in available.values()
            ),
        )
        for percentage in percentages
    ]


def _print_train_background_selection_comparison(
    candidates: list[PatchRecord],
    split: SplitDefinition | None,
) -> None:
    counts = _train_background_selection_counts(candidates, split)
    if not counts:
        return

    print()
    print("Train split background-only selection comparison:")
    print("  percentage_of_background  selected_patches")
    for percentage, selected_count in counts:
        print(f"  {percentage:>23.1f}%  {selected_count:>16}")


def _print_summary(
    original_records: list[OriginalImageRecord],
    candidates: list[PatchRecord],
    pre_containment: list[PatchRecord],
    kept: list[PatchRecord],
    patching_config: dict[str, Any],
    epoch: int,
    seed: int,
    split: SplitDefinition | None = None,
) -> None:
    labels = Counter(record.scale_label for record in kept)
    pre_containment_foreground = sum(
        not record.is_background_only for record in pre_containment
    )
    kept_foreground = sum(
        not record.is_background_only for record in kept
    )
    containment_discarded = max(0, pre_containment_foreground - kept_foreground)
    discarded = max(0, len(candidates) - len(kept))
    foreground_discarded = max(0, discarded - containment_discarded)
    background_count = sum(record.is_background_only for record in kept)
    stats = _scale_stats(kept)
    patch_size = int(patching_config["patch_size"])
    train_config = patching_config.get("train", {})
    background_config = train_config.get("background_only", {})
    scaled_context_config = train_config.get("scaled_context", {})
    containment_config = scaled_context_config.get("containment_filter", {})
    max_scale = (
        max(1.0, float(scaled_context_config.get("max_scale", 2.0)))
        if bool(scaled_context_config.get("enabled", False))
        else 1.0
    )

    print(f"Images matched: {len(original_records)}")
    print(f"Epoch: {epoch}")
    print(f"RNG seed: {seed + epoch}")
    print(
        "Patch geometry: "
        f"patch_size={patching_config['patch_size']} "
        f"stride={patching_config['stride']} "
        f"overlap={patching_config['overlap']}"
    )
    print(
        "Containment filter: "
        f"enabled={bool(containment_config.get('enabled', False))} "
        f"threshold={float(containment_config.get('threshold', 0.8)):.4f} "
        "preserve_normal_patches="
        f"{bool(containment_config.get('preserve_normal_patches', True))}"
    )
    print(
        "Background-only retention: "
        f"enabled={bool(background_config.get('enabled', False))} "
        "percentage_of_background="
        f"{float(background_config.get('percentage_of_background', 0.0)):.1f}%"
    )
    print(f"Base candidate patches: {len(candidates)}")
    print(f"Patches kept: {len(kept)}")
    print(f"Patches discarded: {discarded}")
    print(f"Foreground-filtered patches: {foreground_discarded}")
    print(f"Containment-filtered patches: {containment_discarded}")
    print(f"Normal patches: {labels.get('normal', 0)}")
    print(f"Scaled-context patches: {labels.get('scaled_context', 0)}")
    print(f"Background-only patches: {background_count}")
    available = Counter(
        record.source_id for record in candidates if record.is_background_only
    )
    selected = Counter(
        record.source_id for record in kept if record.is_background_only
    )
    print(f"Background-only candidates available: {sum(available.values())}")
    print(f"Background-only patches selected: {background_count}")
    print("Background selection by source (available -> selected):")
    for record in original_records:
        print(
            f"  {record.source_id}: {available[record.source_id]}"
            f" -> {selected[record.source_id]}"
        )
    print(
        "Scale stats: "
        f"min={stats['min']:.4f} max={stats['max']:.4f} mean={stats['mean']:.4f} "
        f"p50={stats['p50']:.4f} p90={stats['p90']:.4f} p95={stats['p95']:.4f}"
    )
    _print_source_resolution_table(kept, patch_size, max_scale)
    _print_split_resolution_tables(kept, patch_size, max_scale, split)


def _match_image_record(records: list[OriginalImageRecord], image_path: str) -> OriginalImageRecord:
    requested = Path(image_path).expanduser().resolve()
    for record in records:
        if record.image_path.expanduser().resolve() == requested:
            return record
    for record in records:
        if record.image_path.name == Path(image_path).name:
            return record
    raise ValueError(f"Image was not found among discovered image/mask pairs: {image_path}")


def _draw_overlay(
    record: OriginalImageRecord,
    records: list[PatchRecord],
    output_path: Path,
    epoch: int,
    seed: int,
    static_records: list | None = None,
) -> None:
    image = Image.fromarray(load_rgb_image(record.image_path))
    scaled_count = sum(1 for item in records if item.scale_label == "scaled_context")
    background_count = sum(item.is_background_only for item in records)
    scaled_percent = (100.0 * scaled_count / len(records)) if records else 0.0
    header_height = 92
    canvas = Image.new("RGB", (image.width, image.height + header_height), "white")
    canvas.paste(image, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    title = (
        f"{record.source_id} | epoch={epoch} seed={seed + epoch} | "
        f"scaled={scaled_count}/{len(records)} ({scaled_percent:.1f}%) | "
        f"background={background_count}"
    )
    draw.text((10, 8), title, fill=(0, 0, 0), font=font)
    draw.rectangle((10, 36, 30, 56), outline=(44, 160, 44), width=3)
    draw.text((38, 39), "normal patch footprint", fill=(0, 0, 0), font=font)
    draw.rectangle((230, 36, 250, 56), outline=(255, 127, 14), width=3)
    draw.text((258, 39), "scaled patch footprint", fill=(0, 0, 0), font=font)
    draw.rectangle((450, 36, 470, 56), outline=(214, 39, 40), width=3)
    draw.line((450, 46, 470, 46), fill=(214, 39, 40), width=2)
    draw.text((478, 39), "scaled source crop", fill=(0, 0, 0), font=font)
    draw.rectangle((10, 64, 30, 84), outline=(31, 119, 180), width=3)
    draw.text((38, 67), "background-only patch", fill=(0, 0, 0), font=font)
    if static_records:
        draw.rectangle((230, 64, 250, 84), outline=(127, 127, 127), width=2)
        draw.text((258, 67), "static cache region", fill=(0, 0, 0), font=font)
        for static in static_records:
            draw.rectangle(
                (
                    static.cache_x,
                    static.cache_y + header_height,
                    min(record.width, static.cache_x + static.cache_size),
                    min(record.height, static.cache_y + static.cache_size) + header_height,
                ),
                outline=(127, 127, 127),
                width=1,
            )

    for patch_record in records:
        if patch_record.is_background_only:
            color = (31, 119, 180)
        elif patch_record.scale_label == "normal":
            color = (44, 160, 44)
        else:
            color = (255, 127, 14)
        draw.rectangle(
            (
                patch_record.x,
                patch_record.y + header_height,
                patch_record.x + patch_record.patch_size,
                patch_record.y + patch_record.patch_size + header_height,
            ),
            outline=color,
            width=2,
        )
        if patch_record.scale_label == "scaled_context":
            x0, y0, x1, y1 = _centered_source_bounds(
                record.width,
                record.height,
                patch_record.x,
                patch_record.y,
                patch_record.patch_size,
                patch_record.scale,
            )
            draw.rectangle(
                (x0, y0 + header_height, x1, y1 + header_height),
                outline=(214, 39, 40),
                width=2,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.target is not None:
        config.setdefault("segmentation", {})["target"] = str(args.target)
    pairs, diagnostics = discover_image_mask_pairs(
        config["paths"]["images_dir"],
        resolve_mask_dir(config),
        config["data"]["image_extensions"],
    )
    if not pairs:
        raise RuntimeError("No matched image/mask pairs were found.")

    original_records = build_original_image_records(pairs)
    split = _csv_split_definition(config, original_records)
    patching_config = config["patching"]
    seed = int(config["train"]["seed"])
    static_records = []
    if bool(config.get("data", {}).get("train_patch_cache", {}).get("enabled", True)):
        with tempfile.TemporaryDirectory() as temporary_dir:
            cache = build_static_patch_cache(
                original_records,
                temporary_dir,
                patching_config,
                segmentation_mode="binary",
                merge_join_masks=False,
                compute_soft_cldice_iterations=False,
                iteration_margin=10,
                iteration_round_up_to=10,
            )
            static_records = list(cache.records)
            source_ids = [record.source_id for record in original_records]
            candidates = build_epoch_training_crop_records(
                cache, source_ids, _candidate_config(patching_config),
                epoch=int(args.epoch), base_seed=seed, fold_index=0,
                segmentation_mode="binary", merge_join_masks=False,
            )
            pre_containment = build_epoch_training_crop_records(
                cache, source_ids, _without_containment_config(patching_config),
                epoch=int(args.epoch), base_seed=seed, fold_index=0,
                segmentation_mode="binary", merge_join_masks=False,
            )
            kept = build_epoch_training_crop_records(
                cache, source_ids, patching_config,
                epoch=int(args.epoch), base_seed=seed, fold_index=0,
                segmentation_mode="binary", merge_join_masks=False,
            )
            cache.cleanup()
    else:
        candidates = build_patch_records(
            original_records, _candidate_config(patching_config), phase="train",
            epoch=int(args.epoch), base_seed=seed,
        )
        pre_containment = build_patch_records(
            original_records, _without_containment_config(patching_config),
            phase="train", epoch=int(args.epoch), base_seed=seed,
        )
        kept = build_patch_records(
            original_records, patching_config, phase="train",
            epoch=int(args.epoch), base_seed=seed,
        )
    _print_summary(
        original_records,
        candidates,
        pre_containment,
        kept,
        patching_config,
        int(args.epoch),
        seed,
        split=split,
    )
    if static_records:
        print(
            f"Static cache regions: {len(static_records)} | "
            f"cache_size={static_records[0].cache_size}"
        )

    if args.image:
        target = str(config.get("segmentation", {}).get("target", "legacy"))
        image_record = _match_image_record(original_records, args.image)
        image_records = [record for record in kept if record.source_id == image_record.source_id]
        output_dir = ensure_dir(Path(config["paths"]["outputs_dir"]) / config["project"]["name"] / "patching_explain")
        output_path = output_dir / f"{Path(image_record.source_id).stem}_{target}_epoch_{int(args.epoch):03d}_patches.png"
        _draw_overlay(
            image_record, image_records, output_path, int(args.epoch), seed,
            static_records=[
                record for record in static_records
                if record.source_id == image_record.source_id
            ],
        )
        print(f"Overlay saved to: {output_path}")

    if diagnostics["missing_masks"]:
        print(f"Warning: missing masks for {len(diagnostics['missing_masks'])} images")
    if diagnostics["missing_images"]:
        print(f"Warning: found {len(diagnostics['missing_images'])} masks without matching images")

    _print_train_background_selection_comparison(candidates, split)

if __name__ == "__main__":
    main()

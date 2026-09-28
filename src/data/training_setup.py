from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from src.data.discovery import discover_image_mask_pairs, discover_image_mask_sets, discovery_diagnostic_messages
from src.data.fives import load_fives_training_records
from src.data.folds import (
    SplitDefinition, make_csv_train_val_test_split, make_csv_kfold_splits,
    make_grouped_kfold_splits,
)
from src.data.soft_cldice_iterations import map_training_iterations_to_sources
from src.patching import OriginalImageRecord, PatchRecord, build_original_image_records
from src.utils.config import resolve_mask_dir

SOFT_CLDICE_LOSS_NAMES = {
    "bce_dice_cldice",
    "bce_dice_soft_cldice",
    "bcedicecldice",
    "cldice",
    "soft_cldice",
    "softcldice",
    "tversky_soft_cldice",
    "tversky_softcldice",
    "multiclass_ce_dice_loci_cldice",
    "multiclass_adaptive_patch_ce_dice_loci_cldice",
    "multiclass_geometry_ce_dice_loci_cldice",
}


def _as_split_definition(split: SplitDefinition | tuple[list[str], list[str]]) -> SplitDefinition:
    if isinstance(split, SplitDefinition):
        return split
    train_sources, val_sources = split
    return SplitDefinition(
        train_sources=list(train_sources),
        val_sources=list(val_sources),
        test_sources=[],
    )


def build_splits(config: dict, original_records: list) -> tuple[list[SplitDefinition], str]:
    source_ids = [record.source_id for record in original_records]
    split_cfg = config.get("split", {})
    split_mode = str(split_cfg.get("mode", "csv")).lower()

    if split_mode == "csv":
        split = make_csv_train_val_test_split(
            source_ids,
            csv_path=split_cfg.get("csv_path", "data/image_splits.csv"),
        )
        return [split], split_mode

    if split_mode == "csv_kfold":
        splits = make_csv_kfold_splits(
            source_ids,
            csv_path=split_cfg.get("csv_path", "data/image_splits.csv"),
            n_splits=int(config["cv"]["n_splits"]),
            shuffle_groups=bool(config["cv"]["shuffle_groups"]),
            random_state=int(config["cv"]["random_state"]),
        )
        return splits, split_mode

    if split_mode == "kfold":
        splits = make_grouped_kfold_splits(
            source_ids,
            n_splits=int(config["cv"]["n_splits"]),
            shuffle_groups=bool(config["cv"]["shuffle_groups"]),
            random_state=int(config["cv"]["random_state"]),
        )
        return [_as_split_definition(split) for split in splits], split_mode

    raise ValueError(
        f"Unsupported split mode: {split_mode}. Expected 'csv', 'csv_kfold', "
        "or 'kfold'."
    )


@dataclass
class TrainingInputs:
    original_records: list[OriginalImageRecord]
    fives_patch_records: list[PatchRecord]
    soft_cldice_iterations: dict[str, int] | None
    splits: list[SplitDefinition]
    split_mode: str
    mask_dir: Path


def prepare_training_inputs(config: dict, logger: logging.Logger, *, discover_only: bool = False) -> TrainingInputs:
    """Validate/discover training sources and splits without building caches or models."""
    segmentation_mode = str(config.get("segmentation", {}).get("mode", "binary")).lower()
    join_masks_cfg = config.get("join_masks", {})
    optional_mask_dirs = (
        {"join": join_masks_cfg["masks_dir"]}
        if segmentation_mode == "multiclass" and join_masks_cfg.get("enabled", False)
        else None
    )
    if segmentation_mode == "multiclass":
        mask_dir = Path(config["paths"]["mask_dirs"]["loci"])
        pairs, diagnostics = discover_image_mask_sets(
            config["paths"]["images_dir"],
            {
                "loci": config["paths"]["mask_dirs"]["loci"],
                "inoculum": config["paths"]["mask_dirs"]["inoculum"],
            },
            config["data"]["image_extensions"],
            optional_mask_dirs=optional_mask_dirs,
        )
    else:
        mask_dir = resolve_mask_dir(config)
        pairs, diagnostics = discover_image_mask_pairs(
            config["paths"]["images_dir"],
            mask_dir,
            config["data"]["image_extensions"],
        )
    for message in discovery_diagnostic_messages(diagnostics):
        logger.warning("%s", message)
    if not pairs:
        raise RuntimeError("No matched image/mask pairs were found.")

    original_records = build_original_image_records(pairs)
    iterations_csv = config["loss"].get("iterations_csv")
    if (
        iterations_csv
        and str(config["loss"]["name"]).lower() not in SOFT_CLDICE_LOSS_NAMES
    ):
        raise ValueError(
            "loss.iterations_csv requires a loss that contains Soft-clDice."
        )
    soft_cldice_iterations = (
        map_training_iterations_to_sources(iterations_csv, original_records)
        if iterations_csv
        else None
    )
    fives_patch_records = load_fives_training_records(config)
    splits, split_mode = ([], config["split"]["mode"]) if discover_only else build_splits(config, original_records)
    return TrainingInputs(
        original_records, fives_patch_records, soft_cldice_iterations,
        splits, split_mode, mask_dir,
    )

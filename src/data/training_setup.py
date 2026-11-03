from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from src.data.dataset import (
    SegmentationPatchDataset, get_train_transforms, InoculumPreservingTransforms,
)
from src.data.patch_cache import (
    StaticPatchCache, CachedSegmentationPatchDataset, build_epoch_training_crop_records,
)
from src.data.sampling import InoculumBatchSampler
from src.losses.geometry import build_geometry_weight_map_builder

from src.data.discovery import discover_image_mask_pairs, discover_image_mask_sets, discovery_diagnostic_messages
from src.data.fives import FivesPatchDataset, load_fives_training_records
from src.data.folds import (
    SplitDefinition, make_csv_train_val_test_split, make_csv_kfold_splits,
    make_grouped_kfold_splits,
)
from src.data.soft_cldice_iterations import map_training_iterations_to_sources
from src.patching import (
    OriginalImageRecord, PatchRecord, build_original_image_records, build_patch_records,
)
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


TORCH_SHARING_STRATEGY = "file_system"


def configure_torch_multiprocessing() -> str:
    torch.multiprocessing.set_sharing_strategy(TORCH_SHARING_STRATEGY)
    return torch.multiprocessing.get_sharing_strategy()


def _worker_init_fn(_: int) -> None:
    torch.multiprocessing.set_sharing_strategy(TORCH_SHARING_STRATEGY)
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        _seed_dataset_transforms(
            worker_info.dataset,
            seed=int(torch.initial_seed() % (2**32)),
        )


def _seed_dataset_transforms(dataset: Dataset, seed: int) -> None:
    """Seed each distinct Albumentations pipeline in a worker deterministically."""
    pending = [dataset]
    seen_datasets: set[int] = set()
    seen_transforms: set[int] = set()
    transform_index = 0

    while pending:
        current = pending.pop()
        if id(current) in seen_datasets:
            continue
        seen_datasets.add(id(current))

        transforms = getattr(current, "transforms", None)
        if transforms is not None and id(transforms) not in seen_transforms:
            set_random_seed = getattr(transforms, "set_random_seed", None)
            if callable(set_random_seed):
                set_random_seed(int((seed + transform_index) % (2**32)))
                transform_index += 1
            seen_transforms.add(id(transforms))

        children = getattr(current, "datasets", None)
        if children is not None:
            pending.extend(children)


def make_loader(
    dataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
    persistent_workers: bool,
    prefetch_factor: int | None,
    drop_last: bool = False,
    batch_sampler: InoculumBatchSampler | None = None,
) -> DataLoader:
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if batch_sampler is not None:
        for key in ("batch_size", "shuffle", "drop_last"):
            loader_kwargs.pop(key)
        loader_kwargs["batch_sampler"] = batch_sampler
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["worker_init_fn"] = _worker_init_fn
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**loader_kwargs)


def combine_training_datasets(
    fungal_dataset: Dataset,
    fives_dataset: Dataset | None,
) -> Dataset:
    if fives_dataset is None:
        return fungal_dataset
    return ConcatDataset([fungal_dataset, fives_dataset])


def build_training_loader_factory(
    config: dict, original_records: list[OriginalImageRecord], train_sources: list[str],
    logger: logging.Logger, *, static_cache: StaticPatchCache | None = None,
    fives_patch_records: list[PatchRecord] | None = None,
    soft_cldice_iterations: dict[str, int] | None = None,
    fold_index: int = 0, train_patch_records: list[PatchRecord] | None = None,
) -> Callable[[int], DataLoader]:
    """Build the ordinary training loader for each epoch, including auxiliary data."""
    data_cfg = config["data"]
    segmentation_mode = config["segmentation"]["mode"]
    merge_join_masks = bool(config.get("join_masks", {}).get("merge_with_loci", False))
    patching_cfg = {**config["patching"], "include_join_masks": merge_join_masks}
    augmentations_cfg = config.get("augmentations", {})
    target_weight_builder = build_geometry_weight_map_builder(config["loss"])
    train_sources_set = set(train_sources)
    train_originals = [r for r in original_records if r.source_id in train_sources_set]
    train_patch_records = train_patch_records or []
    fives_patch_records = fives_patch_records or []
    compute_static_iterations = (
        static_cache is not None and soft_cldice_iterations is None
        and str(config["loss"]["name"]).lower() in SOFT_CLDICE_LOSS_NAMES
        and bool(config["loss"].get("static_patch_iterations", {}).get("enabled", True))
    )
    train_transforms = get_train_transforms(
        data_cfg.get("image_size"),
        augmentations_config=augmentations_cfg,
        seed=int(config["train"]["seed"]),
    )
    spread_cfg = data_cfg.get("spread_inoculum", {})
    if spread_cfg.get("enabled", False):
        train_transforms = InoculumPreservingTransforms(
            train_transforms, data_cfg.get("image_size"), augmentations_cfg,
        )
    train_dataset = SegmentationPatchDataset(
        records=train_patch_records,
        mask_threshold=int(patching_cfg["mask_threshold"]),
        transforms=train_transforms,
        image_resampling=str(patching_cfg.get("image_resampling", "lanczos")),
        mask_resampling=str(patching_cfg.get("mask_resampling", "foreground_preserving")),
        segmentation_mode=segmentation_mode,
        target_weight_builder=target_weight_builder,
        merge_join_masks=merge_join_masks,
        soft_cldice_iterations=soft_cldice_iterations,
        default_soft_cldice_iterations=int(config["loss"]["iterations"]),
    )
    fives_dataset = (
        FivesPatchDataset(
            records=fives_patch_records,
            mask_threshold=int(patching_cfg["mask_threshold"]),
            transforms=train_transforms,
            segmentation_mode=segmentation_mode,
            target_weight_builder=target_weight_builder,
            soft_cldice_iterations=(
                {}
                if soft_cldice_iterations is not None or compute_static_iterations
                else None
            ),
            default_soft_cldice_iterations=int(config["loss"]["iterations"]),
        )
        if fives_patch_records
        else None
    )

    def make_train_loader_for_epoch(epoch: int) -> DataLoader:
        if static_cache is not None:
            epoch_records = build_epoch_training_crop_records(
                static_cache,
                train_sources,
                patching_cfg,
                epoch=epoch,
                base_seed=int(config["train"]["seed"]),
                fold_index=fold_index,
                segmentation_mode=segmentation_mode,
                merge_join_masks=merge_join_masks,
            )
            fungal_epoch_dataset = CachedSegmentationPatchDataset(
                epoch_records,
                static_cache,
                train_transforms,
                segmentation_mode,
                int(patching_cfg["mask_threshold"]),
                merge_join_masks,
                target_weight_builder,
                soft_cldice_iterations,
                int(config["loss"]["iterations"]),
            )
        else:
            epoch_records = build_patch_records(
                train_originals,
                patching_cfg,
                phase="train",
                epoch=epoch,
                base_seed=int(config["train"]["seed"]),
            )
            train_dataset.set_records(epoch_records)
            fungal_epoch_dataset = train_dataset
        batch_sampler = None
        if spread_cfg.get("enabled", False):
            presence = [record.has_inoculum for record in epoch_records]
            presence.extend([False] * (len(fives_dataset) if fives_dataset is not None else 0))
            if not any(presence):
                logger.warning(
                    "spread_inoculum: no inoculum crops in fold %s epoch %s; "
                    "using ordinary batches without an inoculum guarantee.", fold_index, epoch,
                )
            else:
                batch_sampler = InoculumBatchSampler(
                    presence, int(data_cfg["batch_size"]),
                    bool(spread_cfg.get("allow_repetition", False)),
                    seed=int(config["train"]["seed"]), fold_index=fold_index, epoch=epoch,
                    drop_last=bool(data_cfg.get("drop_last", False)),
                )
            diagnostics = (batch_sampler.diagnostics if batch_sampler is not None else {
                "unique_inoculum_patches": 0, "other_patches": len(presence),
                "repetitions": 0, "batches": (
                    len(presence) // int(data_cfg["batch_size"])
                    if data_cfg.get("drop_last", False) else
                    (len(presence) + int(data_cfg["batch_size"]) - 1) // int(data_cfg["batch_size"])
                ), "covered_batches": 0,
                "dropped_patches": (len(presence) % int(data_cfg["batch_size"])
                                    if data_cfg.get("drop_last", False) else 0),
            })
            logger.info("spread_inoculum fold %s epoch %s: %s", fold_index, epoch, diagnostics)
        return make_loader(
            combine_training_datasets(fungal_epoch_dataset, fives_dataset),
            batch_sampler=batch_sampler,
            batch_size=int(data_cfg["batch_size"]),
            num_workers=int(data_cfg["num_workers"]),
            pin_memory=bool(data_cfg["pin_memory"]),
            shuffle=True,
            persistent_workers=bool(data_cfg.get("persistent_workers", False)),
            prefetch_factor=(
                int(data_cfg["prefetch_factor"])
                if data_cfg.get("prefetch_factor") is not None
                else None
            ),
            drop_last=bool(data_cfg.get("drop_last", False)),
        )

    return make_train_loader_for_epoch

from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import math
import random
import re
import shutil
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.utils.io import load_rgb_image
from src.data.dataset import compose_multiclass_mask
from src.data.discovery import discover_image_mask_sets
from src.data.soft_cldice_iterations import training_soft_skeleton_iterations
from src.inference.core import resolve_device
from src.losses.factory import build_loss
from src.models.factory import build_model
from src.patching import OriginalImageRecord, build_original_image_records, crop_and_pad_array
from src.analysis.tracin_layers import (
    normalize_layers, resolve_layers, layer_catalog, checkpoint_rates, compute_layer_influence,
)
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_csv, save_json, save_yaml

CATEGORIES = ("background_only", "inoculum_only", "loci_and_inoculum", "loci_only")
TRACIN_LOSS_KEYS = (
    "name",
    "patch_type_weights",
    "iterations",
    "iterations_csv",
    "static_patch_iterations",
    "smooth",
    "cldice_smooth",
)
_FOLD_RE = re.compile(r"^fold_(\d+)$")
_CHECKPOINT_RE = re.compile(r"^epoch_(\d+)\.pt$")


@dataclass(frozen=True)
class TracinPatch:
    patch_id: str
    source_id: str
    image_path: Path
    mask_paths: dict[str, Path]
    x: int
    y: int
    patch_size: int
    category: str
    soft_cldice_iterations: int
    cache_index: int = -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute selected-layer TracIn influence for a completed segmentation run.")
    parser.add_argument("--config", required=True, help="TracIn analysis YAML.")
    parser.add_argument("--run-dir", required=True, help="Completed run directory or one fold_<n> directory.")
    parser.add_argument("--checkpoint-selection", help="Accumulate epochs through this saved checkpoint selection (e.g. balanced or val_loss).")
    parser.add_argument("--list-layers", action="store_true", help="List model layers without loading data or running influence.")
    parser.add_argument("--force", action="store_true", help="Recompute completed fold results.")
    return parser.parse_args()


def load_tracin_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError("The TracIn config root must be a mapping.")
    config: dict[str, Any] = {
        "version": int(loaded.get("version", 1)),
        "seed": int(loaded.get("seed", 42)),
        "batch_size": int(loaded.get("batch_size", 24)),
        "device": str(loaded.get("device", "auto")),
        "show_progress": bool(loaded.get("show_progress", True)),
    }
    if config["version"] != 1:
        raise ValueError("Unsupported TracIn config version; expected version 1.")
    if config["batch_size"] <= 0:
        raise ValueError("TracIn batch_size must be positive.")
    loss = loaded.get("loss")
    if not isinstance(loss, dict):
        raise ValueError("loss must be an explicit mapping in the TracIn config.")
    missing_loss_keys = [key for key in TRACIN_LOSS_KEYS if key not in loss]
    if missing_loss_keys:
        raise ValueError(
            "TracIn loss must explicitly define: " + ", ".join(missing_loss_keys)
        )
    checkpointing = loss.get("soft_skeleton_checkpointing", {})
    if not isinstance(checkpointing, dict):
        raise ValueError("loss.soft_skeleton_checkpointing must be a mapping.")
    enabled = checkpointing.get("enabled", False)
    chunk = checkpointing.get("iterations_per_checkpoint", 10)
    if not isinstance(enabled, bool):
        raise ValueError("loss.soft_skeleton_checkpointing.enabled must be boolean.")
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0:
        raise ValueError("loss.soft_skeleton_checkpointing.iterations_per_checkpoint must be a positive integer.")
    config["loss"] = loss
    sampling = loaded.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping.")
    mode = sampling.get("mode", "stratified")
    if mode not in ("all", "stratified"):
        raise ValueError("sampling.mode must be all or stratified.")
    count = int(sampling.get("patches_per_image", 24))
    raw_quotas = sampling.get("category_quotas", dict(zip(CATEGORIES, (2, 1, 3, 18))))
    if count <= 0 or not isinstance(raw_quotas, dict) or set(raw_quotas) != set(CATEGORIES):
        raise ValueError("sampling requires a positive patches_per_image and all four category quotas.")
    quotas = {name: int(raw_quotas[name]) for name in CATEGORIES}
    if any(value < 0 for value in quotas.values()) or sum(quotas.values()) != count:
        raise ValueError("Category quotas must be non-negative and sum to patches_per_image.")
    priority = [str(name) for name in sampling.get("shortage_priority", CATEGORIES)]
    if len(priority) != len(CATEGORIES) or set(priority) != set(CATEGORIES):
        raise ValueError("sampling.shortage_priority must list every category once.")
    config["sampling"] = {"mode": mode, "patches_per_image": count, "category_quotas": quotas, "shortage_priority": priority}
    checkpoints = loaded.get("checkpoints", {})
    if not isinstance(checkpoints, dict):
        raise ValueError("checkpoints must be a mapping.")
    epochs = checkpoints.get("epochs")
    if epochs is not None:
        if not isinstance(epochs, list) or any(isinstance(epoch, bool) or int(epoch) <= 0 for epoch in epochs):
            raise ValueError("checkpoints.epochs must be null or positive integers.")
        epochs = sorted({int(epoch) for epoch in epochs})
    group = str(checkpoints.get("learning_rate_group", "decoder")).strip()
    if group not in {"auto", "encoder", "decoder", "default"}:
        raise ValueError("learning_rate_group must be auto, encoder, decoder, or default.")
    selection = checkpoints.get("selection")
    if selection is not None and (not isinstance(selection, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", selection)):
        raise ValueError("checkpoints.selection must be null or a selection name containing letters, digits, underscores, or hyphens.")
    config["checkpoints"] = {
        "selection": selection,
        "epochs": epochs,
        "require_all_configured": bool(checkpoints.get("require_all_configured", True)),
        "learning_rate_group": group,
    }
    config["layers"] = normalize_layers(loaded.get("layers", "auto"))
    cache, output = loaded.get("cache", {}), loaded.get("output", {})
    if not isinstance(cache, dict) or not isinstance(output, dict):
        raise ValueError("cache and output must be mappings.")
    directory = output.get("directory")
    config["cache"] = {"enabled": bool(cache.get("enabled", True))}
    config["output"] = {
        "directory": None if directory in (None, "") else str(directory),
        "write_patch_pair_scores": bool(output.get("write_patch_pair_scores", True)),
        "write_layer_scores": bool(output.get("write_layer_scores", False)),
    }
    return config


def validate_tracin_loss_matches_training(
    training_config: dict[str, Any], tracin_config: dict[str, Any]
) -> None:
    """Prevent analysis from silently using a loss different from training."""
    training_loss = training_config.get("loss", {})
    tracin_loss = tracin_config.get("loss", {})
    mismatches = [
        key for key in TRACIN_LOSS_KEYS
        if training_loss.get(key) != tracin_loss.get(key)
    ]
    for key, default in (
        ("focal_gamma", 2.0), ("focal_alpha", None),
        ("tversky_alpha", 0.3), ("tversky_beta", 0.7),
        ("tversky_smooth", 1e-6), ("tversky_eps", 1e-7),
    ):
        if training_loss.get(key, default) != tracin_loss.get(key, default):
            mismatches.append(key)
    # Missing switch fields in historical runs mean the original adaptive loss.
    if training_loss.get("weighting", "adaptive") != tracin_loss.get("weighting", "adaptive"):
        mismatches.append("weighting")
    if training_loss.get("weighting", "adaptive") == "fixed":
        default_weights = dict.fromkeys(
            ("cross_entropy", "dice_loci", "dice_inoculum", "loci_cldice"), 0.25
        )
        if training_loss.get("fixed_weights", default_weights) != tracin_loss.get("fixed_weights", default_weights):
            mismatches.append("fixed_weights")
    if mismatches:
        raise ValueError(
            "TracIn loss settings differ from the completed run for: "
            + ", ".join(mismatches)
        )


def strict_non_overlapping_positions(length: int, patch_size: int) -> list[int]:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    if length <= patch_size:
        return [0]
    return list(range(0, length - patch_size + 1, patch_size))


def patch_category(target: np.ndarray) -> str:
    has_loci, has_inoculum = bool(np.any(target == 1)), bool(np.any(target == 2))
    if has_loci and has_inoculum:
        return "loci_and_inoculum"
    if has_loci:
        return "loci_only"
    if has_inoculum:
        return "inoculum_only"
    return "background_only"


def adjusted_patch_iterations(target: np.ndarray, margin: int, round_up_to: int) -> int:
    return training_soft_skeleton_iterations(
        np.asarray(target) == 1, margin=margin, round_up_to=round_up_to,
    )


def _source_seed(seed: int, source_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{source_id}".encode()).digest()[:8], "big")


def select_stratified_candidates(
    candidates: Sequence[dict[str, Any]], *, source_id: str, seed: int,
    patches_per_image: int, quotas: dict[str, int], shortage_priority: Sequence[str],
) -> list[dict[str, Any]]:
    rng = random.Random(_source_seed(seed, source_id))
    by_category = {name: [] for name in CATEGORIES}
    for candidate in candidates:
        by_category[str(candidate["category"])].append(candidate)
    for values in by_category.values():
        rng.shuffle(values)
    selected: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    for category in CATEGORIES:
        for row in by_category[category][:quotas[category]]:
            selected.append(row)
            used.add((int(row["x"]), int(row["y"])))
    target_count = min(patches_per_image, len(candidates))
    for category in shortage_priority:
        missing = target_count - len(selected)
        if missing <= 0:
            break
        available = [row for row in by_category[category] if (int(row["x"]), int(row["y"])) not in used]
        for row in available[:missing]:
            selected.append(row)
            used.add((int(row["x"]), int(row["y"])))
    return sorted(selected, key=lambda row: (int(row["y"]), int(row["x"])))


def _load_effective_target(record: OriginalImageRecord, config: dict[str, Any]) -> np.ndarray:
    if not record.mask_paths:
        raise ValueError(f"Multiclass source {record.source_id} has no named masks.")
    masks = {}
    for name in ("loci", "inoculum", "join"):
        path = record.mask_paths.get(name)
        if path is not None:
            with Image.open(path) as image:
                masks[name] = np.asarray(image.convert("L"), dtype=np.uint8)
    join = config.get("join_masks", {})
    target, _ = compose_multiclass_mask(
        masks["loci"], masks["inoculum"], int(config["patching"].get("mask_threshold", 127)),
        join_mask=masks.get("join"),
        merge_join_masks=bool(join.get("enabled", False) and join.get("merge_with_loci", False)),
    )
    return target


def build_patch_manifest(
    records: Sequence[OriginalImageRecord], training_config: dict[str, Any], tracin_config: dict[str, Any]
) -> tuple[list[TracinPatch], list[dict[str, Any]]]:
    patch_size = int(training_config["patching"]["patch_size"])
    loss_config = tracin_config["loss"]
    if loss_config.get("iterations_csv") is not None:
        raise ValueError("Patch-local TracIn iterations currently require loss.iterations_csv: null.")
    iteration_config = loss_config.get("static_patch_iterations", {})
    margin = int(iteration_config.get("margin_iterations", 0))
    round_up_to = int(iteration_config.get("round_up_to", 1))
    sampling = tracin_config["sampling"]
    patches: list[TracinPatch] = []
    summaries = []
    for record in sorted(records, key=lambda item: item.source_id):
        target = _load_effective_target(record, training_config)
        candidates = []
        for y in strict_non_overlapping_positions(record.height, patch_size):
            for x in strict_non_overlapping_positions(record.width, patch_size):
                target_patch = crop_and_pad_array(target, x, y, patch_size)
                candidates.append({"x": x, "y": y, "category": patch_category(target_patch)})
        selected = candidates if sampling.get("mode", "stratified") == "all" else select_stratified_candidates(
            candidates, source_id=record.source_id, seed=int(tracin_config["seed"]),
            patches_per_image=int(sampling["patches_per_image"]),
            quotas=sampling["category_quotas"], shortage_priority=sampling["shortage_priority"],
        )
        candidate_counts = {name: sum(row["category"] == name for row in candidates) for name in CATEGORIES}
        selected_counts = {name: sum(row["category"] == name for row in selected) for name in CATEGORIES}
        summaries.append({
            "source_id": record.source_id, "width": record.width, "height": record.height,
            "spatial_candidates": len(candidates), "selected_patches": len(selected),
            **{f"candidate_{name}": candidate_counts[name] for name in CATEGORIES},
            **{f"selected_{name}": selected_counts[name] for name in CATEGORIES},
        })
        if not record.mask_paths:
            raise ValueError(f"Missing multiclass mask paths for {record.source_id}.")
        for row in selected:
            selected_target = crop_and_pad_array(target, int(row["x"]), int(row["y"]), patch_size)
            iterations = adjusted_patch_iterations(selected_target, margin, round_up_to)
            identity = f"{record.source_id}:{row['x']}:{row['y']}:{patch_size}"
            patches.append(TracinPatch(
                patch_id=hashlib.sha256(identity.encode()).hexdigest()[:16], source_id=record.source_id,
                image_path=record.image_path, mask_paths=dict(record.mask_paths), x=int(row["x"]),
                y=int(row["y"]), patch_size=patch_size, category=str(row["category"]),
                soft_cldice_iterations=iterations, cache_index=len(patches),
            ))
    return patches, summaries


def manifest_rows(patches: Sequence[TracinPatch]) -> list[dict[str, Any]]:
    return [{
        "patch_id": p.patch_id, "source_id": p.source_id, "image_path": str(p.image_path),
        "loci_mask_path": str(p.mask_paths["loci"]), "inoculum_mask_path": str(p.mask_paths["inoculum"]),
        "join_mask_path": str(p.mask_paths.get("join", "")), "x": p.x, "y": p.y,
        "patch_size": p.patch_size, "category": p.category,
        "soft_cldice_iterations": p.soft_cldice_iterations, "cache_index": p.cache_index,
    } for p in patches]


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_fingerprint(patches: Sequence[TracinPatch]) -> str:
    paths = sorted({path.resolve() for patch in patches for path in [patch.image_path, *patch.mask_paths.values()]})
    stable = {"patches": manifest_rows(patches), "files": [(str(path), _file_digest(path)) for path in paths]}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def fold_input_signature(run_dir: Path, training_config: dict, patches: Sequence[TracinPatch],
                         splits: dict, checkpoints: Sequence[tuple[int, Path]],
                         manifest_fingerprint: str | None = None) -> str:
    payload = {
        "schema_version": 2, "run_dir": str(run_dir.resolve()),
        "training_config": training_config, "splits": splits,
        "manifest_fingerprint": manifest_fingerprint if manifest_fingerprint is not None else _manifest_fingerprint(patches),
        "checkpoints": [(epoch, str(path.resolve()), _file_digest(path)) for epoch, path in checkpoints],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _extract_patch_arrays(patch: TracinPatch, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    image_array = load_rgb_image(patch.image_path)
    record = OriginalImageRecord(
        patch.source_id, patch.image_path, patch.mask_paths["loci"],
        image_array.shape[1], image_array.shape[0], patch.mask_paths,
    )
    target = _load_effective_target(record, config)
    return (
        crop_and_pad_array(image_array, patch.x, patch.y, patch.patch_size),
        crop_and_pad_array(target, patch.x, patch.y, patch.patch_size),
    )


def build_patch_cache(
    patches: Sequence[TracinPatch], cache_dir: Path, config: dict[str, Any]
) -> tuple[Path, Path]:
    ensure_dir(cache_dir)
    image_path, target_path, metadata_path = (
        cache_dir / "images.npy", cache_dir / "targets.npy", cache_dir / "metadata.json"
    )
    expected = {
        "schema_version": 1, "manifest_fingerprint": _manifest_fingerprint(patches),
        "patch_count": len(patches), "patch_size": patches[0].patch_size if patches else 0,
        "target_config": {
            "mask_threshold": int(config["patching"].get("mask_threshold", 127)),
            "join_enabled": bool(config.get("join_masks", {}).get("enabled", False)),
            "merge_join_masks": bool(config.get("join_masks", {}).get("merge_with_loci", False)),
        },
    }
    if image_path.is_file() and target_path.is_file() and metadata_path.is_file():
        try:
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if existing == expected:
            return image_path, target_path
    for path in (image_path, target_path, metadata_path):
        if path.exists():
            path.unlink()
    if not patches:
        raise ValueError("Cannot build a TracIn cache without patches.")
    size = patches[0].patch_size
    images = np.lib.format.open_memmap(
        image_path, mode="w+", dtype=np.uint8, shape=(len(patches), size, size, 3)
    )
    targets = np.lib.format.open_memmap(
        target_path, mode="w+", dtype=np.uint8, shape=(len(patches), size, size)
    )
    # Process source-contiguous manifest rows so each source is decoded together.
    current_source = None
    image_array = target_array = None
    for patch in patches:
        if patch.source_id != current_source:
            image_array = load_rgb_image(patch.image_path)
            target_array = _load_effective_target(
                OriginalImageRecord(
                    patch.source_id, patch.image_path, patch.mask_paths["loci"],
                    image_array.shape[1], image_array.shape[0], patch.mask_paths,
                ), config,
            )
            current_source = patch.source_id
        assert image_array is not None and target_array is not None
        images[patch.cache_index] = crop_and_pad_array(image_array, patch.x, patch.y, size)
        targets[patch.cache_index] = crop_and_pad_array(target_array, patch.x, patch.y, size)
    images.flush(); targets.flush()
    del images, targets
    save_json(metadata_path, expected)
    return image_path, target_path


class TracinPatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self, patches: Sequence[TracinPatch], training_config: dict[str, Any],
        *, cache_paths: tuple[Path, Path] | None = None,
    ) -> None:
        self.patches, self.training_config = list(patches), training_config
        normalize = training_config.get("augmentations", {}).get("normalize", {})
        self.mean = np.asarray(normalize.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(normalize.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)
        self.images = np.load(cache_paths[0], mmap_mode="r") if cache_paths else None
        self.targets = np.load(cache_paths[1], mmap_mode="r") if cache_paths else None

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[index]
        if self.images is None or self.targets is None:
            image, target = _extract_patch_arrays(patch, self.training_config)
        else:
            image = np.asarray(self.images[patch.cache_index])
            target = np.asarray(self.targets[patch.cache_index])
        normalized = (image.astype(np.float32) / 255.0 - self.mean) / self.std
        image_tensor = torch.from_numpy(normalized.transpose(2, 0, 1).copy())
        encoded = torch.zeros((patch.patch_size + 1, patch.patch_size), dtype=torch.long)
        encoded[:-1] = torch.from_numpy(target.astype(np.int64, copy=True))
        encoded[-1, 0] = patch.soft_cldice_iterations
        return image_tensor, encoded


class TracinAdaptiveLoss(nn.Module):
    """Decode iteration metadata and expose the reduction Captum expects."""
    def __init__(self, loss: nn.Module, *, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "none"}:
            raise ValueError("TracIn loss reduction must be 'mean' or 'none'.")
        self.loss = loss
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, encoded_targets: torch.Tensor) -> torch.Tensor:
        targets = encoded_targets[:, :-1, :]
        iterations = encoded_targets[:, -1, 0]
        if self.reduction == "mean":
            return self.loss(logits, targets, iterations)
        return torch.stack([
            self.loss(
                logits[index:index + 1],
                targets[index:index + 1],
                iterations[index:index + 1],
            )
            for index in range(logits.shape[0])
        ])


def resolve_final_head_layers(model: nn.Module, configured: Any = "auto") -> list[str]:
    """Compatibility alias for callers of the original final-head resolver."""
    return resolve_layers(model, configured)


def validate_sample_wise_layers(model: nn.Module, layers: Sequence[str]) -> None:
    resolve_layers(model, list(layers))


def build_analysis_model(training_config: dict[str, Any]) -> nn.Module:
    model_config = copy.deepcopy(training_config["model"])
    model_config["encoder_weights"] = None
    return build_model(model_config).eval()


def analysis_signature(config: dict[str, Any]) -> dict[str, Any]:
    return {"soft_cldice_iteration_policy": "in_bounds_taxicab_v2",
            "layers": normalize_layers(config.get("layers", "auto")),
            "checkpoints": config["checkpoints"], "loss": config["loss"],
            "sampling": config["sampling"], "seed": config["seed"],
            "batch_size": config["batch_size"],
            "write_layer_scores": config["output"].get("write_layer_scores", False),
            "write_patch_pair_scores": config["output"].get("write_patch_pair_scores", True)}


def read_split_manifest(run_dir: Path) -> dict[int, dict[str, list[str]]]:
    path = run_dir / "split_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Run split manifest does not exist: {path}")
    result: dict[int, dict[str, list[str]]] = defaultdict(lambda: {"train": [], "val": [], "test": []})
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            fold, split = int(row["fold"]), str(row["split"]).strip().lower()
            split = "val" if split in {"validation", "valid"} else split
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Unsupported split label in {path}: {split}")
            result[fold][split].append(str(row["source_id"]))
    if not result:
        raise ValueError(f"Run split manifest is empty: {path}")
    return dict(result)


def resolve_run_and_folds(path: str | Path) -> tuple[Path, list[int]]:
    supplied = Path(path).resolve()
    match = _FOLD_RE.match(supplied.name)
    if match:
        run_dir, folds = supplied.parent, [int(match.group(1))]
    else:
        run_dir = supplied
        folds = sorted(
            int(fold_match.group(1)) for child in run_dir.iterdir()
            if child.is_dir() and (fold_match := _FOLD_RE.match(child.name))
        )
    if not (run_dir / "config.yaml").is_file():
        raise FileNotFoundError(f"Run has no saved config.yaml: {run_dir}")
    if not folds:
        raise ValueError(f"No fold_<n> directories found under {run_dir}.")
    return run_dir, folds


def discover_checkpoints(
    fold_dir: Path, training_config: dict[str, Any], tracin_config: dict[str, Any]
) -> list[tuple[int, Path]]:
    found = {}
    for path in fold_dir.glob("epoch_*.pt"):
        match = _CHECKPOINT_RE.match(path.name)
        if match:
            found[int(match.group(1))] = path
    requested = tracin_config["checkpoints"]["epochs"]
    if requested is None:
        requested = [int(epoch) for epoch in training_config.get("checkpointing", {}).get("explicit_epochs", {}).get("epochs", [])]
    selection = tracin_config["checkpoints"].get("selection")
    best_epoch = None
    best_path = None
    if selection is not None:
        definition = training_config.get("checkpointing", {}).get("selections", {}).get(selection)
        if not definition or not definition.get("enabled", False):
            raise ValueError(f"Checkpoint selection {selection!r} is not enabled in the saved training config.")
        best_path = fold_dir / definition["filename"]
        if not best_path.is_file():
            raise FileNotFoundError(f"Missing selected best checkpoint: {best_path}")
        payload = torch.load(best_path, map_location="cpu")
        best_epoch = int(payload["epoch"])
        del payload
        if best_epoch <= 0:
            raise ValueError(f"Invalid best checkpoint epoch in {best_path}.")
        requested = [int(epoch) for epoch in requested if int(epoch) <= best_epoch]
        # Use the actual best state once, even when it also has an epoch file.
        found[best_epoch] = best_path
        requested = [*requested, best_epoch]
    if not requested:
        raise ValueError("No explicit checkpoint epochs are configured for TracIn.")
    requested = sorted(set(requested))
    missing = sorted(set(requested) - set(found))
    if missing and tracin_config["checkpoints"]["require_all_configured"]:
        raise FileNotFoundError(f"Fold {fold_dir.name} is missing requested epoch checkpoints: {missing}")
    selected = [(epoch, found[epoch]) for epoch in requested if epoch in found]
    if not selected:
        raise ValueError(f"No requested checkpoints exist in {fold_dir}.")
    return selected


def _discover_records(config: dict[str, Any]) -> list[OriginalImageRecord]:
    if str(config["segmentation"]["mode"]).lower() != "multiclass":
        raise ValueError("Initial TracIn support is restricted to multiclass runs.")
    if str(config["loss"]["name"]) != "multiclass_adaptive_patch_ce_dice_loci_cldice":
        raise ValueError("Initial TracIn support requires the multiclass adaptive patch loss.")
    join = config.get("join_masks", {})
    pairs, diagnostics = discover_image_mask_sets(
        config["paths"]["images_dir"],
        {"loci": config["paths"]["mask_dirs"]["loci"], "inoculum": config["paths"]["mask_dirs"]["inoculum"]},
        config["data"]["image_extensions"],
        optional_mask_dirs={"join": join["masks_dir"]} if join.get("enabled", False) else None,
    )
    # Missing forward-looking files are allowed by training discovery. Exact split
    # membership is checked below, so only usable records are returned here.
    if not pairs:
        raise ValueError("No complete multiclass image/mask sets were discovered.")
    return build_original_image_records(pairs)


def _device_loader(dataset: Dataset, device: torch.device, batch_size: int) -> DataLoader:
    def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]):
        images, targets = zip(*batch)
        return torch.stack(images).to(device), torch.stack(targets).to(device)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=collate,
    )


def patch_pair_rows(
    scores: np.ndarray, validation_patches: Sequence[TracinPatch],
    training_patches: Sequence[TracinPatch], fold: int,
) -> list[dict[str, Any]]:
    if scores.shape != (len(validation_patches), len(training_patches)):
        raise ValueError("Influence matrix shape does not match patch manifests.")
    return [{
        "fold": fold,
        "training_patch_id": train.patch_id, "training_source_id": train.source_id,
        "training_category": train.category, "training_x": train.x, "training_y": train.y,
        "validation_patch_id": val.patch_id, "validation_source_id": val.source_id,
        "validation_category": val.category, "validation_x": val.x, "validation_y": val.y,
        "influence": float(scores[val_index, train_index]),
    } for val_index, val in enumerate(validation_patches)
      for train_index, train in enumerate(training_patches)]


def aggregate_influence_rows(
    rows: Sequence[dict[str, Any]], fold: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    patch_by_val: dict[tuple[str, str], list[float]] = defaultdict(list)
    image_pairs: dict[tuple[str, str], list[float]] = defaultdict(list)
    patch_metadata = {}
    for row in rows:
        patch_id, train_source = str(row["training_patch_id"]), str(row["training_source_id"])
        val_source, score = str(row["validation_source_id"]), float(row["influence"])
        patch_by_val[(patch_id, val_source)].append(score)
        image_pairs[(train_source, val_source)].append(score)
        patch_metadata[patch_id] = {
            "training_source_id": train_source, "training_category": row["training_category"],
            "training_x": row["training_x"], "training_y": row["training_y"],
        }
    patch_source_means: dict[str, list[float]] = defaultdict(list)
    patch_raw: dict[str, list[float]] = defaultdict(list)
    for (patch_id, _), values in patch_by_val.items():
        patch_source_means[patch_id].append(statistics.fmean(values)); patch_raw[patch_id].extend(values)
    patch_rows = [{
        "fold": fold, "training_patch_id": patch_id, **patch_metadata[patch_id],
        "mean_influence": statistics.fmean(patch_source_means[patch_id]),
        "raw_sum_influence": math.fsum(patch_raw[patch_id]),
        "validation_image_count": len(patch_source_means[patch_id]),
        "validation_patch_count": len(patch_raw[patch_id]),
    } for patch_id in sorted(patch_source_means)]
    pair_rows, image_source_means = [], defaultdict(list)
    image_source_raw: dict[str, list[float]] = defaultdict(list)
    for (train_source, val_source), values in sorted(image_pairs.items()):
        mean = statistics.fmean(values)
        image_source_means[train_source].append(mean); image_source_raw[train_source].extend(values)
        pair_rows.append({
            "fold": fold, "training_source_id": train_source, "validation_source_id": val_source,
            "mean_influence": mean, "raw_sum_influence": math.fsum(values), "patch_pair_count": len(values),
        })
    image_rows = [{
        "fold": fold, "training_source_id": source,
        "mean_influence": statistics.fmean(image_source_means[source]),
        "raw_sum_influence": math.fsum(image_source_raw[source]),
        "validation_image_count": len(image_source_means[source]),
        "patch_pair_count": len(image_source_raw[source]),
    } for source in sorted(image_source_means)]
    return patch_rows, pair_rows, image_rows


def aggregate_across_folds(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["training_source_id"])].append(row)
    result = []
    for source, source_rows in sorted(by_source.items()):
        values = [float(row["mean_influence"]) for row in source_rows]
        result.append({
            "training_source_id": source, "mean_influence": statistics.fmean(values),
            "std_influence": statistics.pstdev(values), "contributing_folds": len(values),
            "folds": ";".join(str(row["fold"]) for row in source_rows),
        })
    return result


def _checkpoint_rows(checkpoints: Sequence[tuple[int, Path]], groups: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for epoch, path in checkpoints:
        payload = torch.load(path, map_location="cpu")
        rates = checkpoint_rates(payload, groups)
        rows.extend({"epoch": epoch, "checkpoint": str(path), "learning_rate_group": group,
                     "learning_rate": rate, "timing": "used_during_epoch"}
                    for group, rate in rates.items())
    return rows


def write_influence_reports(directory: Path, scores: np.ndarray, validation_patches: Sequence[TracinPatch],
                            training_patches: Sequence[TracinPatch], fold: int,
                            write_pairs: bool) -> list[dict[str, Any]]:
    ensure_dir(directory)
    rows = patch_pair_rows(scores, validation_patches, training_patches, fold)
    if write_pairs:
        save_csv(directory / "patch_pair_influence.csv", rows)
    patch_rows, pair_rows, image_rows = aggregate_influence_rows(rows, fold)
    save_csv(directory / "patch_influence.csv", patch_rows)
    save_csv(directory / "image_pair_influence.csv", pair_rows)
    save_csv(directory / "image_influence.csv", image_rows)
    return image_rows


def analyze_fold(
    *, fold: int, run_dir: Path, output_dir: Path, training_config: dict[str, Any],
    tracin_config: dict[str, Any], patches: Sequence[TracinPatch], splits: dict[str, list[str]],
    cache_paths: tuple[Path, Path] | None, device: torch.device, force: bool,
    input_signature: str | None = None,
) -> list[dict[str, Any]]:
    fold_output = output_dir / f"fold_{fold}"
    completion = fold_output / "summary.json"
    if completion.is_file() and not force:
        saved = json.loads(completion.read_text())
        if saved.get("analysis_signature") != analysis_signature(tracin_config):
            raise ValueError("Completed fold uses different analysis settings; use another output directory or --force.")
        if input_signature is None:
            input_signature = fold_input_signature(run_dir, training_config, patches, splits,
                discover_checkpoints(run_dir / f"fold_{fold}", training_config, tracin_config))
        if saved.get("input_signature") != input_signature:
            raise ValueError("Completed fold uses different run/data/checkpoint inputs; use another output directory or --force.")
        image_csv = fold_output / "image_influence.csv"
        if not image_csv.is_file():
            raise RuntimeError(f"Incomplete TracIn fold output: {fold_output}")
        with image_csv.open("r", newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))
    if force and fold_output.exists():
        shutil.rmtree(fold_output)
    ensure_dir(fold_output)
    train_ids, val_ids = set(splits["train"]), set(splits["val"])
    training_patches = [patch for patch in patches if patch.source_id in train_ids]
    validation_patches = [patch for patch in patches if patch.source_id in val_ids]
    if not training_patches or not validation_patches:
        raise ValueError(f"Fold {fold} has no sampled training or validation patches.")
    checkpoints = discover_checkpoints(run_dir / f"fold_{fold}", training_config, tracin_config)
    if input_signature is None:
        input_signature = fold_input_signature(run_dir, training_config, patches, splits, checkpoints)
    group = tracin_config["checkpoints"]["learning_rate_group"]
    model = build_analysis_model(training_config).to(device)
    layers = resolve_layers(model, tracin_config["layers"])
    catalog = {row["name"]: row for row in layer_catalog(model, training_config["optimizer"])}
    layer_groups = {name: catalog[name]["optimizer_group"] if group == "auto" else group for name in layers}
    layer_manifest = [{**catalog[name], "learning_rate_group": layer_groups[name]} for name in layers]
    save_csv(fold_output / "layers.csv", layer_manifest)
    save_csv(fold_output / "checkpoint_selection.csv", _checkpoint_rows(checkpoints, list(layer_groups.values())))
    loss = TracinAdaptiveLoss(
        build_loss(tracin_config["loss"]), reduction="mean"
    ).to(device)
    batch_size = int(tracin_config["batch_size"])
    train_loader = _device_loader(
        TracinPatchDataset(training_patches, training_config, cache_paths=cache_paths),
        device,
        batch_size,
    )
    val_loader = _device_loader(
        TracinPatchDataset(validation_patches, training_config, cache_paths=cache_paths),
        device,
        batch_size,
    )
    print(
        f"Fold {fold}: {len(validation_patches)} validation patches in "
        f"{len(val_loader)} batches; influence progress covers "
        f"{len(train_loader)} training batches ({len(training_patches)} patches), "
        f"each accumulated across {len(checkpoints)} checkpoints.",
        flush=True,
    )
    scores, layer_scores = compute_layer_influence(
        model, layers, layer_groups, checkpoints, train_loader, val_loader, loss,
        write_layer_scores=tracin_config["output"].get("write_layer_scores", False),
        show_progress=bool(tracin_config["show_progress"]),
    )
    write_pairs = tracin_config["output"]["write_patch_pair_scores"]
    image_rows = write_influence_reports(fold_output, scores.numpy(), validation_patches, training_patches, fold, write_pairs)
    for name, values in layer_scores.items():
        write_influence_reports(fold_output / "layers" / name, values.numpy(), validation_patches, training_patches, fold, write_pairs)
    save_json(completion, {
        "fold": fold, "training_patches": len(training_patches),
        "validation_patches": len(validation_patches), "checkpoints": len(checkpoints),
        "layers": layers, "layer_manifest": layer_manifest,
        "analysis_signature": analysis_signature(tracin_config),
        "input_signature": input_signature,
        "learning_rate_group": group, "device": str(device), "batch_size": batch_size,
        "training_batches": len(train_loader),
        "validation_batches": len(val_loader),
        "sample_wise_grads_per_batch": True,
    })
    return image_rows


def run_analysis(
    tracin_config_path: str | Path, supplied_run_dir: str | Path, *, force: bool = False, checkpoint_selection: str | None = None
) -> Path:
    tracin_config = load_tracin_config(tracin_config_path)
    if checkpoint_selection is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", checkpoint_selection):
            raise ValueError("Invalid checkpoint selection name.")
        tracin_config["checkpoints"]["selection"] = checkpoint_selection
    run_dir, selected_folds = resolve_run_and_folds(supplied_run_dir)
    training_config = load_config(run_dir / "config.yaml")
    validate_tracin_loss_matches_training(training_config, tracin_config)
    preview_model = build_analysis_model(training_config)
    resolved_layers = resolve_layers(preview_model, tracin_config["layers"])
    del preview_model
    splits = read_split_manifest(run_dir)
    unknown = sorted(set(selected_folds) - set(splits))
    if unknown:
        raise ValueError(f"Selected folds are absent from split_manifest.csv: {unknown}")
    # Fail before manifest generation or cache allocation when a run is incomplete.
    for fold in selected_folds:
        discover_checkpoints(run_dir / f"fold_{fold}", training_config, tracin_config)
    output_setting = tracin_config["output"]["directory"]
    selection = tracin_config["checkpoints"].get("selection")
    default_directory = "tracin-analysis" if selection is None else f"tracin-analysis-{selection}"
    output_dir = Path(output_setting).resolve() if output_setting else run_dir / default_directory
    previous_config_path = output_dir / "config.yaml"
    if previous_config_path.is_file():
        previous_config = load_tracin_config(previous_config_path)
        changed = analysis_signature(previous_config) != analysis_signature(tracin_config)
        if changed and not force:
            raise ValueError("Output directory uses different analysis settings; choose another output.directory or --force.")
        if changed and force:
            existing_folds = {int(p.name.split("_")[1]) for p in output_dir.glob("fold_*")
                              if p.is_dir() and _FOLD_RE.match(p.name)}
            if existing_folds - set(selected_folds):
                raise ValueError("Changed settings require --force on the whole run, not a subset of existing folds.")
    records = _discover_records(training_config)
    record_by_source = {record.source_id: record for record in records}
    analysis_sources = sorted({
        source for fold_splits in splits.values() for split in ("train", "val")
        for source in fold_splits[split]
    })
    missing = sorted(set(analysis_sources) - set(record_by_source))
    if missing:
        raise ValueError("Split manifest sources are unavailable: " + ", ".join(missing))
    patches, sampling_rows = build_patch_manifest(
        [record_by_source[source] for source in analysis_sources], training_config, tracin_config
    )
    # Validate every reusable fold before changing any existing output metadata.
    fingerprint = _manifest_fingerprint(patches)
    existing = {int(path.parent.name.split("_")[1]): path
                for path in output_dir.glob("fold_*/summary.json") if _FOLD_RE.match(path.parent.name)}
    input_signatures = {}
    for fold in sorted(set(selected_folds) | set(existing)):
        if fold not in splits:
            raise ValueError("Output contains folds absent from this run; choose another output directory.")
        checkpoints = discover_checkpoints(run_dir / f"fold_{fold}", training_config, tracin_config)
        input_signatures[fold] = fold_input_signature(run_dir, training_config, patches, splits[fold], checkpoints, fingerprint)
        if fold in existing:
            saved = json.loads(existing[fold].read_text())
            compatible = (saved.get("analysis_signature") == analysis_signature(tracin_config)
                          and saved.get("input_signature") == input_signatures[fold])
            if not compatible and not (force and fold in selected_folds):
                raise ValueError("Completed fold uses different run/data/checkpoint inputs or analysis settings; "
                                 "choose another output directory or use --force on all incompatible folds.")
    ensure_dir(output_dir)
    if force and (output_dir / "layers").exists():
        shutil.rmtree(output_dir / "layers")
    save_yaml(output_dir / "config.yaml", tracin_config)
    save_csv(output_dir / "patch_manifest.csv", manifest_rows(patches))
    save_csv(output_dir / "sampling_summary.csv", sampling_rows)
    save_json(output_dir / "provenance.json", {
        "schema_version": 2, "run_dir": str(run_dir), "run_config": str(run_dir / "config.yaml"),
        "split_manifest": str(run_dir / "split_manifest.csv"),
        "manifest_fingerprint": fingerprint, "selected_folds": selected_folds,
        "fold_input_signatures": input_signatures,
        "interpretation": "Checkpoint-weighted selected-layer gradient alignment with sampled validation loss; not a causal retraining effect.",
    })
    cache_paths = build_patch_cache(patches, output_dir / "patch-cache", training_config) if tracin_config["cache"]["enabled"] else None
    device = resolve_device(tracin_config["device"])
    for fold in selected_folds:
        analyze_fold(
            fold=fold, run_dir=run_dir, output_dir=output_dir, training_config=training_config,
            tracin_config=tracin_config, patches=patches, splits=splits[fold],
            cache_paths=cache_paths, device=device, force=force, input_signature=input_signatures[fold],
        )
    fold_rows = []
    per_layer_rows = {name: [] for name in resolved_layers}
    completed_folds = []
    for fold_path in sorted(output_dir.glob("fold_*")):
        match = _FOLD_RE.match(fold_path.name)
        image_csv = fold_path / "image_influence.csv"
        if match is None or not image_csv.is_file() or not (fold_path / "summary.json").is_file():
            continue
        fold_summary = json.loads((fold_path / "summary.json").read_text())
        if (fold_summary.get("analysis_signature") != analysis_signature(tracin_config)
                or fold_summary.get("input_signature") != input_signatures[int(match.group(1))]):
            raise ValueError(f"Incompatible completed fold: {fold_path}; recompute the whole run with --force.")
        with image_csv.open("r", newline="", encoding="utf-8-sig") as handle:
            fold_rows.extend(csv.DictReader(handle))
        if tracin_config["output"].get("write_layer_scores", False):
            for name in resolved_layers:
                with (fold_path / "layers" / name / "image_influence.csv").open(newline="", encoding="utf-8-sig") as handle:
                    per_layer_rows[name].extend(csv.DictReader(handle))
        completed_folds.append(int(match.group(1)))
    summary = aggregate_across_folds(fold_rows)
    save_csv(output_dir / "image_influence_summary.csv", summary)
    if tracin_config["output"].get("write_layer_scores", False):
        for name, rows in per_layer_rows.items():
            ensure_dir(output_dir / "layers" / name)
            save_csv(output_dir / "layers" / name / "image_influence_summary.csv", aggregate_across_folds(rows))
    save_json(output_dir / "summary.json", {
        "folds": completed_folds, "selected_folds": selected_folds, "sampled_sources": len(analysis_sources),
        "sampled_patches": len(patches), "training_images_ranked": len(summary),
    })
    return output_dir


def main() -> None:
    args = parse_args()
    if args.list_layers:
        supplied = Path(args.run_dir).resolve()
        run_dir = supplied.parent if _FOLD_RE.match(supplied.name) else supplied
        training = load_config(run_dir / "config.yaml")
        model = build_analysis_model(training)
        print("order\tname\ttype\tscope\tparameters\toptimizer_group\tunsupported_reason")
        for row in layer_catalog(model, training["optimizer"]):
            print("\t".join(str(row[key]) for key in ("eligible_order", "name", "type", "scope", "parameter_count", "optimizer_group", "unsupported_reason")))
        return
    output = run_analysis(args.config, args.run_dir, force=args.force, checkpoint_selection=args.checkpoint_selection)
    print(f"TracIn analysis written to {output}")


if __name__ == "__main__":
    main()

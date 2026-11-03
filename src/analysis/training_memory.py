"""Isolated, real-epoch CUDA measurements for the model complexity benchmark."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import logging
import multiprocessing
from pathlib import Path
import tempfile
import time
import platform
from typing import Any, Iterator

import torch

from src.data.patch_cache import StaticPatchCache, build_static_patch_cache
from src.data.training_setup import (
    SOFT_CLDICE_LOSS_NAMES, TrainingInputs, build_training_loader_factory,
    configure_torch_multiprocessing, prepare_training_inputs, _seed_dataset_transforms,
)
from src.engine.trainer import Trainer, cleanup_dataloader_cache, shutdown_dataloader
from src.losses.factory import build_loss
from src.models.factory import build_model
from src.optim.factory import build_optimizer
from src.utils.seed import set_seed


def training_config(config: dict, patch_size: int | None, batch_size: int | None) -> dict:
    """Apply benchmark overrides without modifying the caller's training recipe."""
    config = deepcopy(config)
    size = int(patch_size if patch_size is not None else config["patching"]["patch_size"])
    batch = int(batch_size if batch_size is not None else config["data"]["batch_size"])
    if size <= 0 or batch <= 0:
        raise ValueError("Training patch size and batch size must be positive.")
    if int(config["patching"]["stride"]) <= 0 or int(config["patching"]["overlap"]) < 0:
        raise ValueError("Training stride must be positive and overlap non-negative.")
    resize = config["data"].get("image_size")
    if patch_size is None and resize is not None and int(resize) != size:
        raise ValueError("data.image_size differs from patching.patch_size; use --patch-size to explicitly override both.")
    config["patching"]["patch_size"] = size
    if resize is not None:
        config["data"]["image_size"] = size
    config["data"]["batch_size"] = batch
    config["train"]["epochs"] = 1
    return config


@dataclass
class TrainingBenchmark:
    config: dict
    inputs: TrainingInputs
    cache: StaticPatchCache | None
    work_dir: Path
    metadata: dict[str, Any]


@contextmanager
def prepare_training_benchmark(config: dict) -> Iterator[TrainingBenchmark]:
    """Freeze the first split and share its CPU cache across isolated workers."""
    logger = logging.getLogger(__name__)
    inputs = prepare_training_inputs(config, logger)
    if not inputs.splits or not inputs.splits[0].train_sources:
        raise ValueError("The first split has no training sources.")
    split = inputs.splits[0]
    membership = {
        "train": sorted(split.train_sources),
        "validation": sorted(split.val_sources),
        "test": sorted(split.test_sources),
        "fives": sorted({str(record.image_path) for record in inputs.fives_patch_records}),
    }
    recipe = {key: config[key] for key in (
        "segmentation", "paths", "data", "patching", "augmentations", "join_masks",
        "loss", "optimizer", "train", "split", "cv",
    )}
    metadata = {
        "training_batch_size": int(config["data"]["batch_size"]),
        "training_patch_size": int(config["patching"]["patch_size"]),
        "training_precision": "AMP float16" if config["train"]["mixed_precision"] else "float32",
        "training_seed": int(config["train"]["seed"]),
        "training_fold": 0,
        "training_epoch": 1,
        "training_source_fingerprint": hashlib.sha256(
            json.dumps(membership, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "training_config": json.dumps(recipe, sort_keys=True, default=str),
    }
    with tempfile.TemporaryDirectory(prefix="fungseg-training-vram-") as directory:
        cache = None
        try:
            if config["data"]["train_patch_cache"]["enabled"]:
                sources = set(split.train_sources)
                originals = [r for r in inputs.original_records if r.source_id in sources]
                settings = config["loss"].get("static_patch_iterations", {})
                merge_join = bool(config.get("join_masks", {}).get("merge_with_loci", False))
                cache = build_static_patch_cache(
                    originals, Path(directory),
                    {**config["patching"], "include_join_masks": merge_join},
                    segmentation_mode=config["segmentation"]["mode"],
                    merge_join_masks=merge_join,
                    compute_soft_cldice_iterations=(
                        inputs.soft_cldice_iterations is None
                        and str(config["loss"]["name"]).lower() in SOFT_CLDICE_LOSS_NAMES
                        and bool(settings.get("enabled", True))
                    ),
                    iteration_margin=int(settings.get("margin_iterations", 10)),
                    iteration_round_up_to=int(settings.get("round_up_to", 10)),
                )
                cache.close()
            yield TrainingBenchmark(config, inputs, cache, Path(directory), metadata)
        finally:
            if cache is not None:
                cache.cleanup()


class ObservedTrainingLoader:
    """Check input geometry and count batches only after trainer consumption."""

    def __init__(self, loader, patch_size: int, result: dict) -> None:
        self.loader = loader
        self.patch_size = patch_size
        self.result = result

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            shape = tuple(batch["image"].shape)
            if len(shape) != 4 or shape[-2:] != (self.patch_size, self.patch_size):
                raise ValueError(f"Unexpected training input shape {shape}; expected NxCx{self.patch_size}x{self.patch_size}.")
            if tuple(batch["mask"].shape[-2:]) != shape[-2:]:
                raise ValueError("Training image and mask dimensions differ.")
            values = batch.get("soft_cldice_iterations")
            if values is None:
                values = [self.result.get("training_fallback_iterations", 0)] * shape[0]
            elif isinstance(values, torch.Tensor):
                values = values.detach().cpu().reshape(-1).tolist()
            histogram = self.result.setdefault("training_iteration_counts", {})
            for value in values:
                key = str(int(value))
                histogram[key] = histogram.get(key, 0) + 1
            yield batch
            count = shape[0]
            self.result["training_completed_batches"] += 1
            self.result["training_completed_samples"] += count
            smallest = self.result["training_min_batch_size"]
            self.result["training_min_batch_size"] = min(smallest, count) if smallest else count
            self.result["training_max_batch_size"] = max(self.result["training_max_batch_size"], count)
            self.result["training_input_shape"] = "x".join(map(str, shape[1:]))


def empty_training_result() -> dict[str, Any]:
    return dict(
        training_peak_allocated_gib="", training_peak_reserved_gib="",
        training_status="error", training_notes="", training_completed_batches=0,
        training_completed_samples=0, training_min_batch_size=0,
        training_max_batch_size=0, training_input_shape="",
        training_elapsed_seconds="", training_samples_per_second="",
        training_complete=False, training_loss_metrics={}, training_iteration_counts={},
        training_partial_peak_allocated_gib="", training_partial_peak_reserved_gib="",
        device="", gpu="", torch_version=torch.__version__, cuda_version=torch.version.cuda,
        cudnn_version="", python_version=platform.python_version(), training_fallback_iterations=0,
    )


def measure_training_epoch(trainer: Trainer, loader, patch_size: int, result: dict) -> None:
    """Include model, activations, loss, metrics, gradients and optimizer state."""
    observed = ObservedTrainingLoader(loader, patch_size, result)
    torch.cuda.synchronize(trainer.device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(trainer.device)
    started = time.perf_counter()
    try:
        metrics = trainer.train_one_epoch(observed)
        torch.cuda.synchronize(trainer.device)
        if not result["training_completed_batches"]:
            raise ValueError("Training epoch completed without any batches.")
        result.update(
            training_peak_allocated_gib=torch.cuda.max_memory_allocated(trainer.device) / 2**30,
            training_peak_reserved_gib=torch.cuda.max_memory_reserved(trainer.device) / 2**30,
            training_status="ok", training_complete=True, training_loss_metrics=metrics,
        )
    finally:
        # Preserve the original exception even if CUDA is no longer usable.
        if not result["training_complete"]:
            with suppress(Exception):
                torch.cuda.synchronize(trainer.device)
        # Preserve useful partial measurements on OOM; never call them full-epoch peaks.
        result["training_elapsed_seconds"] = time.perf_counter() - started
        if result["training_complete"]:
            result["training_samples_per_second"] = result["training_completed_samples"] / result["training_elapsed_seconds"]
        else:
            with suppress(Exception):
                result["training_partial_peak_allocated_gib"] = torch.cuda.max_memory_allocated(trainer.device) / 2**30
                result["training_partial_peak_reserved_gib"] = torch.cuda.max_memory_reserved(trainer.device) / 2**30


def _training_worker(benchmark: TrainingBenchmark, model_config: dict,
                     device_name: str, result_path: Path) -> None:
    from src.analysis.model_complexity import failure

    result = empty_training_result()
    loader = None
    try:
        config = benchmark.config
        device = torch.device(device_name)
        torch.cuda.set_device(device.index if device.index is not None else 0)
        result.update(device=str(device), gpu=torch.cuda.get_device_name(device),
                      torch_version=torch.__version__, cuda_version=torch.version.cuda,
                      cudnn_version=torch.backends.cudnn.version(), python_version=platform.python_version(),
                      training_fallback_iterations=int(config["loss"].get("iterations", 0)))
        configure_torch_multiprocessing()
        seed = int(config["train"]["seed"])
        set_seed(seed)
        logger = logging.getLogger(__name__)
        # Model initialization consumes RNG differently for each architecture. Reset
        # again before data construction so the epoch sees the same inputs.
        model = build_model(model_config).to(device)
        loss = build_loss(config["loss"])
        optimizer = build_optimizer(model, config["optimizer"])
        trainer = Trainer(
            model=model, loss_fn=loss, optimizer=optimizer, scheduler=None,
            device=device, train_config=config["train"], loss_config=config["loss"],
            logger=logger, fold_dir=benchmark.work_dir, data_config=config["data"],
            augmentations_config=config["augmentations"],
            segmentation_config=config["segmentation"],
            validation_config=config["validation"],
            checkpointing_config=config["checkpointing"], refit=True,
        )
        set_seed(seed)
        factory = build_training_loader_factory(
            config, benchmark.inputs.original_records,
            benchmark.inputs.splits[0].train_sources, logger,
            static_cache=benchmark.cache,
            fives_patch_records=benchmark.inputs.fives_patch_records,
            soft_cldice_iterations=benchmark.inputs.soft_cldice_iterations,
            fold_index=0,
        )
        loader = factory(1)
        _seed_dataset_transforms(loader.dataset, seed)
        measure_training_epoch(trainer, loader, int(config["patching"]["patch_size"]), result)
    except Exception as error:
        result["training_status"] = failure(error)
        result["training_notes"] = f"{type(error).__name__}: {error}"
    finally:
        shutdown_dataloader(loader)
        cleanup_dataloader_cache(loader)
        if benchmark.cache is not None:
            benchmark.cache.close()
        result_path.write_text(json.dumps(result), encoding="utf-8")


def benchmark_training_variant(benchmark: TrainingBenchmark, model_config: dict,
                               device: torch.device) -> dict[str, Any]:
    """A fresh interpreter and CUDA allocator per variant, even after an OOM."""
    result = empty_training_result()
    with tempfile.TemporaryDirectory(prefix="variant-", dir=benchmark.work_dir) as directory:
        result_path = Path(directory) / "result.json"
        process = multiprocessing.get_context("spawn").Process(
            target=_training_worker,
            args=(benchmark, model_config, str(device), result_path),
        )
        try:
            process.start()
            process.join()
            if process.exitcode == 0 and result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
            else:
                result["training_notes"] = f"Training worker exited with code {process.exitcode}; epoch incomplete."
        except Exception as error:
            result["training_notes"] = f"Training worker: {type(error).__name__}: {error}"
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
    return {**result, **benchmark.metadata}

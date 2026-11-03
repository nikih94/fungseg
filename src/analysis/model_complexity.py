"""Compare training-factory models with MMEngine's FMA=1 FLOP convention."""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from typing import Any

import torch

from src.models.factory import build_model
from src.models.wrappers import extract_logits
from src.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {
    "SegFormer": "experiments/all-model-eval/segformer/segformer-b3.yaml",
    "DeepLabV3+": "experiments/all-model-eval/deeplabV3+/deeplabv3plus-resnet50.yaml",
    "UNet++": "experiments/all-model-eval/unet++/unetplusplus-resnet50.yaml",
    "HRNet": "experiments/all-model-eval/hrnet/hrnetv2-w32-fcn.yaml",
}
VARIANTS = (
    [("SegFormer", f"B{i}", "segformer", f"mit_b{i}") for i in range(4)]
    + [(label, f"ResNet{i}", f"{prefix}_resnet{i}", f"resnet{i}")
       for label, prefix in [("DeepLabV3+", "deeplabv3plus"), ("UNet++", "unetplusplus")]
       for i in (18, 34, 50, 101)]
    + [("HRNet", f"HRNetV2-W{i}", f"hrnetv2_w{i}", f"hrnetv2_w{i}") for i in (18, 32, 40, 48)]
)
METRIC = "MMEngine FlopAnalyzer GFLOPs (FMA=1); unsupported operators are excluded"


def architecture(name: str) -> str:
    name = name.lower()
    for prefix, label in [("segformer", "SegFormer"), ("deeplabv3plus", "DeepLabV3+"),
                          ("unetplusplus", "UNet++"), ("hrnet", "HRNet")]:
        if name.startswith(prefix):
            return label
    raise ValueError(f"Unsupported base architecture: {name}")


def model_configs(config: dict[str, Any], overrides: dict[str, Path] | None = None) -> dict[str, dict]:
    """Use each architecture's training YAML; the supplied base wins for its family."""
    models = {label: load_config(ROOT / path)["model"] for label, path in CONFIGS.items()}
    models[architecture(config["model"]["name"])] = deepcopy(config["model"])
    for label, path in (overrides or {}).items():
        if label not in CONFIGS:
            raise ValueError(f"Unknown architecture {label}; choose from {list(CONFIGS)}")
        models[label] = load_config(path)["model"]
    for model in models.values():
        model.update(num_classes=config["model"]["num_classes"],
                     in_channels=config["model"].get("in_channels", 3), encoder_weights="imagenet")
    return models


def parameter_counts(model: torch.nn.Module) -> tuple[int, int, int]:
    # All supported factory architectures, including the MMSeg adapter, own .encoder.
    encoder = model.encoder
    total = sum(p.numel() for p in model.parameters())
    count = sum(p.numel() for p in encoder.parameters())
    if not 0 < count < total:
        raise ValueError(f"Invalid encoder/total parameter counts: {count}/{total}")
    return count, total, sum(p.numel() for p in model.parameters() if p.requires_grad)


def profile_forward(model: torch.nn.Module, inputs: torch.Tensor) -> tuple[float, dict]:
    from mmengine.analysis import FlopAnalyzer

    with torch.inference_mode():
        analyzer = FlopAnalyzer(model, inputs)
        analyzer.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
        total = analyzer.total()
        unsupported = dict(analyzer.unsupported_ops())
    return total / 1e9, unsupported


def inference_peak(model: torch.nn.Module, inputs: torch.Tensor, classes: int) -> float:
    """Absolute allocated GiB, including model/input/output, after two warmups."""
    model.eval()
    with torch.inference_mode():
        for _ in range(2):
            output = extract_logits(model(inputs))
            if tuple(output.shape) != (1, classes, *inputs.shape[-2:]):
                raise ValueError(f"Unexpected output shape: {tuple(output.shape)}")
            del output
        torch.cuda.synchronize(inputs.device)
        torch.cuda.reset_peak_memory_stats(inputs.device)
        output = extract_logits(model(inputs))
        torch.cuda.synchronize(inputs.device)
        peak = torch.cuda.max_memory_allocated(inputs.device) / 2**30
        del output
    return peak


def failure(error: Exception) -> str:
    if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower():
        return "OOM"
    if isinstance(error, (ImportError, NotImplementedError, ValueError)):
        return "unsupported"
    return "error"


def benchmark_variant(variant: tuple[str, str, str, str], config: dict,
                      patch_size: int, device: torch.device) -> dict[str, Any]:
    label, backbone, name, encoder = variant
    config = deepcopy(config)
    config.update(name=name, encoder_name=encoder)
    row: dict[str, Any] = dict(model=label, backbone=backbone, encoder_params="unsupported",
        total_params="unsupported", trainable_params="unsupported", gflops="unsupported",
        peak_vram_gib="N/A (CPU)", status="ok", notes="", model_config=json.dumps(config, sort_keys=True))
    model = inputs = None
    try:
        model = build_model(config).eval()
        row["encoder_params"], row["total_params"], row["trainable_params"] = parameter_counts(model)
        inputs = torch.zeros(1, config.get("in_channels", 3), patch_size, patch_size)
        # Profile on CPU so tracing allocations never contaminate CUDA peak statistics.
        try:
            with torch.inference_mode():
                output = extract_logits(model(inputs))
                shape = tuple(output.shape)
                del output
            if shape != (1, config["num_classes"], patch_size, patch_size):
                raise ValueError(f"Unexpected output shape: {shape}")
            row["gflops"], uncounted = profile_forward(model, inputs)
            if uncounted:
                row["status"] = "partial"
                row["notes"] = "Uncounted operators: " + json.dumps(uncounted, sort_keys=True)
        except Exception as error:
            row["gflops"] = failure(error)
            row["status"] = failure(error)
            row["notes"] = f"Profiling: {type(error).__name__}: {error}"
        if device.type == "cuda":
            model = model.to(device)
            inputs = inputs.to(device)
            row["peak_vram_gib"] = inference_peak(model, inputs, config["num_classes"])
    except Exception as error:
        state = failure(error)
        row["status"] = state
        if model is None:
            for key in ("encoder_params", "total_params", "trainable_params", "gflops"):
                row[key] = state
        if device.type == "cuda":
            row["peak_vram_gib"] = state
        row["notes"] += f" {type(error).__name__}: {error}"
    finally:
        del model, inputs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


def write_results(rows: list[dict], output_dir: Path, patch_size: int, device: torch.device) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(patch_size=patch_size, batch_size=1, dtype="float32", device=str(device),
                    metric=METRIC, torch_version=torch.__version__)
    if device.type == "cuda":
        metadata["gpu"] = torch.cuda.get_device_name(device)
    with (output_dir / "model_complexity.csv").open("w", newline="", encoding="utf-8") as handle:
        records = [dict(row, **metadata) for row in rows]
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    def cell(value: Any) -> str:
        return (f"{value:.3f}" if isinstance(value, float) else str(value)).replace("|", "\\|").replace("\n", " ")
    lines = [f"{METRIC}. Batch 1, float32, eval/inference mode. Device: {metadata.get('gpu', device)}.",
             "VRAM is absolute peak allocated GiB, including weights and tensors; CUDA reserved memory is excluded.", "",
             f"| Model | Backbone | Encoder params | Total params | GFLOPs (FMA=1) @ {patch_size}x{patch_size} | Peak VRAM (GiB) | Status | Notes |",
             "|---|---|---:|---:|---:|---:|---|---|"]
    keys = ("model", "backbone", "encoder_params", "total_params", "gflops", "peak_vram_gib", "status", "notes")
    lines.extend("| " + " | ".join(cell(row[k]) for k in keys) + " |" for row in rows)
    if rows and "training_status" in rows[0]:
        settings = rows[0]
        lines.extend([
            "", "### One-epoch training CUDA memory", "",
            f"Epoch 1, fold 0; requested batch size {settings['training_batch_size']}; "
            f"{settings['training_precision']}; input {settings['training_patch_size']}x{settings['training_patch_size']}; "
            f"seed {settings['training_seed']}.",
            "Each model uses a fresh process and optimizer with the same base-config training recipe and source membership.",
            "Peaks include weights, activations, loss, training metrics, gradients and optimizer state, including the first step.",
            "Allocated/reserved are absolute PyTorch CUDA allocator peaks, not total GPU usage from nvidia-smi. "
            "No training warmup, validation, checkpoint saving or scheduler stepping. Failed epochs have no successful peak.",
            "The full effective training recipe and source membership fingerprint are recorded in the CSV.", "",
            "| Model | Backbone | Training allocated (GiB) | Training reserved (GiB) | Completed batches | Completed samples | Min batch | Max batch | Input CxHxW | Training status | Notes |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        ])
        training_keys = ("model", "backbone", "training_peak_allocated_gib", "training_peak_reserved_gib",
                         "training_completed_batches", "training_completed_samples", "training_min_batch_size",
                         "training_max_batch_size", "training_input_shape", "training_status", "training_notes")
        lines.extend("| " + " | ".join(cell(row[k]) for k in training_keys) + " |" for row in rows)
    markdown = "\n".join(lines) + "\n"
    (output_dir / "model_complexity.md").write_text(markdown, encoding="utf-8")
    return markdown


def write_checkpoint_sweep(rows: list[dict], output_dir: Path) -> None:
    """Persist after every variant, including failed and incomplete epochs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = rows[0]
    for row in rows:
        for metric in ("peak_allocated_gib", "peak_reserved_gib", "elapsed_seconds"):
            key = "training_" + metric
            row[metric + "_vs_baseline"] = (
                row[key] / baseline[key]
                if baseline["training_complete"] and row["training_complete"]
                and isinstance(baseline[key], (int, float)) and baseline[key] > 0 else ""
            )
    stem = output_dir / "soft_skeleton_checkpoint_sweep"
    stem.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()} for row in rows)
    keys = ("variant", "training_status", "training_complete", "training_completed_batches",
            "training_completed_samples", "training_peak_allocated_gib", "training_peak_reserved_gib",
            "training_elapsed_seconds", "training_samples_per_second", "peak_allocated_gib_vs_baseline",
            "elapsed_seconds_vs_baseline", "training_notes")
    lines = ["One complete epoch per variant; exact configured model and training recipe, first split, fresh CUDA process.",
             "Setup, validation, test evaluation, profiling and checkpoint saving are excluded. Epoch time includes data loading and training metrics.",
             "Incomplete epochs have partial peaks only in CSV/JSON and no throughput or baseline ratios. Ratios require both epochs to complete.",
             "Iteration histograms count all encountered samples, including a failed batch; zero-weight losses may skip skeletonization.",
             "A successful first epoch does not guarantee later epochs fit GPU memory.", "",
             "| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(key, "")).replace("|", "\\|").replace("\n", " ") for key in keys) + " |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_checkpoint_sweep(config: dict, chunks: list[int], device: torch.device, output_dir: Path) -> list[dict]:
    from dataclasses import replace
    from src.analysis.training_memory import benchmark_training_variant, prepare_training_benchmark, training_config

    effective = training_config(config, None, None)
    rows = []
    with prepare_training_benchmark(effective) as benchmark:
        for chunk in [None, *dict.fromkeys(chunks)]:
            variant_config = deepcopy(effective)
            settings = dict(enabled=chunk is not None, iterations_per_checkpoint=chunk or 10)
            variant_config["loss"]["soft_skeleton_checkpointing"] = settings
            metadata = deepcopy(benchmark.metadata)
            recipe = json.loads(metadata["training_config"])
            recipe["loss"] = variant_config["loss"]
            metadata["training_config"] = json.dumps(recipe, sort_keys=True)
            variant = replace(benchmark, config=variant_config, metadata=metadata)
            label = "baseline" if chunk is None else f"chunk-{chunk}"
            print(f"Training checkpoint sweep {label} for one epoch...", flush=True)
            row = benchmark_training_variant(variant, deepcopy(config["model"]), device)
            row.update(variant=label, soft_skeleton_checkpointing=settings,
                       model_config=deepcopy(config["model"]))
            rows.append(row)
            write_checkpoint_sweep(rows, output_dir)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--soft-skeleton-checkpoint-sweep", nargs="+", type=int, metavar="CHUNK")
    parser.add_argument("--training-vram", action="store_true",
                        help="Also measure one real training epoch per variant on CUDA using the first split.")
    parser.add_argument("--batch-size", type=int,
                        help="Training batch size; defaults to data.batch_size. Requires --training-vram.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/model_complexity"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-config", action="append", default=[], metavar="ARCH=PATH",
                        help="Override an architecture YAML, e.g. 'SegFormer=experiment.yaml'")
    args = parser.parse_args(argv)
    for item in args.model_config:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            parser.error("--model-config requires ARCH=PATH")
    if args.batch_size is not None and (not args.training_vram or args.batch_size <= 0):
        parser.error("--batch-size must be positive and requires --training-vram")
    if args.patch_size is not None and args.patch_size <= 0:
        parser.error("patch size must be positive")
    try:
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("device must be CPU or an available CUDA device")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        parser.error("CUDA device index is unavailable")
    if args.soft_skeleton_checkpoint_sweep is not None:
        if device.type != "cuda":
            parser.error("--soft-skeleton-checkpoint-sweep requires CUDA")
        if any(value <= 0 for value in args.soft_skeleton_checkpoint_sweep):
            parser.error("checkpoint chunk sizes must be positive")
        if args.model_config or args.patch_size is not None or args.batch_size is not None or args.training_vram:
            parser.error("checkpoint sweep uses the exact config; model/patch/batch overrides and --training-vram are incompatible")
    if args.training_vram and device.type != "cuda":
        parser.error("--training-vram requires an available CUDA device")
    return args


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    patch_size = args.patch_size if args.patch_size is not None else int(config["patching"]["patch_size"])
    if patch_size <= 0:
        raise ValueError("patch size must be positive")
    device = torch.device(args.device)
    if args.soft_skeleton_checkpoint_sweep is not None:
        run_checkpoint_sweep(config, args.soft_skeleton_checkpoint_sweep, device, args.output_dir)
        return
    overrides = {}
    for item in args.model_config:
        label, sep, path = item.partition("=")
        if not sep:
            raise ValueError("--model-config requires ARCH=PATH")
        overrides[label] = Path(path)
    configs = model_configs(config, overrides)
    rows = []
    with ExitStack() as stack:
        benchmark = None
        if args.training_vram:
            from src.analysis.training_memory import (
                benchmark_training_variant, prepare_training_benchmark, training_config,
            )
            effective = training_config(config, args.patch_size, args.batch_size)
            print("Preparing first-split training data for one-epoch VRAM measurements...", flush=True)
            benchmark = stack.enter_context(prepare_training_benchmark(effective))
        for variant in VARIANTS:
            print(f"Benchmarking {variant[0]} {variant[1]}...", flush=True)
            row = benchmark_variant(variant, configs[variant[0]], patch_size, device)
            if benchmark is not None:
                print(f"Training {variant[0]} {variant[1]} for one epoch...", flush=True)
                model_config = deepcopy(configs[variant[0]])
                model_config.update(name=variant[2], encoder_name=variant[3])
                row.update(benchmark_training_variant(benchmark, model_config, device))
            rows.append(row)
            write_results(rows, args.output_dir, patch_size, device)
    print(write_results(rows, args.output_dir, patch_size, device))


if __name__ == "__main__":
    main()

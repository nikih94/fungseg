"""Compare training-factory models with MMEngine's FMA=1 FLOP convention."""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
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
    "SegFormer": "multiclass-config-segformer.yaml",
    "DeepLabV3+": "multiclass-config-deeplabV3+.yaml",
    "UNet++": "multiclass-config.yaml",
    "HRNet": "multiclass-config-HRNet.yaml",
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
    markdown = "\n".join(lines) + "\n"
    (output_dir / "model_complexity.md").write_text(markdown, encoding="utf-8")
    return markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/model_complexity"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-config", action="append", default=[], metavar="ARCH=PATH",
                        help="Override an architecture YAML, e.g. 'SegFormer=experiment.yaml'")
    args = parser.parse_args()
    config = load_config(args.config)
    patch_size = args.patch_size if args.patch_size is not None else int(config["patching"]["patch_size"])
    if patch_size <= 0:
        parser.error("patch size must be positive")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("device must be CPU or an available CUDA device")
    overrides = {}
    for item in args.model_config:
        label, sep, path = item.partition("=")
        if not sep:
            parser.error("--model-config requires ARCH=PATH")
        overrides[label] = Path(path)
    configs = model_configs(config, overrides)
    rows = []
    for variant in VARIANTS:
        print(f"Benchmarking {variant[0]} {variant[1]}...", flush=True)
        rows.append(benchmark_variant(variant, configs[variant[0]], patch_size, device))
        write_results(rows, args.output_dir, patch_size, device)
    print(write_results(rows, args.output_dir, patch_size, device))


if __name__ == "__main__":
    main()

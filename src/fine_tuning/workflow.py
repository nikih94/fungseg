from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import logging
import math
from pathlib import Path
import random
from uuid import uuid4

import numpy as np
from PIL import Image
import torch
from torch import nn
import yaml

from src.data.training_setup import build_training_loader_factory
from src.engine.trainer import Trainer
from src.inference.core import predict_probabilities_on_image, resolve_device, save_rgb_image
from src.inference.test_evaluation import create_test_evaluation_overlay
from src.losses.factory import build_loss
from src.metrics.segmentation import (
    dice_score_from_masks, f1_score_from_masks, iou_score_from_masks,
    precision_score_from_masks, recall_score_from_masks,
)
from src.models.factory import build_model
from src.models.wrappers import extract_logits
from src.optim.factory import build_optimizer
from src.patching import OriginalImageRecord, build_original_image_records
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.io import load_rgb_image, save_csv, save_json, save_mask_image, save_yaml
from src.utils.seed import set_seed

DEFAULTS = dict(train_images=5, seed=42, epochs=5, learning_rate=1e-5,
                batch_size=2, device="auto", threshold=0.5, output_root="runs/fine_tuning",
                filter_empty_patches=True, min_foreground_pixels=1,
                soft_cldice_iterations=5, soft_cldice_weight=0.0)


def load_settings(path: str | Path) -> dict:
    with Path(path).open() as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Fine-tuning configuration must be a mapping.")
    required = {"source_config", "source_checkpoint", "image_dir", "mask_dir"}
    if required - raw.keys():
        raise ValueError(f"Missing settings: {sorted(required - raw.keys())}")
    if raw.keys() - required - DEFAULTS.keys():
        raise ValueError(f"Unknown settings: {sorted(raw.keys() - required - DEFAULTS.keys())}")
    settings = {**DEFAULTS, **raw}
    for key in ("train_images", "epochs", "batch_size", "seed", "min_foreground_pixels", "soft_cldice_iterations"):
        value = settings[key]
        if type(value) is not int or value < (0 if key == "seed" else 1):
            raise ValueError(f"{key} must be an integer >= {0 if key == 'seed' else 1}.")
    if type(settings["filter_empty_patches"]) is not bool:
        raise ValueError("filter_empty_patches must be boolean.")
    for key in ("learning_rate", "threshold", "soft_cldice_weight"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite and numeric.")
    if settings["learning_rate"] <= 0 or not 0 < settings["threshold"] < 1:
        raise ValueError("learning_rate must be positive and threshold must be between 0 and 1.")
    if not 0 <= settings["soft_cldice_weight"] <= 1:
        raise ValueError("soft_cldice_weight must be between 0 and 1.")
    for key in (*required, "output_root"):
        settings[key] = str(Path(settings[key]).resolve())
    for key in ("source_config", "source_checkpoint"):
        if not Path(settings[key]).is_file():
            raise FileNotFoundError(settings[key])
    return settings


def discover_records(image_dir: str | Path, mask_dir: str | Path,
                     extensions: list[str]) -> list[OriginalImageRecord]:
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise ValueError("image_dir and mask_dir must be existing directories.")
    images: dict[str, Path] = {}
    masks: dict[str, Path] = {}
    for path in sorted(image_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {s.lower() for s in extensions}:
            if path.stem in images:
                raise ValueError(f"Duplicate image stem: {images[path.stem]}, {path}")
            images[path.stem] = path
    for path in sorted(mask_dir.iterdir()):
        if path.is_file() and path.suffix.lower() == ".png" and path.stem.startswith("GT_skeleton_"):
            stem = path.stem.removeprefix("GT_skeleton_")
            if stem in masks:
                raise ValueError(f"Duplicate mask identity: {masks[stem]}, {path}")
            masks[stem] = path
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Unmatched Cardini pairs: missing masks={sorted(images.keys() - masks.keys())}, "
                         f"missing images={sorted(masks.keys() - images.keys())}; images={len(images)}")
    pairs = []
    for stem, image_path in images.items():
        with Image.open(image_path) as image, Image.open(masks[stem]) as mask:
            values = np.asarray(mask)
            if image.size != mask.size:
                raise ValueError(f"Dimension mismatch: {image_path}, {masks[stem]}")
            if values.ndim != 2 or not np.isin(values, [0, 255]).all():
                raise ValueError(f"Expected a single-channel 0/255 binary mask: {masks[stem]}")
        pairs.append((image_path, masks[stem]))
    return build_original_image_records(pairs)


def split_records(records: list[OriginalImageRecord], count: int, seed: int):
    if type(count) is not int or not 1 <= count < len(records):
        raise ValueError("train_images must be at least 1 and smaller than the number of images.")
    ordered = sorted(records, key=lambda record: record.source_id)
    random.Random(seed).shuffle(ordered)
    return ordered[:count], ordered[count:]


class LociAdapter(nn.Module):
    """Keep the original head while exposing binary loci logits to shared helpers."""

    def __init__(self, model: nn.Module, multiclass: bool):
        super().__init__()
        self.model = model
        self.multiclass = multiclass

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = extract_logits(self.model(images))
        expected = 3 if self.multiclass else 1
        if logits.ndim != 4 or logits.shape[1] != expected:
            raise ValueError(f"Expected {expected} output channels, got {tuple(logits.shape)}")
        if not self.multiclass:
            return logits
        return logits[:, 1:2] - torch.logsumexp(logits[:, [0, 2]], dim=1, keepdim=True)


def task_config(source: dict, settings: dict) -> tuple[dict, bool]:
    segmentation = source["segmentation"]
    multiclass = segmentation["mode"] == "multiclass"
    if not multiclass and (segmentation["mode"] != "binary" or segmentation["target"] != "loci"):
        raise ValueError("Fine-tuning requires a multiclass or binary loci checkpoint, not binary inoculum.")
    if source["model"].get("num_classes", 3 if multiclass else 1) != (3 if multiclass else 1):
        raise ValueError("Incompatible model output channels.")
    if multiclass and segmentation["classes"] != {"background": 0, "loci": 1, "inoculum": 2}:
        raise ValueError("Expected class IDs background=0, loci=1, inoculum=2.")
    config = deepcopy(source)
    config["segmentation"] = {"mode": "binary", "target": "loci"}
    config["model"]["num_classes"] = 1  # Adapter output; never used to build the underlying model.
    config["data"].update(batch_size=settings["batch_size"], use_fives=False, drop_last=False,
                          num_workers=0, persistent_workers=False,
                          spread_inoculum={"enabled": False, "allow_repetition": False},
                          train_patch_cache={"enabled": False})
    config["join_masks"] = {"enabled": False, "merge_with_loci": False, "evaluation_enabled": False}
    weight = settings["soft_cldice_weight"]
    config["loss"] = {
        "name": "bce_dice_soft_cldice" if weight > 0 else "bce_dice",
        "bce_weight": (1.0 - weight) / 2, "dice_weight": (1.0 - weight) / 2,
        "soft_cldice_weight": weight, "iterations": settings["soft_cldice_iterations"],
    }
    config["optimizer"] = {"name": "adamw", "lr": settings["learning_rate"], "weight_decay": 0.0}
    config["scheduler"] = {"name": "none"}
    config["train"].update(seed=settings["seed"], epochs=settings["epochs"], device=settings["device"],
                           threshold=settings["threshold"], compute_hard_cldice_metrics=False)
    config["inference"]["threshold"] = settings["threshold"]
    config["patching"].update(mask_threshold=127,
                              filter_empty_patches=settings["filter_empty_patches"],
                              min_foreground_pixels=settings["min_foreground_pixels"])
    config["validation"] = {"full_image": {"enabled": False}}
    config["checkpointing"] = {"primary": "current", "save_last": False,
        "selections": {"current": {"enabled": True, "filename": "final.pt", "monitor": "val_loss", "mode": "min"}}}
    config["train"]["scheduler_monitor"] = "val_loss"
    return config, multiclass


def evaluate(model: nn.Module, records: list[OriginalImageRecord], config: dict,
             output: Path, device: torch.device) -> dict[str, float]:
    metrics = dict(precision=precision_score_from_masks, recall=recall_score_from_masks,
                   f1=f1_score_from_masks, dice=dice_score_from_masks, iou=iou_score_from_masks)
    rows = []
    threshold = config["inference"]["threshold"]
    for record in records:
        probabilities = predict_probabilities_on_image(model, record.image_path, config, device)
        with Image.open(record.mask_path) as image:
            target = np.asarray(image) > 127
        if probabilities.shape != target.shape:
            raise ValueError(f"Prediction/target shape mismatch: {record.source_id}")
        prediction = probabilities >= threshold
        pred_tensor, target_tensor = torch.from_numpy(prediction), torch.from_numpy(target)
        rows.append({"source_id": record.source_id, "threshold": threshold,
                     **{name: float(fn(pred_tensor, target_tensor)) for name, fn in metrics.items()}})
        save_mask_image(output / "masks" / f"{record.image_path.stem}_mask.png", prediction.astype(np.uint8) * 255)
        save_rgb_image(output / "overlays" / f"{record.image_path.stem}_overlay.png",
                       create_test_evaluation_overlay(load_rgb_image(record.image_path), target,
                                                      prediction.astype(np.uint8) * 255, False))
    summary = {name: float(np.mean([row[name] for row in rows])) for name in metrics}
    save_csv(output / "per_image_metrics.csv", rows)
    save_json(output / "summary.json", {"images": len(records), "aggregation": "mean_per_image", **summary})
    return summary


def run(config_path: str | Path) -> Path:
    settings = load_settings(config_path)
    source = load_config(settings["source_config"])
    config, multiclass = task_config(source, settings)
    records = discover_records(settings["image_dir"], settings["mask_dir"], source["data"]["image_extensions"])
    training, testing = split_records(records, settings["train_images"], settings["seed"])
    set_seed(settings["seed"])
    device = resolve_device(settings["device"])
    model_config = {**source["model"], "encoder_weights": None}
    base_model = build_model(model_config).to(device)
    load_checkpoint(settings["source_checkpoint"], base_model, map_location=device)
    model = LociAdapter(base_model, multiclass)
    output = Path(settings["output_root"]) / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    save_yaml(output / "fine_tuning.yaml", settings)
    save_yaml(output / "source_config.yaml", source)
    save_yaml(output / "task_config.yaml", config)
    # Ordinary inference needs the original head/segmentation plus effective preprocessing.
    inference_config = deepcopy(config)
    inference_config["model"] = model_config
    inference_config["segmentation"] = deepcopy(source["segmentation"])
    save_yaml(output / "config.yaml", inference_config)
    save_json(output / "provenance.json", {"source_checkpoint": settings["source_checkpoint"],
                                          "source_config": settings["source_config"], "task": "loci_vs_rest"})
    save_csv(output / "split_manifest.csv", [
        {"source_id": r.source_id, "image_path": str(r.image_path), "mask_path": str(r.mask_path), "split": split}
        for split, members in (("train", training), ("test", testing)) for r in members])
    before = evaluate(model, testing, config, output / "before", device)
    logger = logging.getLogger(__name__)
    loader_factory = build_training_loader_factory(config, training, [r.source_id for r in training], logger)
    optimizer = build_optimizer(base_model, config["optimizer"])
    trainer = Trainer(model, build_loss(config["loss"]), optimizer, None, device,
                      config["train"], config["loss"], logger, output, config["data"],
                      augmentations_config=config["augmentations"], segmentation_config=config["segmentation"],
                      validation_config=config["validation"], checkpointing_config=config["checkpointing"], refit=True)
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        history.append({"epoch": epoch, **trainer.train_one_epoch(loader_factory(epoch), epoch, settings["epochs"])})
        save_csv(output / "epoch_metrics.csv", history)
    save_checkpoint(output / "final.pt", base_model, optimizer, None, settings["epochs"],
                    {**history[-1], "lr": settings["learning_rate"]}, inference_config)
    after = evaluate(model, testing, config, output / "after", device)
    comparison = [{"metric": name, "before": value, "after": after[name], "delta": after[name] - value}
                  for name, value in before.items()]
    save_csv(output / "comparison.csv", comparison)
    save_json(output / "comparison.json", {"aggregation": "mean_per_image", "images": len(testing), "metrics": comparison})
    return output

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import yaml


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def save_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_mask_image(path: str | Path, mask: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(path)


def _repair_raw_16bit_tiff_tiles(image: Image.Image) -> None:
    if image.format != "TIFF" or image.mode != "I;16":
        return

    repaired_tiles = []
    for tile in image.tile:
        if tile[0] == "raw":
            tile = tile._replace(args=("I;16", 0, 1))
        repaired_tiles.append(tile)
    image.tile = repaired_tiles


def load_rgb_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        _repair_raw_16bit_tiff_tiles(image)
        if image.format == "TIFF" and image.mode == "I;16":
            grayscale = np.asarray(image).astype(np.uint16, copy=False)
            grayscale_8bit = (grayscale >> 8).astype(np.uint8)
            return np.repeat(grayscale_8bit[..., np.newaxis], 3, axis=2)
        return np.array(image.convert("RGB"))

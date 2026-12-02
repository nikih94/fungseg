"""Segment a directory with the portable fungal HRNet model."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

PATCH = 768
CLASSES = ("background", "loci", "inoculum")
EXTENSIONS = {".png", ".jpeg", ".jpg", ".tif", ".tiff"}
OUTPUT_SUFFIXES = tuple(
    f".fungseg-{name}.png" for name in ("foreground", *CLASSES[1:])
) + tuple(f".fungseg-prob-{name}.tif" for name in CLASSES)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
SCALE = 1 / (np.array([0.229, 0.224, 0.225], np.float32) * 255)


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.format == "TIFF" and image.mode == "I;16":
            image.tile = [
                tile._replace(args=("I;16", 0, 1)) if tile[0] == "raw" else tile
                for tile in image.tile
            ]
            gray = (np.asarray(image) >> 8).astype(np.uint8)
            return np.repeat(gray[..., None], 3, axis=2)
        return np.array(image.convert("RGB"))


def starts(length: int, stride: int) -> list[int]:
    last = max(0, length - PATCH)
    positions = list(range(0, last + 1, stride))
    if positions[-1] != last:
        positions.append(last)
    return positions


@torch.inference_mode()
def predict(model, rgb: np.ndarray, stride: int, device: str) -> np.ndarray:
    height, width = rgb.shape[:2]
    sums = np.zeros((3, height, width), np.float32)
    counts = np.zeros((height, width), np.float32)
    for y in starts(height, stride):
        for x in starts(width, stride):
            crop = rgb[y:y + PATCH, x:x + PATCH]
            h, w = crop.shape[:2]
            patch = np.zeros((PATCH, PATCH, 3), np.float32)
            patch[:h, :w] = crop
            patch -= MEAN
            patch *= SCALE
            batch = torch.from_numpy(patch).permute(2, 0, 1).contiguous().unsqueeze(0)
            logits = model(batch.to(device))
            probs = logits.softmax(1)[0, :, :h, :w].cpu().numpy()
            sums[:, y:y + h, x:x + w] += probs
            counts[y:y + h, x:x + w] += 1
    sums /= counts
    return sums


def save_outputs(base: Path, probs: np.ndarray, mode: str, target: str) -> None:
    labels = probs.argmax(axis=0)
    for name in ([target] if mode == "single" else CLASSES[1:]):
        mask = labels != 0 if name == "foreground" else labels == CLASSES.index(name)
        Image.fromarray(mask.astype(np.uint8) * 255).save(f"{base}.fungseg-{name}.png")
    if mode == "probabilities":
        for name, plane in zip(CLASSES, probs):
            Image.fromarray(plane).save(f"{base}.fungseg-prob-{name}.tif")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Defaults to the input directory")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("hrnet_w48_fcn.ts"))
    parser.add_argument("--mode", choices=("single", "separate", "probabilities"), default="single")
    parser.add_argument("--target", choices=("foreground", *CLASSES[1:]), help="Single mask target (default: foreground)")
    parser.add_argument("--stride", type=int, default=384, help="Patch step in pixels (default: 384)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not 1 <= args.stride <= PATCH:
        parser.error("--stride must be between 1 and 768")
    if args.target and args.mode != "single":
        parser.error("--target applies only to --mode single")
    if not args.input_dir.is_dir() or not args.model.is_file():
        parser.error(f"Check input directory {args.input_dir} and portable model {args.model}")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    images = sorted(p for p in args.input_dir.iterdir() if p.is_file()
                    and p.suffix.lower() in EXTENSIONS and not p.name.lower().endswith(OUTPUT_SUFFIXES))
    if not images:
        parser.error("No supported input images found")
    out = args.output_dir or args.input_dir
    out.mkdir(parents=True, exist_ok=True)
    model = torch.jit.load(str(args.model), map_location=device).eval()
    for path in images:
        print(f"[{device}] {path.name}", flush=True)
        save_outputs(out / path.name, predict(model, read_rgb(path), args.stride, device),
                     args.mode, args.target or "foreground")


if __name__ == "__main__":
    main()

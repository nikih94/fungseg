# Fungal image segmentation

Copy this entire folder, including the 254 MiB model file `hrnet_w48_fcn.ts`. Open a terminal in the folder. The script runs offline after installation and reads images directly from the directory you supply.

## Install

Use Python 3.12. Create and activate a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. On Linux or Windows, install the CPU wheel with:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For an NVIDIA GPU with a CUDA 13.0-compatible driver, use `https://download.pytorch.org/whl/cu130` in the first command. On macOS, use just the requirements command for CPU inference.

## Run

```bash
python infer.py --input-dir ./images
python infer.py --input-dir ./images --output-dir ./results --mode separate
python infer.py --input-dir ./images --output-dir ./results --mode probabilities
python infer.py --input-dir ./images --mode single --target loci --stride 512 --device cpu
```

The script discovers top-level PNG, JPEG, and TIFF files. For multi-page images it reads the first page. It converts images to RGB and takes the upper eight bits of 16-bit grayscale TIFFs in Pillow mode I;16. With no output directory, results appear beside each input. A specified output directory is created automatically. Generated suffixes are reserved and ignored during discovery. Reruns replace files with the same output names.

| Mode | Outputs for plate.tif |
|---|---|
| single (default) | plate.tif.fungseg-foreground.png combines loci and inoculum. Select just one with --target loci or --target inoculum. The filename then uses that class name. |
| separate | plate.tif.fungseg-loci.png and plate.tif.fungseg-inoculum.png |
| probabilities | Both separate PNGs plus plate.tif.fungseg-prob-background.tif, plate.tif.fungseg-prob-loci.tif and plate.tif.fungseg-prob-inoculum.tif |

White (255) marks selected pixels and black (0) marks all others. Each probability TIFF is a single float32 plane at original image dimensions, with values from 0 to 1. The three probabilities sum to one per pixel, up to rounding.

The network uses fixed 768 × 768 patches. The default `--stride 384` moves half a patch each step. Smaller strides increase overlap and runtime. Valid strides range from 1 to 768. Patches cover both far edges and small inputs are zero-padded. The script averages overlapping softmax probabilities before selecting the most probable class at each pixel.

Device selection defaults to CUDA when available and otherwise CPU. Use `--device cpu` or `--device cuda` to choose explicitly. Use `--model PATH` if you move the portable model. The default looks beside infer.py. Run `python infer.py --help` for all options.

## Model provenance

The TorchScript export contains the trained weights from fold 0 of hrnetv2-w48-fcn_20261001_204247_659130_b25c84e2, checkpoint best_balanced.pt. Its three output channels represent background, loci and inoculum in that order. The model file SHA-256 is `7f1e390ac2e908757b5eb0d7a076be6b94fa6e5bb05bead047f589c6cc0581b6`.

The handoff was checked with Python 3.12, PyTorch 2.11.0 (cu130 build), NumPy 2.4.4 and Pillow 12.2.0. On a 1183 × 215 16-bit TIFF at stride 384, stitched probabilities matched the original checkpoint exactly on CPU and within 0.000001 on CUDA. Both comparisons produced identical class masks. A copied folder also passed CLI checks with a small RGB image, stride 512, in-place reruns and float TIFF round trips.

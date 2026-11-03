# Experiment groups


The queue dispatches `split.mode: leave_one_group_out` configs to `src.leave_one_out` automatically, with holdout-specific preflight and completion checks. Use the local `experiments/hrnet-leave-one-out/` group to run medium then strain sequentially:

```bash
venv/bin/python -m src.run_experiments hrnet-leave-one-out --skip-comparison --validate-only
venv/bin/python -m src.run_experiments hrnet-leave-one-out --skip-comparison
```

`--skip-comparison` suppresses queue comparisons both after each success and at queue end. Each leave-one-out run still produces its own outer-group evaluation reports. A completed holdout run is checked using its manifest, completed stages, refit checkpoints, and held-out image metrics instead of `cv_summary.json`. Failed queue attempts restart in fresh directories; manual stage resume remains available through `src.leave_one_out --resume-run`. The dedicated CLI also accepts `--run-dir` for a new exact destination, mutually exclusive with `--resume-run`.

The HRNet holdout recipes enable `loss.soft_skeleton_checkpointing` to reduce soft-clDice activation memory through recomputation, preserving the loss and batch size. Per-crop iteration counts can exceed the base iteration count, so successful dataset preflight does not guarantee that every training batch fits GPU memory.

Create an immediate subfolder here and put training YAML configs inside it, for example:

```text
experiments/vacation/
├── 01_unet.yaml
├── 02_segformer.yaml
└── 03_hrnet.yml
```

From the repository root:

```bash
venv/bin/python -m src.run_experiments vacation --validate-only
venv/bin/python -m src.run_experiments vacation
```

Files run recursively in group-relative path order; flat, nested, and mixed groups are supported. Each containing folder gets its own comparison. Symlinks are ignored, and subgroup names `batches` and `comparison` are reserved. Paths inside YAML remain relative to the repository root. Results are grouped under `runs/vacation/`. Every launch validates all configs first; invalid configs are reported and skipped while valid configs train. Validation-only returns a nonzero exit code for invalid configs. Runtime and test-evaluation failures continue to the next config after worker cleanup. Reporting failures also continue, but are recorded and make the final exit code nonzero. Unchanged successful configs are skipped on later launches; use `--force` to run them again. Optional `--timeout-hours 12` limits each training process to 12 hours.

See [the main README](../README.md#sequential-experiment-queues) for logs, restart behavior, limitations, and unattended launch instructions.

## XL model comparison

`model_comparison_XL/` uses ImageNet-pretrained U-Net++/ResNet101, DeepLabV3+/ResNet101, plain SegFormer MiT-B3, and HRNetV2-W40/FCN. Validate with `venv/bin/python -m src.run_experiments model_comparison_XL --validate-only`; omit the flag to train.

Historical GPU smoke measurements on 2026-09-22 used the local RTX A6000 (48 GB), PyTorch 2.11.0+cu130, SMP 0.5.0, 768×768 RGB inputs, FP16 autocast/GradScaler, the configured adaptive loss with 140 soft-clDice iterations, and AdamW with both parameter groups. Every synthetic training target contained loci and inoculum. Each model completed two finite-gradient optimizer updates, followed by evaluation with the configured loss at batch 8 while optimizer state remained resident. All ImageNet checkpoints loaded successfully. Sizes below count the actual segmentation model, excluding classification heads discarded from pretrained encoders.

| Model | Encoder parameters | Total parameters | Train peak allocated / reserved (GiB), batch 4 | Validation peak allocated (GiB), batch 8 |
| --- | ---: | ---: | ---: | ---: |
| U-Net++ / ResNet101 | 42,500,160 | 68,119,331 | 36.57 / 38.88 | 6.73 |
| DeepLabV3+ / ResNet101 | 42,500,160 | 45,670,227 | 31.64 / 33.47 | 2.13 |
| Prior SegFormer / MiT-B4 (not current config) | 60,842,688 | 61,369,283 | 42.54 / 44.49 | 4.14 |
| HRNetV2-W40 / FCN | 45,521,216 | 45,884,219 | 32.81 / 35.24 | 2.75 |

The configured training batch 4 and validation batch 8 passed for every model, so neither was reduced. SegFormer has the least headroom; a tested batch-2 fallback used 21.73 GiB allocated / 23.27 GiB reserved. Its AMP scaler skipped the first two updates while reducing its scale from 65,536 to 16,384, then completed two finite-gradient updates. DeepLab retains `data.drop_last: true` because its ASPP pooling BatchNorm cannot train with a singleton batch.

The SegFormer measurements in this historical table are for MiT-B4; the active XL YAML now uses MiT-B3, whose memory and throughput were not measured here. These are short synthetic model/loss/optimizer tests, not a full epoch or stitched full-image evaluation. CUDA context/library allocations are additional to PyTorch's reported memory. Static-cache per-mask soft-clDice iteration overrides can exceed the tested 140 iterations; larger counts, changed geometry, or other GPU workloads can require a smaller batch. All four configs also passed the queue's dataset/split preflight (Pillow warned about two unusually large source images). Five focused XL/legacy-model regression tests passed. The full 269-test suite still reports 5 failures and 38 errors involving legacy config files/settings outside this group.

The queue refreshes saved-metric comparisons under `runs/<group>/comparison/` after each successful run and at queue end. Generate them manually with `venv/bin/python -m src.analysis.compare_experiments runs/<group>`. Reports include loss curves, test Dice/precision/recall, clDice, a per-image heatmap, and CSV/JSON summaries. They use configured primary checkpoints; `--checkpoint <filename>` overrides this. See [comparison usage](../README.md#comparing-experiment-results) for aggregation and missing-data behavior.

## Encoder training comparison

`encoder-train/` contains six configs: the original U-Net++/ResNet50 and SegFormer/MiT-B3 configs, plus two variants of each. The `-encoder-zero-lr.yaml` variants set the encoder learning rate and scheduler floor to zero, preventing optimizer updates to encoder weights (including AdamW weight decay). Gradients are still computed, and encoder training-mode behavior remains active: U-Net++ BatchNorm running statistics still update. This is a zero-learning-rate comparison, not a fully frozen evaluation-mode encoder.

The `-encoder-same-lr.yaml` variants give the encoder the decoder's initial learning rate and minimum learning rate. Both groups use the same ReduceLROnPlateau scheduler, so their rates remain equal through reductions and at the floor. Each variant preserves all other settings from its corresponding original config.

```bash
venv/bin/python -m src.run_experiments encoder-train --validate-only
venv/bin/python -m src.run_experiments encoder-train
```

Results are written under `runs/encoder-train/`.

## All-model evaluation

`all-model-eval/` contains:

| Folder | Config filenames |
| --- | --- |
| `segformer/` | `segformer-b0.yaml`, `segformer-b1.yaml`, `segformer-b2.yaml`, `segformer-b3.yaml` |
| `deeplabV3+/` | `deeplabv3plus-resnet18.yaml`, `deeplabv3plus-resnet34.yaml`, `deeplabv3plus-resnet50.yaml`, `deeplabv3plus-resnet101.yaml` |
| `unet++/` | `unetplusplus-resnet18.yaml`, `unetplusplus-resnet34.yaml`, `unetplusplus-resnet50.yaml`, `unetplusplus-resnet101.yaml` |
| `hrnet/` | `hrnetv2-w18-fcn.yaml`, `hrnetv2-w32-fcn.yaml`, `hrnetv2-w40-fcn.yaml`, `hrnetv2-w48-fcn.yaml` |

These independent configs were initialized from `multiclass-config-segformer.yaml` outside their preserved model sections. All train for 30 epochs per fold with early stopping disabled. Equal epoch counts do not imply equal wall-clock time; test evaluation still uses the validation-selected primary checkpoint. DeepLabV3+ additionally enables `data.drop_last: true` to avoid singleton training batches in ASPP BatchNorm. The shared settings include inoculum spreading and repetition, loader settings, and balanced validation weights. Spreading supports `drop_last`: it packs full batches and omits at most one incomplete batch. All use ImageNet encoders and three-class logits. SegFormer uses the generic factory name with the specified MiT encoder and no refinement; HRNet uses FCN, not OCR.

```bash
venv/bin/python -m src.run_experiments all-model-eval --validate-only
venv/bin/python -m src.run_experiments all-model-eval
venv/bin/python -m src.analysis.compare_experiments runs/all-model-eval
```

Runs mirror the subfolders under `runs/all-model-eval/`. Each model folder gets the standard `comparison/` plots and summaries. The root `comparison/summary.csv` lists every config and its latest successful current-hash result, with failed/invalid entries and diagnostics retained. Root plots provide metric heatmaps, horizontal score comparisons, per-image distributions, and training-time versus score; they paginate above 24 models. See [nested comparison details](../README.md#nested-model-comparisons) for report fields, rerun selection, missing metrics, and output names. No full training run is required to generate reports from saved results.

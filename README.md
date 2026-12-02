# Fungi Segmentation

Modular PyTorch pipeline for patch-based semantic segmentation of fungal networks in RGB microscopy or macroscopy images. It supports binary segmentation of one target at a time and multiclass segmentation of loci plus inoculum.

The [methodology report](methodology.md) describes the shared paper protocol, both patching descriptions, CSV and CSV k-fold splits, the four selected models, and strain/medium holdout evaluation.

For standalone CPU or CUDA inference with the trained HRNetV2-W48, copy the local `simple_inference/` folder including its exported model. See the [standalone inference guide](simple_inference/README.md).

## Quick start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.train --config multiclass-config-segformer.yaml
```

HRNet support uses MMSegmentation 1.2.2 with `mmcv-lite`. The adapter selectively loads the upstream HRNet, FCNHead, and OCRHead modules because MMSegmentation's eager all-model import otherwise requests compiled `mmcv.ops` extensions used only by unrelated architectures. No compiled MMCV installation is required for these HRNet paths.

The checked-in root training configurations are independent multiclass experiments:

- `multiclass-config.yaml`: three classes—background, loci, and inoculum—with U-Net++/ResNet50.
- `multiclass-config-HRNet.yaml`: multiclass segmentation with an ImageNet-pretrained HRNetV2-W32 backbone and plain FCN segmentation head.
- `multiclass-config-deeplabV3+.yaml`: multiclass segmentation with DeepLabV3+/ResNet50 and ImageNet encoder weights.
- `multiclass-config-segformer.yaml`: multiclass segmentation with a SegFormer MiT-B3 model and optional full-resolution refinement support.
- `multiclassHRNetOCR.yaml`: HRNetV2-W40 with an OCR head; initialized from the SegFormer experiment with only its model section changed.

The active multiclass SegFormer workflow has an [audit report](bug_reportv2.md) covering training, evaluation, and the root model variants.
The [expanded Astra audit](bug_reportv2astra.md) also covers leave-one-out and TracIn analysis, with confirmed reproductions and baseline test limitations.

## Sequential experiment queues


The queue dispatches `split.mode: leave_one_group_out` configs to `src.leave_one_out` automatically, with holdout-specific preflight and completion checks. Use the local `experiments/hrnet-leave-one-out/` group to run medium then strain sequentially:

```bash
venv/bin/python -m src.run_experiments hrnet-leave-one-out --skip-comparison --validate-only
venv/bin/python -m src.run_experiments hrnet-leave-one-out --skip-comparison
```

`--skip-comparison` suppresses queue comparisons both after each success and at queue end. Each leave-one-out run still produces its own outer-group evaluation reports. A completed holdout run is checked using its manifest, completed stages, refit checkpoints, and held-out image metrics instead of `cv_summary.json`. Failed queue attempts restart in fresh directories; manual stage resume remains available through `src.leave_one_out --resume-run`. The dedicated CLI also accepts `--run-dir` for a new exact destination, mutually exclusive with `--resume-run`.

The HRNet holdout recipes enable `loss.soft_skeleton_checkpointing` to reduce soft-clDice activation memory through recomputation, preserving the loss and batch size. Per-crop iteration counts can exceed the base iteration count, so successful dataset preflight does not guarantee that every training batch fits GPU memory.

Put training `.yaml` or `.yml` files in `experiments/<group>/`. Configs are discovered recursively in group-relative path order; flat, nested, and mixed layouts are supported. Use prefixes such as `01_`, `02_` to choose the order. Directory/file symlinks are ignored; `batches` and `comparison` are reserved subgroup names. All relative data paths are resolved from the repository root, even though the configs live in subfolders.

```bash
# Check every config and its dataset before leaving
venv/bin/python -m src.run_experiments vacation --validate-only

# Validate again, then train sequentially
venv/bin/python -m src.run_experiments experiments/vacation

# Optional per-config deadline; no time limit by default
venv/bin/python -m src.run_experiments vacation --timeout-hours 12
```

Preflight uses the same config normalization, data discovery, split construction, FIVES checks, and Soft-clDice iteration metadata checks as training. It reports errors and warnings for every config; invalid configs are reported and skipped while valid configs continue. Validation-only exits nonzero if any config is invalid. It does not load models, download pretrained weights, build training caches, or execute training steps. Model, dependency, GPU-memory, and later execution errors can therefore still occur. Execution uses snapshots taken during that launch's preflight; editing the source YAML afterwards does not change queued jobs.

Each config runs in a fresh Python process. Runtime failures and timeouts are recorded and the next config starts after process-group cleanup. Ctrl+C or SIGTERM stops the queue and active workers instead. POSIX process groups and file locks are required (Linux is supported). One runner at a time may operate on a group.

Results are stored as:

```text
runs/<group>/
├── queue_state.json
├── batches/<launch-id>/
│   ├── configs/<subfolder>/     # original YAML snapshots, preserving relative paths
│   ├── preflight.json           # per-config errors and warnings
│   └── summary.json             # training statuses, durations, exit codes, run paths
└── <subfolder>/<config-stem>_<timestamp>_<unique-id>/
    ├── console.log              # complete subprocess stdout/stderr
    ├── config.yaml              # effective saved training config
    ├── outputs/<project>/       # auxiliary summary, isolated per attempt
    └── ...                     # normal fold/checkpoint/evaluation artifacts
```

For flat groups, `<subfolder>/` is omitted. Nested runs mirror each config’s containing directory. Each containing directory receives `comparison/`; the group root receives the overall `comparison/`. Mixed groups put the direct-root run comparison in `comparison/direct/`.

During execution, stdout/stderr is written to the live log path printed by the runner under `batches/<launch-id>/`; follow it with `tail -f`. After that config finishes, its log moves to its run's `console.log`. Validation-only launches write snapshots and `preflight.json` without creating training runs. Normal launches record invalid configs alongside attempted jobs in batch summaries and queue state. The runner overrides `paths.runs_dir` and `paths.outputs_dir` for batch jobs without editing source configs.

Launching the same group again skips a config only when its group-relative path and normalized effective-config hash match a recorded success with `cv_summary.json`, a complete `run_state.json`, and usable evaluations for every enabled test checkpoint when the CSV split requires them. Comments, formatting, and overridden output paths do not affect this hash. Failed, timed-out, interrupted, changed, or missing-result jobs start fresh and retain their previous attempts. `--force` reruns successes too; use it after code or dataset changes because those are not hashed. Automatic fold-level resume is not part of the queue; the existing manual `src.train --resume-run` workflow remains available.

For an unattended launch that survives terminal closure, from the repository root:

```bash
mkdir -p runs/vacation
nohup venv/bin/python -u -m src.run_experiments vacation \
  > runs/vacation/launcher.log 2>&1 < /dev/null &
```

The machine must remain powered on and awake. A reboot or forcibly killed launcher requires a new launch; after a forced kill, check for surviving training processes before restarting. Exit codes are `0` for success/skips, `1` for invalid configs, job failures/timeouts, or reporting errors after continuing the queue, `2` for invalid validation-only results or invocation/orchestration errors, and `130` for interruption. Low-level failures such as an unwritable state/log destination stop orchestration rather than launch untracked jobs.

Training also accepts `--run-dir <new-directory>` to assign an exact, not-yet-existing run directory and place auxiliary outputs inside it. It cannot be combined with `--resume-run`. Without this option, standalone training keeps its existing output layout.

## Comparing experiment results

Generate a comparison from existing results without running inference:

```bash
venv/bin/python -m src.analysis.compare_experiments runs/background_patch_sweep
```

The default output is `<group>/comparison/`: `loss_curves.png` overlays train/validation loss for all experiments; `loci_scores.png` and `inoculum_scores.png` show test Dice, precision, and recall; `cldice.png` shows topology scores; and `per_image_heatmap.png` compares individual images. Score figures show fold-mean diamonds and faint image points on 0–1 scales. `summary.csv` provides exact scores, checkpoint epochs, image/fold counts, and recorded training/validation durations; `report.json` records provenance and warnings. Binary groups produce only their target's score figure and the corresponding binary heatmap.

When a run configures `validation.full_image.composite_metrics.balanced`, evaluations save a `balanced` column for every image and the mean row in `test_metrics.csv`, and `mean_balanced` in `summary.json` and checkpoint comparisons. All configured full-image composites use the same weights and hard-mask component semantics as validation. Binary threshold tables also include the configured composites. Images contribute equally within an evaluation; folds contribute equally to cross-fold means, standard deviations, and counts. No balanced recipe is invented for configurations without one.

`balanced_ranking.png` ranks models by descending test balanced score, with numeric labels and deterministic ties, in both containing-folder and overall comparisons. Overall charts use model-family colors; pages contain at most 24 models. Balanced also appears in overall metric/score panels and image distributions, and in per-image heatmaps. Report JSON records each run's composite definitions and warns when definitions differ.

To enrich historical evaluations from their saved component scores and regenerate comparisons without inference:

```bash
venv/bin/python -m src.analysis.compare_experiments runs/all-model-eval --backfill-composites
```

Backfilling uses each run's saved `config.yaml`, including historical attempts, and updates evaluation CSV/JSON, referencing checkpoint comparisons, existing cross-fold summaries, and embedded test summaries in that run's `cv_summary.json`. It preserves unrelated fields and validates a whole run before publishing atomic per-file replacements. Missing/non-finite components produce named errors and a nonzero exit code; other runs can still be processed and reported. Rerunning is safe, including after an interrupted multi-file update. Existing masks, overlays, checkpoints, training histories, and queue status are preserved. Individual historical evaluation PNGs are not regenerated; the comparison charts are. Future multiclass evaluation PNGs include balanced when configured.

Each run uses its saved configuration's primary checkpoint. Override with `--checkpoint best_val_loss.pt`, or select a destination with `--output-dir <path>`. Within each containing directory, completed immediate-child runs with usable evaluation artifacts contribute; repeated successful attempts remain separate. Nested groups additionally produce an overall report with one latest successful result per current config path/hash. Missing evaluations are warned about and skipped. Mixed segmentation modes or binary targets must be compared separately. Mismatched test-image membership is warned about; means retain each run's evaluated images and missing heatmap cells are gray. Multiple folds contribute equally to summary scores, while image points average that image's available folds. Loss curves average available folds per epoch, retaining missing intervals. Loss magnitudes reflect each experiment's own loss definition and patch mix.

`src.run_experiments` automatically refreshes the report after each successful run and at queue end, including launches that skip completed runs. Plot failures are recorded without stopping the queue or changing training status, but make the launcher’s final exit code nonzero. Validation-only launches do not generate reports.

### Nested model comparisons

`experiments/all-model-eval/` contains 16 independent experiments in `segformer`, `deeplabV3+`, `unet++`, and `hrnet` subfolders: SegFormer MiT-B0/B1/B2/B3; DeepLabV3+ and U-Net++ with ResNet18/34/50/101; and HRNetV2-W18/W32/W40/W48 with FCN heads. All use ImageNet encoder initialization. Their settings were initialized from `multiclass-config-segformer.yaml` outside the preserved model sections, including inoculum spreading with repetition, loader settings, and balanced validation weights. Each config now trains for 30 epochs per fold with early stopping disabled. Equal epoch counts do not imply equal wall-clock time; test evaluation still uses the validation-selected primary checkpoint. DeepLab additionally enables `data.drop_last: true` to avoid singleton training batches in ASPP BatchNorm; this is supported with inoculum spreading. These configs remain independent YAMLs and may be tuned individually.

```bash
venv/bin/python -m src.run_experiments all-model-eval --validate-only
venv/bin/python -m src.run_experiments all-model-eval
venv/bin/python -m src.analysis.compare_experiments runs/all-model-eval
```

Each config uses its normal training/test-evaluation workflow. For example, `runs/all-model-eval/segformer/comparison/` compares the SegFormer runs using the existing plots. The manual command detects nested layouts automatically. `--output-dir` relocates the overall report; subgroup reports remain beside their runs.

The overall `runs/all-model-eval/comparison/summary.csv` includes every discovered config, its subgroup/model/backbone, current hash, latest attempt status, selected run/hash, checkpoint/epochs, test scores and fold/image counts, recorded durations, and failure diagnostics. It selects the latest successful attempt matching the current config hash. An earlier matching success remains usable after a failed rerun, with the latest failure shown separately. Invalid configs and configs without matching usable results have blank scores. Changed settings never inherit older scores. During a queue, reports use launch snapshots; manual regeneration uses current source configs when available, otherwise the saved queue inventory. `report.json` preserves attempts, exclusions, warnings, per-image values, and reporting failures. CSV/JSON publication is atomic.

Overall plots include `balanced_ranking.png` when configured, plus `metric_heatmap.png` (annotated model × metric means), `score_panels.png` (horizontal loci Dice, inoculum Dice, loci clDice, and configured balanced comparisons), `image_distributions.png` (boxplots and individual image scores), and `training_time_scores.png` (recorded training time versus Dice/clDice). Pages contain at most 24 models, with numbered filename suffixes when needed. Score panels rank each metric across all models before pagination; labels include subgroup/config identity, colors identify subgroups, and scores use fixed 0–1 scales. Gray heatmap cells mean unavailable values. The time plot uses numbered points with a full model key; identical coordinates list all matching model numbers. Time excludes validation and is not an inference benchmark. Detailed loss curves stay within subgroup reports. Different segmentation tasks use separate overall plots; differing test-image memberships are reported. Groups with no usable results still get CSV/JSON reports, and obsolete report-owned plots are removed on regeneration.

## Data

The normal dataset layout is:

```text
data/
├── FIVES/
│   ├── Original/
│   └── Ground truth/
├── images/
├── loci_masks/
├── inoculum_masks/
├── join_masks/             # optional, sparse join-region annotations
└── image_splits.csv
```

Images and masks are matched by filename stem. For binary training, `segmentation.target` selects either `loci` or `inoculum`; only the corresponding mask directory is used. Multiclass training uses only complete, dimension-matched image, loci-mask, and inoculum-mask sets. Incomplete or mismatched required sets are excluded from training, qualitative evaluation, and test evaluation with named warnings. Multiclass masks are composed in memory as background `0`, loci `1`, and inoculum `2`; inoculum wins where source masks overlap. Optional join masks are matched by stem and do not make an image incomplete when absent. The B2 refinement experiment enables them with:

```yaml
join_masks:
  enabled: true
  masks_dir: data/join_masks
  merge_with_loci: true
```

With `merge_with_loci: true`, join pixels are added to loci before inoculum precedence is applied. Other multiclass configs can opt in with the same section. Dimension-mismatched optional masks are named in a warning and ignored for that image.

For an ablation run that must not use join annotations during training but must retain comparable join-only test metrics and overlays, use:

```yaml
join_masks:
  enabled: false
  masks_dir: data/join_masks
  merge_with_loci: false
  evaluation_enabled: true
```

In this mode, training discovery, patch filtering, targets, loss, validation, and ordinary test metrics use only the loci and inoculum masks. Test evaluation still loads optional join masks, reports `join_pixels`, `dice_join`, and `iou_join` against an evaluation-only join target, and draws the red join boundary. Use the same evaluation config with `--config multiclass-config.yaml` when evaluating both the join-trained and ablation checkpoints so their ordinary and join-only metrics use identical targets.

The split CSV must contain `filename,split` columns. It may include forward-looking rows for images or masks that are not available yet; those rows are validated, named in a warning, and ignored until a complete usable pair exists. Every currently usable pair must still be assigned to exactly one `train`, `validation`/`val`, or `test` split, and each split must contain at least one usable pair. Invalid labels, conflicting duplicate assignments, and usable pairs missing from the CSV remain errors.

Optional FIVES retinal-vessel data can be added to training with `data.use_fives: true`. FIVES files are matched by stem between `data/FIVES/Original/` and `data/FIVES/Ground truth/`; incomplete or dimension-mismatched data fails fast. FIVES never enters fungal source splits, validation, testing, inference, or qualitative evaluation. In multiclass training, vessel pixels are loci class `1` and all other pixels are background class `0`.

## Dataset pixel and patch statistics

Inspect multiclass mask balance without a checkpoint or training run:

```bash
venv/bin/python -m src.analysis.dataset_statistics \
  --config multiclass-config-segformer.yaml \
  --split-csv data/image_splits.csv
```

`--split-csv` defaults to the config's `split.csv_path`, falling back to `data/image_splits.csv`. Original CSV membership is used even for `csv_kfold`; FIVES is excluded. Standard discovery warnings and split validation apply, including requiring usable images in all three splits. Relative paths resolve from the working directory.

The command writes `whole_images.csv`, `all_patches.csv`, and `foreground_plus_background.csv` under `outputs/<project>/dataset_statistics/`; use `--output-dir` to choose another directory. Rerunning replaces these three reports. Each contains image rows, train/validation/test subtotal rows, and an overall row, distinguished by `row_type` and `split`.

`raw_*_pixels` columns partition the original thresholded masks into `background_only`, `inoculum_only`, `loci_only`, and `loci_and_inoculum` (same-pixel overlap). Separate `effective_*_pixels` columns count background, loci, and inoculum after configured join merging and inoculum precedence. Patch types use effective classes: a `loci_and_inoculum` patch contains both foreground classes, possibly at different pixels. All foreground patch types may also contain background.

Patch reports use the configured patch size with a non-overlapping grid, including partial edge patches and excluding padding. Therefore whole-image and all-patch reports have identical pixel counts. The filtered report retains positive-foreground patches meeting `min_foreground_pixels`, plus a per-image background quota from `patching.train.background_only.percentage_of_background`. The quota uses the background-only candidate count and is rounded up, at least one when background candidates exist, and capped by availability. Nonempty patches below the minimum are discarded. Sampling uses `train.seed`, source filename, and fixed epoch 1.

This comparison applies filtering and background retention to all three splits, regardless of training enable flags. It ignores configured stride, overlap, random offsets, scaled context, and augmentation; it does not reproduce actual randomized training or validation/test sampling. See [PATCHING_DESCRIPTION.md](PATCHING_DESCRIPTION.md#dataset-statistics-patching).

Patch CSVs include candidate/retained counts, discarded low-foreground/background counts, and patch-type counts. `image_count` counts discovered images; `contributing_image_count` counts images with retained pixels. Columns ending in `_pixels_percent` divide by `counted_pixels`; `_patches_percent` divide by `retained_patches`. Percentages range from 0 to 100, use summed counts for subtotals, and are blank for zero denominators. Resolved thresholds, patch size, background percentage, seed, join policy, and split CSV path accompany the rows.

## Training and splits

```bash
python -m src.train --config multiclass-config-segformer.yaml
python -m src.train --config multiclass-config.yaml
python -m src.train --config multiclass-config-HRNet.yaml
python -m src.train --config 'multiclass-config-deeplabV3+.yaml'
python -m src.train --config multiclass-config-segformer.yaml
python -m src.train --config multiclass-config-1080.yaml
python -m src.train --config multiclass-segformer-mit-b1-refinement-config.yaml
python -m src.train --config multiclass-segformer-mit-b2-refinement-config.yaml
python -m src.train --config multiclass-segformer-config.yaml
python -m src.train --config multiclass-segformer-mit-b3-geometry-config.yaml
python -m src.train --config config_segformer_mit_b3.yaml
```

Resume an interrupted cross-validation run at the beginning of its first unfinished fold with:

```bash
python -m src.train --resume-run runs/<run-directory>
```

`--config` and `--resume-run` are mutually exclusive. Resume always reloads the run's saved `config.yaml`, verifies the recomputed split manifest exactly, preserves completed folds and the append-only log, removes partial artifacts for the first unfinished and later folds, and restarts that fold at epoch 1 with a fresh model/optimizer/scheduler. `run_state.json` is the completion source for new runs; legacy runs infer the contiguous completed prefix from `fold_metrics.csv`. Resume events and removed paths are recorded in `resume_history.json`.

Training:

1. discovers image/mask sets;
2. groups all patches by their original source image;
3. applies the configured split strategy;
4. builds larger static training regions once, then regenerates final-crop records each epoch;
5. trains and validates the configured model, loss, optimizer, and scheduler;
6. saves checkpoints and metrics; and
7. runs CSV test evaluation and qualitative checkpoint comparison when enabled.

`train.seed` makes patch plans and Albumentations reproducible, with a stable fold-specific seed so an unfinished fold can restart without replaying earlier folds. Each DataLoader worker receives a distinct deterministic augmentation stream. `data.num_workers`, `persistent_workers`, and `prefetch_factor` apply to one training DataLoader worker pool even when tqdm is enabled. With `data.train_patch_cache.enabled: true` (the default), the run decodes the union of fungal sources used for training across all folds once and writes unaugmented uint8 RGB and mask regions to a temporary run-level NumPy memmap. Each static region has side length `patch_size + overlap` (768 for a 512 patch and 256 overlap). Every epoch selects an independent deterministic `patch_size x patch_size` crop inside each interior region, while leading and trailing edge anchors remain fixed. Workers read only those final crops before augmentation, normalization, geometry weighting, and iteration metadata. The cache is deleted after training; FIVES remains on its direct path. With `validation.full_image.patch_cache.enabled: true`, each fold separately caches its selected deterministic validation grid as model-sized uint8 RGB/target patches. That cache is reused across epochs and removed when the fold finishes; configurations without the explicit key retain direct full-image loading.

Supported split modes are `csv`, `csv_kfold`, and `kfold`. The default is `csv`. `csv_kfold` keeps the CSV `test` sources fixed and creates seeded grouped folds from the combined CSV `train` and `validation` sources; every pooled source appears in validation exactly once, so fold sizes can differ by one when the pool is not divisible by `cv.n_splits`. Plain `kfold` uses every discovered source in grouped folds and has no held-out test split. The obsolete `train_val` mode has been removed; use a CSV to assign explicit memberships.

All operational settings are in YAML. Read the selected configuration for its patch geometry, foreground filtering, augmentation probabilities, batch size, training duration, loss weights, optimizer rates, scheduler settings, and enabled post-training workflows. These experiment values are intentionally not duplicated in the documentation.

`data.drop_last: true` discards an incomplete final training batch. The DeepLabV3+ config at `experiments/model_comparison_big/multiclass-config-deeplabV3+.yaml` enables it because the ASPP global-pooling branch uses BatchNorm and cannot train on a singleton batch. The `all-model-eval/` DeepLab configs also enable it, including when inoculum spreading is active. Validation and inference batches are unaffected.

Detailed patch behavior is documented in [PATCHING_DESCRIPTION.md](PATCHING_DESCRIPTION.md).

Scaled-context training can enable `patching.train.scaled_context.containment_filter` to remove a smaller scaled crop when a larger retained crop covers at least the configured fraction of its source area. `threshold` controls that fraction, and `preserve_normal_patches: true` protects scale-1 patches so high-resolution supervision is retained. Filtering is per source image and does not affect validation or inference unless separately enabled in their phase settings. `src.patching.explain` reports how many patches this filter removes. Static training caching and training scaled context are mutually exclusive because a fixed `patch_size + overlap` region cannot provide arbitrary source-scale context; configuration loading rejects the combination.

`data.spread_inoculum` optionally balances inoculum-containing training crops across batches in multiclass mode, independently of model architecture:

```yaml
data:
  spread_inoculum:
    enabled: true
    allow_repetition: true
```

Both switches default to `false`; the SegFormer root example enables both. Inoculum-only and mixed loci/inoculum crops qualify whenever their final crop contains any inoculum pixel. With `data.drop_last: false`, every retained patch is used, with inoculum distributed evenly; batches can contain more than one qualifying patch. Without repetition, scarce inoculum covers only some batches. With `allow_repetition: true`, only inoculum patches repeat and the epoch grows as needed so every batch, including partial batches, receives inoculum. Repeated crops get fresh augmentations. If an epoch has no inoculum crops, a named fold/epoch warning reports ordinary batching without the guarantee.

Spreading supports `data.drop_last: true`: the sampler packs full batches and omits at most one incomplete batch after planning inoculum repetitions. Only full batches are emitted; repetition still guarantees inoculum in every emitted batch when available. Without repetition, scarce inoculum can cover only some emitted batches. Crops in the omitted batch are not used that epoch, and a pool smaller than one full batch can yield an empty loader. Repetition with batch size one and mixed inoculum/non-inoculum crops is rejected because both coverage and retention cannot be satisfied. Binary mode is unsupported. Sampling is deterministic by seed, fold, and epoch, works with cached or uncached crops, and treats optional FIVES patches as non-inoculum. Epoch logs report unique inoculum/other pool counts, emitted repetitions, emitted batch and coverage counts, and `dropped_patches` (sample entries omitted from the incomplete batch). Validation, test evaluation, and inference are unchanged.

To preserve inoculum in actual model inputs, enabled spreading retries augmentations that erase all inoculum, up to three attempts. If necessary, it falls back to deterministic resizing and configured normalization without random geometry. Fallback masks use class-occupancy max pooling to preserve tiny regions, with inoculum taking precedence over loci. This protection applies to all inoculum-containing training crops, including when repetition is disabled.

`patching.train.background_only` optionally retains strictly zero-foreground final training crops. Foreground counting and filtering occur after the epoch crop is selected from its static region; foreground elsewhere in the larger region does not qualify the final crop. With `enabled: true`, `percentage_of_background` is calculated independently for each image from its background-only candidate count and rounded up. Every image with an available background candidate retains at least one such patch even when the calculated quota is zero, and the result is capped by availability. Checked-in experiment YAMLs enable the feature but keep their percentage independently tunable; read the selected YAML for its active value. Selection is deterministic for the configured seed and epoch; validation, test evaluation, and inference are unchanged.

The background quota is `min(B, max(1, ceil(B * percentage_of_background / 100)))`, where `B` is the image's background-only candidate count; it is zero when there are no candidates. Thus 10% of four background candidates selects one. The old `percentage_of_foreground` key must be renamed, with the percentage chosen for this new denominator. Dataset-statistics CSV metadata now uses `background_percentage_of_background`. The binary target-specific patch explainer reports the configured percentage and total/per-source available and selected background counts.

Models that expose an encoder can configure separate `optimizer.encoder_lr` and `optimizer.decoder_lr` values to fine-tune the pretrained encoder independently from the decoder and segmentation head. Maintained multiclass experiments use this setup. A mapping-valued `scheduler.min_lr` supplies matching `encoder` and `decoder` floors. The decoder group includes every trainable non-encoder component, such as shallow refinement branches and the segmentation head; exact rates, floors, and scheduler parameters belong in the selected YAML. Other configs can continue using scalar `optimizer.lr` and `scheduler.min_lr`.

The SegFormer refinement stage retains the standard multiscale decoder at quarter resolution and replaces its final direct upsampling head with two lightweight convolutional fusion stages. A shallow input branch supplies half- and full-resolution features so the final logits can retain local morphology and connectivity cues. It can be enabled for the MiT-B3 experiment with `model.refinement.enabled`; its channel widths are configured in that optional subsection. The legacy MiT-B1/B2 refinement model names and flat channel keys remain supported.

Training uses stitched full-image validation only. `validation.start_epoch` sets the first validation epoch; earlier epochs are training-only and do not update validation-selected checkpoints or metric-based schedulers. Legacy `validation.fast` mappings are accepted and discarded when old configurations are loaded.

`validation.full_image` reconstructs each selected source with a fixed stride of `patching.patch_size // 2` and runs image patches in groups of `batch_size`. Every overlap patch is inferred exactly once and all probabilities are stitched. `val_loss` reuses logits from that same forward pass but selects only the strict disjoint starts `0, patch_size, 2 * patch_size, ...` on each axis while a full patch fits; a source no larger than one patch contributes one padded loss patch. Final right/bottom edge patches that overlap the disjoint grid remain part of stitching but not loss. No foreground threshold or `min_foreground_pixels` filter is applied, so background-only disjoint patches remain in `val_loss`. Loss aggregation is weighted by the number of selected loss patches in each inference batch. `validation.full_image.loss.patch_selection` records this `non_overlapping` policy. `selection: smallest_area` with positive `max_images` selects a deterministic area-sorted source subset (ties use source ID); `selection: all` uses every validation source. When the patch cache is enabled, all selected RGB grid patches are cached, but target patches and adaptive loss metadata are stored only for the disjoint loss subset. Training requires `enabled: true` and `interval_epochs: 1` so checkpoint and scheduler monitors are available on every validation epoch.

Validation reports stitched Dice, IoU, and fast Zhang hard-clDice alongside patch-based `val_loss`. The immutable target skeleton is cached per source for the fold, while each stitched prediction is skeletonized once per validation epoch and reused by every hard-clDice-based monitor. For multiclass validation, `val_dice_per_image` is the arithmetic mean of stitched loci and inoculum Dice. Named formulas under `validation.full_image.composite_metrics` expose each metric and its weights; checkpoint and scheduler `monitor` fields reference the resulting `val_<name>`. Adaptive multiclass training and validation use the same loss object, patch-type weights, and per-sample reduction: CE and focal apply where their configured weights are nonzero, class Dice applies where that target class is present, and loci soft-clDice applies to loci-bearing targets. Zero-weight terms are skipped before computation. The validation foreground-only soft-clDice mask therefore does not change this adaptive formula. Patch sampling, augmentation, model train/eval mode, and cached iteration counts can differ between phases, so the reported values need not match.

Top-level `early_stopping` independently controls when each fold finishes:

```yaml
early_stopping:
  enabled: true
  monitor: balanced
  mode: max
  patience: 8
  min_delta: 0.001
  start_epoch: 8
```

`monitor: balanced` resolves to the full-image validation metric `val_balanced`; an explicit `val_` name is also accepted. `mode` supports `max` and `min`. Epochs are numbered from 1. The first validation observation at or after `start_epoch` establishes the baseline; earlier scores do not count. Each subsequent validation epoch must improve the tracked best by strictly more than `min_delta` to reset patience. After `patience` consecutive observations without such an improvement, the fold finishes normally, including test evaluation and continuation to the next fold. Epochs without validation do not count. With the example above and validation every epoch, the earliest stop is epoch 16. The scheduler continues using its own monitor, and checkpointing saves any strictly better balanced score even if its improvement is smaller than `min_delta`. The final epoch's metrics and configured checkpoints are saved before stopping. Fold `metrics.json` records the early-stopping baseline, best epoch, counter, and stopping epoch. Configs without this section default to disabled; unfinished folds resumed from epoch 1 also restart early-stopping state.

Checkpoint creation is controlled by `checkpointing.selections`: each named entry has `enabled`, `filename`, `monitor`, and `mode`, and `checkpointing.primary` identifies the selection used for fold-level summaries and interval-best files. The root multiclass configs use `val_loss` with mode `min` for `ReduceLROnPlateau`, while their primary checkpoint is `best_balanced.pt`, selected by maximum `val_balanced` from stitched full-image validation. Balanced combines the configured loci Dice, inoculum Dice, and loci hard-clDice weights without cross-entropy. Read each YAML for enabled last, interval, and explicit-epoch checkpoints. Other experiment YAMLs retain their own selections. `checkpointing.save_last` and `checkpointing.interval` replace their legacy `train.*` counterparts, which remain load-compatible. Multiclass loss-component logging reuses tensors from the actual loss calculation. The adaptive patch loss reports raw CE, focal, and loci Tversky, their weighted contributions, weighted loci Dice, weighted inoculum Dice, and weighted loci soft-clDice, plus the fraction of each target patch type in detailed run metrics. Only the six weighted contributions sum to the reported loss. `train.compute_hard_cldice_metrics: false` disables expensive per-training-batch CPU skeleton diagnostics without disabling validation hard-clDice. Checked-in `ReduceLROnPlateau` schedulers use their experiment-specific configured validation monitor, use an absolute improvement threshold of `0.001`, and remain idle before `validation.start_epoch`. No validation-selected checkpoint exists until the first validation pass completes.

CSV test evaluation is stitched with a fixed 50% overlap: its stride is always `patching.patch_size // 2`, regardless of the configured `patching.stride` or `patching.overlap`. Validation uses the same fixed geometry; training, ordinary inference, and recursive inference retain their configured stride.

### Soft-skeleton gradient checkpointing

All Soft-clDice loss families accept:

```yaml
loss:
  soft_skeleton_checkpointing:
    enabled: false
    iterations_per_checkpoint: 10
```

When enabled, non-reentrant PyTorch checkpointing recomputes groups of erosion and
skeleton-update iterations during backward to reduce retained activations. The
chunk size must be a positive integer and `enabled` must be boolean. This preserves
float32 skeleton computation, iteration budgets (including per-sample counts),
loss weights, gradients, batch size and patch geometry. Target masks and execution
without gradients use ordinary skeletonization. Disabled settings preserve existing
experiment queue identities; enabled settings are persisted and change the identity.
Checkpointing with chunk size 10 is enabled in the all-model-eval DeepLabV3+ ResNet101,
HRNet W40, SegFormer B2, and U-Net++ ResNet50/101 recipes.

Compare checkpoint chunks using the exact model and recipe in the supplied YAML:

```bash
venv/bin/python -m src.analysis.model_complexity \
  --config multiclass-config-segformer.yaml \
  --soft-skeleton-checkpoint-sweep 10 20 30 \
  --device cuda \
  --output-dir outputs/soft_skeleton_checkpoint_sweep
```

This CUDA-only mode includes a disabled baseline and one complete first-split training
epoch for each requested positive chunk size. Every variant uses a fresh process,
identical initialization/data seeds, and the shared CPU patch cache when configured.
Only checkpointing settings vary; batch size, augmentations, inoculum spreading,
optimizer, precision, and iteration policy come from the YAML. Architecture, patch,
and batch overrides and `--training-vram` cannot be combined with this mode.

Incremental `soft_skeleton_checkpoint_sweep.{csv,json,md}` reports record synchronized
epoch time, allocated/reserved CUDA peaks, completion counts, full-epoch throughput,
loss metrics, encountered iteration histograms, effective settings, source membership
fingerprint and device/software details. Setup, profiling, validation, test evaluation
and checkpoint saving are excluded. OOM/error variants retain available partial
measurements and the next variant still runs. Incomplete epochs have no throughput
or baseline comparisons; ratios require a completed baseline and variant. A successful
first epoch measures feasibility but does not guarantee later epochs fit GPU memory.

### Soft-clDice iteration analysis

With static caching and a Soft-clDice loss, `loss.static_patch_iterations.enabled: true` computes target iteration bounds using only background inside the mask, matching the unchanged production erosion boundary. Training recomputes the count for each selected crop and again from its final target after augmentation/resizing. Static-region counts remain diagnostics, not bounds on crops. Cached validation computes counts for strict disjoint loss patches and recomputes them if validation resizes the target; overlap-only patches need no loss metadata. Multiclass paths use effective loci after optional join merging and inoculum precedence. `margin_iterations` is added and the result rounded upward to `round_up_to`. Empty and entirely foreground targets require zero additional target erosions and receive the rounded margin: the unchanged skeletonizer produces an empty skeleton for an entirely foreground mask. This is a crisp-target bound, not a guarantee that a soft prediction has converged. A configured `iterations_csv` retains precedence; `loss.iterations` remains the fallback when automatic metadata is unavailable.

AST-02 correction: old CSV counts should be regenerated if they are intended to use the corrected border calculation. Even regenerated full-image CSV values are explicit overrides, not guarantees for cropped or augmented targets. Use automatic final-target counts for that behavior. Existing checkpoints and datasets are not rewritten. TracIn uses the corrected per-patch bound and versions its completion signature; use a fresh analysis directory or `--force` on the whole run to recompute older influence results.

The existing CSV workflow remains available as an explicit per-image override. To build it, first build the exact crisp-mask table from
all top-level loci masks:

```bash
python -m src.build_soft_cldice_iteration_map \
  --mask-dir data/loci_masks \
  --output-csv data/loci_soft_cldice_required_iterations.csv
```

Then add an absolute safety margin for thicker or otherwise imperfect model
predictions:

```bash
python -m src.add_soft_cldice_iteration_margin \
  --input-csv data/loci_soft_cldice_required_iterations.csv \
  --output-csv data/loci_soft_cldice_training_iterations.csv \
  --margin-iterations 10 \
  --round-up-to 10
```

The first CSV contains one row per mask with
`mask_filename,mask_stem,width,height,foreground_pixels,required_iterations`.
The second preserves those columns and adds `margin_iterations`,
`round_up_to`, and `training_iterations`. After adding the margin and
applying the optional minimum, values are rounded upward to multiples of
`--round-up-to` (default `10`) so mixed batches contain fewer distinct
skeletonization groups. An optional `--maximum-iterations` cap is applied
last and can therefore produce a capped value outside the bucket multiples.
The exact count is the last useful four-neighbour erosion for the crisp
full-resolution ground truth; margining and bucketing remain separate from
mask scanning so they can be changed cheaply.

A configured table overrides automatic final-target values:

```yaml
loss:
  iterations: 30
  iterations_csv: data/loci_soft_cldice_training_iterations.csv
```

When `iterations_csv` is set, training requires a valid row for every
discovered fungal target/loci mask and propagates its `training_iterations`
to all patches from that source. Within a mixed batch, samples are grouped by
iteration count and skeletonized separately, so only the corresponding groups
pay for high counts. The fixed `loss.iterations` remains the fallback for optional FIVES patches, cache-disabled training, or disabled automatic calculation. With static caching enabled, leave `iterations_csv: null` to use automatic final-target counts. These CSVs are dataset-derived local metadata and should follow the
same privacy/versioning policy as the masks from which they were computed.

For a more detailed convergence, timing, and visual analysis:

To choose the differentiable soft-clDice erosion count from all loci masks:

```bash
python -m src.analyze_soft_skeleton_iterations \
  --mask-dir data/loci_masks \
  --min-iterations 30 \
  --max-iterations 150 \
  --iteration-step 10 \
  --visual-iterations 30,50,70,90,110,130,150 \
  --output-dir outputs/soft-skeleton-iteration-analysis
```
To reproduce the selected thick-mask outlier analysis with full-resolution
binary artifacts:

```bash
python -m src.analyze_soft_skeleton_iterations \
  --mask-dir data/loci_masks \
  --mask-name "IN7 F MEA 48h x500 1.png" \
  --mask-name "IN7 F YNA 48h x500 3.png" \
  --mask-name "IN7 J SNA 48h x500 2.png" \
  --min-iterations 100 \
  --max-iterations 214 \
  --iteration-step 50 \
  --visual-iterations 100,150,200,214 \
  --save-full-resolution \
  --output-dir outputs/soft-skeleton-outlier-analysis
```

Repeated `--mask-name` values select exact top-level filenames and fail if any
are missing. With `--save-full-resolution`, each selected mask gets
`full_resolution/<stem>/ground_truth.png` plus one
`soft_skeleton_<iterations>.png` for every tested setting.


The analyzer applies the production soft skeletonizer to every readable
top-level mask at original resolution. It uses haloed tiles so the result is
identical to full-image execution through the configured maximum iteration
without requiring a full-resolution float tensor. CUDA is selected when
available; use `--device cpu` to override it.

`aggregate_iterations.csv` is the primary decision table. Select the smallest
iteration with an acceptable worst-image `minimum_capture_vs_max_iteration`
and measured kernel time. The default summary recommendation requires every
mask to capture at least 99.9% of its iteration-150 skeleton. Check
`summary.json.all_images_complete_at_max_tested` before accepting that
recommendation: `maximum_exact_required_iterations` uses the maximum
city-block foreground radius to state exactly when crisp target skeletons have
finished changing. If it exceeds 150, the sweep measures convergence toward 150
rather than a fully converged skeleton.

The exact bound describes the uncropped full masks. Training operates on
configured patches (and may rescale or augment them), so removing background
outside a crop can increase its required count. Full-image CSV values therefore
are not conservative bounds for every crop. Automatic cached training recomputes
from the actual transformed target; the CSV pipeline retains explicit source
counts and margins for users choosing that override.

`per_image_iterations.csv` identifies outlier masks, new skeleton pixels at
each tested step, residual eroded foreground, measured kernel time, and Dice
against the maximum tested iteration. Per-image contact sheets under
`visuals/` show the mask, Zhang reference, and selected soft skeletons.

The aggregate benchmark uses synchronized CUDA events (or `perf_counter` on
CPU) around only the production skeletonization recurrence, cumulatively
through each tested iteration over all masks. It excludes transfers, metric
reduction, Zhang skeletonization, output I/O, and autograd; actual training
forward/backward wall time will therefore be higher.

Zhang raw pixel overlap is not an iteration target because Zhang thinning and
the differentiable morphological skeleton can choose different centerline
pixels; the two-pixel tolerant F1 in `summary.json` and the contact sheets are
spatial sanity checks. Ordinary repeated binary erosion alone is insufficient
because it shows the shrinking mask, not the accumulated skeleton used by
soft-clDice.

### Hard-clDice CPU/CUDA benchmark

Use two dimension-matched binary masks to compare paper-reference hard-clDice skeletonization on CPU and CUDA:

```bash
python -m src.benchmark_cldice \
  --prediction-mask path/to/prediction.png \
  --target-mask path/to/target.png \
  --output-dir outputs/cldice-benchmark/sample \
  --skeletonizer paper \
  --repeats 1
```

Binary masks are thresholded at `127` by default. For class-index masks, use
`--foreground-value 1` to benchmark loci only. `--skeletonizer paper` is the
only supported selection: CPU uses `skimage.morphology.skeletonize(method="zhang")`,
while CUDA uses an equivalent PyTorch implementation only for benchmark
comparison. Explicit test evaluation and diagnostic hard-clDice workflows use the CPU
scikit-image implementation; epoch validation does not compute it. Each device is synchronized around the
measured skeletonization and clDice calculation; input transfer time is
reported separately. `summary.json` and `timings.csv` contain algorithms,
timings, speedup, clDice difference, skeleton Dice/IoU, differing-pixel counts,
and CUDA peak allocation. The output directory also contains CPU and GPU
skeleton PNGs and comparison overlays where white is shared, red is present
only in the first named skeleton, cyan only in the second, and black in neither.

Use a representative full-resolution pair: tiny masks can be slower on CUDA because launch overhead dominates. Avoid running the benchmark beside training when measuring speed, because both processes would contend for the GPU. The default single repeat is intentional because the current CPU implementation can take many minutes on large masks.

To benchmark hard-clDice on multiclass-style foreground patches, select a
seeded subset of foreground patches and process them in validation-sized
batches:

```bash
python -m src.benchmark_cldice_patches \
  --prediction-mask path/to/prediction.png \
  --target-mask path/to/target.png \
  --output-dir outputs/cldice-patch-benchmark/sample \
  --patch-size 512 \
  --stride 256 \
  --num-patches 50 \
  --batch-size 8 \
  --seed 42 \
  --repeats 1
```

Only patches containing foreground in the prediction or target are eligible.
The benchmark saves per-patch metrics plus contact sheets for the inputs,
CPU/GPU skeletons, and skeleton-overlap comparisons.

To inspect the four FIVES patches for one image without training:

```bash
python -m src.visualize_fives_patches --config multiclass-config-segformer.yaml
python -m src.visualize_fives_patches --config multiclass-config-segformer.yaml --image 60_D.png
```

The command writes a numbered source overlay and the four vessel-mask overlays under `outputs/<project>/fives_patch_visualization/`. See [FIVES_REMOVAL.md](FIVES_REMOVAL.md) if this optional training support should later be removed completely.

## Run outputs

Standalone runs are written to `runs/<project>_<timestamp>/`; experiment queues group runs under `runs/<group>/` as described above. Each training run includes:

- an effective `config.yaml` containing the training date and only settings relevant to the selected pipeline;
- `split_manifest.csv` and `.json`;
- `run_state.json`, optional `resume_history.json`, `cv_summary.json`, `fold_metrics.csv`, and `epoch_metrics.csv`; epoch rows include `train_duration_seconds` (epoch patch planning, loader lifecycle, and training) and `validation_duration_seconds` (cached/direct patch inference, stitching, and metrics, excluding cache construction and checkpoint writes);
- one `fold_<n>/` directory per split, containing the enabled config-specific `checkpointing.selections`, optional `last.pt`, interval-best checkpoints, and immutable `epoch_NNN.pt` files selected by `checkpointing.explicit_epochs`, together with metric history, `patch_distribution.json` (including FIVES, training-cache, validation-cache, adaptive-iteration, and validation-source diagnostics), TensorBoard logs, and checkpoint manifests; fold `metrics.csv`/`metrics.json` are refreshed after every completed epoch and use a concise presentation order: epoch and learning rates; train loss and its terms; validation loss and its terms; `val_balanced` (when configured); stitched Dice/IoU; per-class precision/recall; clDice/join scores; patch fractions; and train/validation durations; and
- `test-evaluation/` when a CSV-backed test split is evaluated. Checkpoint selections that resolve to the same epoch share one inference under `fold_<n>/epoch_<epoch>/` (or `epoch_<epoch>/` for one fold). Root `checkpoint_comparison.csv` directly compares every fold/checkpoint pair, while `monitor_comparison_summary.csv` reports each monitor’s cross-fold means, population standard deviations, and contributing-fold counts. Per-fold `checkpoint_comparison.csv` files are also written. The existing root `fold_metrics.csv`, `summary.csv`, and `summary.json` remain the cross-fold summary for the configured primary checkpoint.
- `val-train-set-evaluation/` when train/validation evaluation is run manually; it contains `val_train_set_metrics.csv`, `summary.json`, and split-specific overlays under `overlays/train/` and `overlays/validation/`.

Binary and multiclass runs use different metric fields. Binary metrics include Dice, IoU, precision, recall, clDice, and foreground fraction. Multiclass stitched validation includes Dice, IoU, precision, and recall separately for loci and inoculum, foreground-macro Dice/IoU, and loci clDice. Adaptive-loss diagnostics include raw CE/focal plus the weighted CE, focal, loci Dice, inoculum Dice, and loci soft-clDice contributions for both train and validation; the weighted contributions sum to the reported loss. Patch-type fractions and train/validation durations are retained in the concise fold files; lower-level patch scores and counts remain available in run-level `epoch_metrics.csv`, TensorBoard, and checkpoints. Epoch full-image validation and explicit evaluation workflows use CPU Zhang hard-clDice; training batches do not. When join masks are enabled for training, full-image validation, test evaluation, train/validation evaluation, and qualitative crop evaluation also report `dice_join`, `iou_join`, and `join_pixels` for loci recovery inside effective join regions. Test evaluation also reports these fields when only `join_masks.evaluation_enabled` is true. Images with no join mask or no effective join pixels receive blank (`null` in JSON) join scores and are excluded from join-score means. Training patch-level metrics and loss-component diagnostics are weighted by patch count, so a smaller final batch cannot bias the epoch result. Precision and recall score a one-sided empty prediction/target as `0.0` and a two-sided empty pair as `1.0`. A foreground class absent from both prediction and target is excluded from that sample’s multiclass macro; a sample with no predicted or target foreground receives a perfect macro score. Differential-learning-rate runs additionally record `encoder_lr` and `decoder_lr`; `lr` remains a compatibility alias for `decoder_lr`.

Every newly written checkpoint includes `learning_rate_metadata` with named optimizer-group rates both for the completed epoch and after the scheduler step. `learning_rate_metadata.tracin_learning_rates.values_by_group` preserves every group at the configured timing, while `checkpointing.tracin_learning_rate.group_name` selects the default scalar returned by `make_tracin_checkpoint_load_func()`; the maintained multiclass experiments default to the decoder-group rate used for the saved epoch's updates. TracIn `checkpoints.learning_rate_group: auto` uses the saved rate of each selected layer’s optimizer group in a shared gradient computation. `checkpointing.explicit_epochs.enabled` independently controls immutable scheduled checkpoints, and `checkpointing.explicit_epochs.epochs` lists their positive epoch numbers. Listed epochs beyond `train.epochs` remain configured but are not saved. Check the selected YAML to see whether explicit checkpoints are enabled. TracIn requires the requested checkpoint files to exist; for a best-checkpoint-only analysis, set `checkpoints.epochs: []` and choose an enabled saved selection.

Fold-level and aggregate validation fields describe one consistent best checkpoint epoch. `cv_summary.json` records `segmentation_mode` and named `mask_dirs`; binary runs additionally record their target and single `mask_dir`, while multiclass runs leave those single-target fields null.

## Post-training TracIn analysis

See the [TracIn development record](tracin-implementation.md) for implementation
ownership, HRNet configuration decisions, checkpointing support, and verification results.

For the dedicated HRNetV2-W32/FCN workflow, use only this matched pair:

```bash
venv/bin/python -m src.train \
  --config tracin-hrnet/hrnetv2-w32-fcn.yaml

venv/bin/python -m src.analysis.tracin \
  --config tracin-hrnet/tracin-config.yaml \
  --run-dir runs/YOUR_HRNET_RUN
```

This dedicated `kfold` run includes all 40 currently usable images, including the seven formerly held-out CSV test images; the dataset CSV is unchanged. Five deterministic folds contain 32 training and eight validation images each, with each image validated once and no test membership. Analysis uses each fold's validation images as references. Training runs for 30 epochs with early stopping disabled and validation every epoch for the `val_loss` scheduler. Test, join-mask evaluation, and qualitative evaluation are disabled.

Each successful fold saves ten scheduled checkpoints (1, 2, 3, 5, 8, 12, 17, 21, 25, 30) plus `best_val_loss.pt` for trainer compatibility. Analysis inherits only the ten scheduled checkpoints (`selection: null`, `epochs: null`); the best checkpoint is excluded. The four explicit measurements are `decoder.conv_seg`, `decoder.convs.0.conv`, `encoder.stage4.2.branches.0.3.conv2`, and `encoder.stage4.2.branches.3.3.conv2`. The latter two are the final residual convolutions before the last cross-resolution fusion, not whole branches. Automatic weighting uses each layer's saved encoder/decoder rate, including scheduler changes.

The HRNet analysis exhausts the strict non-overlapping grid, including background patches; residual edge strips remain omitted and small images are padded. The 24-patch quotas remain available by switching to `sampling.mode: stratified`. Analysis enables soft-skeleton checkpointing with chunks of 10; training retains its independent disabled setting. Both use `loss.iterations_csv: null`. Caching, combined and per-layer reports, and patch-pair CSVs remain enabled; exhaustive sampling can produce large reports.

The initial TracIn workflow supports completed multiclass runs using `multiclass_adaptive_patch_ce_dice_loci_cldice`, including the explicit checkpoints produced by `multiclass-config-segformer.yaml`. Install the runtime dependencies, then analyze either every fold in a run or one fold:

```bash
python -m src.analysis.tracin \
  --config tracin-config.yaml \
  --run-dir runs/fungi_multiclass_segmentation_<timestamp>

python -m src.analysis.tracin \
  --config tracin-config.yaml \
  --run-dir runs/fungi_multiclass_segmentation_<timestamp>/fold_0
```

For separate trajectories ending at each monitor's best epoch, run:

```bash
python -m src.analysis.tracin --config tracin-config.yaml --run-dir runs/<run> --checkpoint-selection balanced
python -m src.analysis.tracin --config tracin-config.yaml --run-dir runs/<run> --checkpoint-selection val_loss
```

`--checkpoint-selection` overrides `checkpoints.selection` in the analysis YAML. With a selection, each fold accumulates the requested explicit epoch checkpoints up to its own best epoch and includes the selected best checkpoint itself, once, even when that epoch is outside the explicit schedule. Missing requested checkpoints after the best epoch are irrelevant; missing earlier checkpoints still fail when `require_all_configured` is true. The default output directories are `<run>/tracin-analysis-balanced/` and `<run>/tracin-analysis-val_loss/`. A custom `output.directory` must be separate for each selection. With `selection: null`, the original complete explicit-epoch analysis and `<run>/tracin-analysis/` output remain available. Both analyses measure gradient alignment with the training loss; the balanced monitor selects the trajectory endpoint rather than replacing the differentiable loss.

The analysis reads the saved run config and split manifest. Original images and masks must remain available at the paths stored in that config. It creates one seeded patch manifest for the union of train/validation images across all saved folds, even when only one fold is analyzed. TracIn patches use the trained model's patch size and strict non-overlapping starts; residual edge strips are omitted, while images no larger than a patch produce one padded patch. `sampling.mode: stratified` (the default when omitted) selects up to the configured 24 unique patches per image using category quotas and shortage priority. A source with fewer candidates contributes all of them. `sampling.mode: all` selects every grid candidate, including background, ignoring the retained quotas. The resolved mode participates in result-reuse signatures.

TracIn uses Captum batched sample-wise gradients with the model in evaluation mode. The analysis batch size applies to both training and validation patches. Gradients are computed once per batch and checkpoint for all selected layers together. Validation gradients for only the current checkpoint are retained on CPU, and score calculations use batch blocks. Selecting more parameters increases CPU gradient storage and backward-pass memory; reduce `batch_size` if needed. Per-layer score matrices also consume CPU memory.

Discover exact module names and eligible registration order without loading dataset images, checkpoint tensors, or pretrained weights:

```bash
python -m src.analysis.tracin --config tracin-config.yaml --run-dir runs/YOUR_RUN --list-layers
```

The listing includes module type, parameter count, scope, optimizer group, and unsupported-layer reasons. The `layers` block in `tracin-config.yaml` now has ready-to-copy examples for the final head, the last N layers across the model, encoder-only layers, decoder-only layers, and exact names. Uncomment one block at a time. For example, choose the final N eligible layers in model registration order (not forward execution order):

```yaml
layers:
  mode: last_n
  scope: all
  count: 3
```

Scopes are `all`, `encoder`, `decoder`, and `head`. Decoder includes non-encoder refinement layers but excludes the final segmentation head. The default is `scope: head`, `count: 1`. Alternatively, use `layers: {mode: names, names: [MODULE_NAME_1, MODULE_NAME_2]}` with exact names from the listing. Legacy `layers: auto` selects the final head layer, and legacy name lists are still accepted. Each layer includes its weight and bias. Only ordinary `Conv2d` and `Linear` modules are eligible; grouped/depthwise convolutions, string padding, nonzero padding modes, frozen parameters, and other module types are rejected. Last-N selection skips unsupported modules; explicit selection fails with a reason. Counts exceeding available layers, duplicate names, and shared parameters are rejected.

`checkpoints.learning_rate_group: auto` weights each layer’s gradient dot product by the saved learning rate of its optimizer group for that epoch (encoder, decoder, or default for a single-group optimizer). An explicit `decoder`, `encoder`, or `default` applies that one saved group rate to every selected layer; `decoder` reproduces legacy weighting. Required missing rates fail rather than falling back. AdamW moments are not reconstructed. The primary influence score is the sum over all selected parameters and checkpoints, without layer averaging or normalization.

`output.write_layer_scores: true` additionally writes the same diagnostic tables under `fold_<n>/layers/<module-name>/` and cross-fold `layers/<module-name>/image_influence_summary.csv`. Diagnostics reuse the same gradients and add no backward passes. `write_patch_pair_scores` controls both combined and per-layer patch-pair CSVs. Each fold’s `layers.csv` and summary record the resolved selection, parameter counts, and group mapping; `checkpoint_selection.csv` records rates by checkpoint and group. Image means add across layers; cross-fold standard deviations generally do not.

The adaptive loss wrapper declares mean reduction; each patch’s loss is computed independently before averaging. The explicit `loss` block in `tracin-config.yaml` must match the saved training loss settings. Deterministic preprocessing and patch-local Soft-clDice iteration counts are retained. Check loss settings against the specific saved run; independent experiment YAMLs may differ. `loss.soft_skeleton_checkpointing.enabled` must be boolean and `iterations_per_checkpoint` a positive integer. Training and analysis may use different checkpointing settings because they preserve the objective.

Run the lightweight CPU equivalence check after changing Captum, PyTorch, the adaptive loss, or the analysis batching code:

```bash
python -m src.analysis.verify_tracin_batching \
  --config tracin-config.yaml \
  --batch-size 4
```

It compares a mixed four-category batch against four batch-size-1 loss calls, then compares the complete influence matrix from batch-size-1 standard gradients with batched sample-wise gradients over two tiny checkpoints. It exits nonzero if either comparison exceeds tolerance. During real analysis, the CLI prints the validation-patch batch count and the training-batch count represented by the influence progress bar; every training-batch step accumulates all selected checkpoint contributions.

Results are written under `<run>/tracin-analysis/` by default. The root contains the resolved analysis config, provenance, sampling summary, shared patch manifest, optional uint8 memmap cache, and `image_influence_summary.csv`. Each fold contains checkpoint selection, patch influence, image-pair influence, image influence, and optionally the complete validation-patch-by-training-patch score CSV. A completed fold is reused only when its analysis signature matches. Different layers, weighting, sampling, loss, or output settings require a separate `output.directory` or `--force`. Changing settings with existing folds requires forcing the whole run to prevent mixed cross-fold summaries. Older outputs without a signature must also be recomputed. Image scores average patch-pair scores within each validation image and then weight validation images and contributing folds equally. Positive scores mean gradient alignment with the sampled validation loss and negative scores mean opposition; they are not causal retraining effects.


## Test evaluation

When test evaluation is enabled for a CSV-backed split, training evaluates every available validation-monitor checkpoint selection on held-out CSV test sources. `test_evaluation.include_last_checkpoint: true` additionally evaluates `last.pt` and requires `checkpointing.save_last: true`; Check the experiment YAML for this option; `multiclass-config-segformer.yaml` disables it. Selections from the same fold and epoch share one inference and state-oriented artifact directory, so a final checkpoint matching a best checkpoint's epoch does not repeat inference. Comparison CSVs retain one row per checkpoint mapping and add `evaluation_id`, `canonical_evaluated_checkpoint`, `shared_evaluation`, and `matching_checkpoint_names`; distinct selected epochs are still evaluated separately. The run-level test fields and cross-fold `fold_metrics.csv`/`summary.csv`/`summary.json` describe the configured primary checkpoint (for example, `multiclass-config.yaml` uses `best_balanced.pt`). To evaluate a checkpoint later:

```bash
python -m src.inference.test_evaluation \
  --checkpoint runs/fungi_segmentation_<timestamp>/fold_0/best_current.pt
```

The command loads the run's saved config by default. Use `--config` for a checkpoint without a neighboring run config and `--output` to choose another output directory.

All test metrics are computed on the complete stitched image after thresholding (binary) or argmax (multiclass). `test_metrics.csv` contains one row per source image plus an equally weighted image-mean row; `summary.json` exposes the corresponding `mean_*` fields. Binary reports include `precision`, `recall`, and explicit `f1`. Multiclass reports include `precision_loci`, `recall_loci`, `f1_loci`, the corresponding `_inoculum` fields, and `precision_macro_foreground`, `recall_macro_foreground`, and `f1_macro_foreground`. Foreground macros average class scores within each image, excluding classes absent from both prediction and target; an entirely foreground-empty prediction/target pair scores one. Wrong-class foreground predictions count against the affected classes. Macro F1 averages class F1 values, rather than taking the harmonic mean of macro precision and recall. These are image means, not pooled pixel counts across the dataset.

F1 uses `2 TP / (2 TP + FP + FN)` with zero for one-sided empty masks and one for two-sided empty masks. It is mathematically equivalent to hard-mask Dice, apart from the existing Dice implementation's small additive smoothing. Binary threshold CSVs and `f1_by_threshold.png` also report F1; `multiclass_metrics.png` includes the foreground-macro precision, recall, and F1 means. The same fields are included in manual train/validation evaluation CSVs and summaries. No new configuration setting is required; rerun evaluation to generate these fields for an existing checkpoint.

For binary runs, the configured inference threshold is reported and the sweep is controlled by `test_evaluation.threshold_start`, `test_evaluation.threshold_stop`, and `test_evaluation.threshold_step`. It writes `test_metrics.csv`, `threshold_metrics.csv`, masks, overlays, summary JSON, and one plot per binary metric. Test overlays compare predictions with ground truth: separate colors identify ground-truth-only pixels, prediction-only pixels, and correct overlap, with a legend in the bottom-right corner. Multiclass overlays provide those distinctions for loci and inoculum and additionally identify wrong-class overlap. When an image has an optional join mask, its boundary is drawn in red so the annotation remains visible without hiding the prediction/ground-truth result inside it. Multiclass evaluation uses `argmax`, does not sweep thresholds, and writes `multiclass_metrics.png` instead. `test_metrics.csv` and `summary.json` include join-region Dice/IoU and `num_join_images` when the feature is enabled. Only currently complete, dimension-matched test pairs are evaluated.

Test prediction always uses a stride of `patching.patch_size // 2` so overlapping probabilities are averaged with 50% nominal overlap. This is independent of the stride used during training and ordinary inference; validation uses the same half-patch stride.

## Train and validation evaluation

To evaluate a run checkpoint on its train and validation images:

```bash
python -m src.inference.val_train_set_eval \
  --checkpoint runs/fungi_segmentation_<timestamp>/fold_0/best_current.pt
```

The saved run config is loaded automatically. The output CSV contains per-image rows plus `train_mean`, `validation_mean`, and `train_validation_mean` rows. Only overlays are written, under separate `overlays/train/` and `overlays/validation/` folders; masks, probability maps, and threshold plots are not produced. CSV, CSV-kfold, and k-fold configurations are supported. K-fold memberships use the saved `cv` settings and checkpoint fold directory.

## Inference

For a single image or a non-recursive directory:

```bash
python -m src.inference \
  --config multiclass-config-segformer.yaml \
  --checkpoint runs/fungi_segmentation_<timestamp>/fold_0/best_current.pt \
  --input data/images \
  --output outputs/inference
```

Inference tiles each image with the deterministic patch grid, averages overlapping probabilities, and writes masks plus overlays. Binary masks contain `0`/`255`; multiclass masks contain class IDs `0`, `1`, and `2`. With `inference.save_probabilities: true`, binary probability maps are saved as `*_prob.png`; multiclass loci and inoculum maps are saved separately.

For recursive mask-only inference that preserves the complete folder structure:

```bash
python -m src.inference.recursive_masks \
  --config runs/<multiclass-run>/config.yaml \
  --checkpoint runs/<multiclass-run>/fold_0/best_current.pt \
  --input /path/to/fung-all-images
```

The output directory is created beside the input with `_masks` appended to its name; the example writes to `/path/to/fung-all-images_masks/`. Its root contains the effective `config.yaml` used for inference, including the original `training_date` when the run config provides one, so model and preprocessing settings remain associated with the results. Input files matching `*_mask.png` are skipped case-insensitively. Relative subdirectories and source stems are preserved. If the output directory already exists, matching outputs and `config.yaml` are overwritten and unrelated files are left in place. Inference stops before model loading if two source files in one directory share a stem and would overwrite the same outputs.

Multiclass inference writes:

- `*_mask.png`, with class IDs `0` background, `1` loci, and `2` inoculum;
- `*_loci.png`, as a binary `0`/`255` mask; and
- `*_inoculum.png`, as a binary `0`/`255` mask.

With `inference.save_probabilities: true`, multiclass configs also write `*_prob_loci.png` and `*_prob_inoculum.png`. These are grayscale probability maps where `0` represents probability `0.0` and `255` represents probability `1.0`. The workflow does not copy original images or write overlays. Binary configs write `*_mask.png` and a binary mask for the configured `loci` or `inoculum` target.

The older recursive binary workflow writes masks next to source images:

```bash
python -m src.inference.in_folder \
  --config multiclass-config-segformer.yaml \
  --checkpoint runs/fungi_segmentation_<timestamp>/fold_0/best_current.pt \
  --input data/images
```

Generated `*_mask.png` files are skipped on later runs. This legacy entrypoint is intended for binary models.

For images collected from other papers:

```bash
python -m src.inference.other_test_data_evaluation \
  --config multiclass-config-segformer.yaml \
  --model runs/fungi_segmentation_<timestamp>/fold_0/best_current.pt \
  --input data/other-test-data
```

The script searches recursively, ignores its results directory, and writes masks and overlays under `<input>/results/` while preserving the source folder structure. `--model`, `--model-path`, and `--checkpoint` are aliases; `--input` and `--output` are optional.

## Qualitative evaluation

```bash
python -m src.inference.qualitative_evaluation \
  --run-dir runs/fungi_segmentation_<timestamp>
```

By default, qualitative evaluation uses its configured split from the training image and mask directories. It reads every checkpoint listed in each fold's `checkpoint_manifest.csv`, selects a reproducible crop with the configured foreground range, and writes:

- comparison grids under `qualitative_evaluation/grids/`;
- for multiclass runs, class-ID crop masks, optional loci/inoculum probability maps, and `summary.json`;
- `eval_metrics.csv` and `selected_crops.csv`; and
- for `kfold`, one global-best checkpoint comparison per fold under `fold_comparison_grids/` with `fold_comparison_metrics.csv`.

Use `--data-root` for an alternate labeled dataset. Binary roots contain `images/` and `masks/`; multiclass roots contain `images/`, `loci_masks/`, and `inoculum_masks/`. The same settings can be overridden with `--output-dir`, `--crop-patch-grid`, foreground-ratio flags, `--selection-seed`, `--threshold`, `--device`, and `--max-checkpoints`.

Foreground-ratio selection uses the configured threshold for binary source masks and any non-background class ID for composed multiclass masks.

Training runs this automatically when `qualitative_evaluation.enabled` is true.

## Models and losses

The model factory currently supports:

- `unetplusplus`, `unetplusplus_resnet18`, `unetplusplus_resnet34`, `unetplusplus_resnet50`, and `unetplusplus_resnet101`;
- `segformer`, `segformer_mit_b3`, `segformer_mit_b4`, and `segformer_mit_b5`;
- `hrnetv2_w18`, `hrnetv2_w32`, `hrnetv2_w40`, and `hrnetv2_w48` using MMSegmentation HRNetV2 with a plain FCN head or cascaded OCR head;
- `deeplabv3plus_resnet18`, `deeplabv3plus_resnet34`, `deeplabv3plus_resnet50`, and `deeplabv3plus_resnet101` using SMP DeepLabV3+; and
- `deeplabv3_resnet50` and `fcn_resnet50` torchvision baselines.

U-Net++ decoder normalization accepts `batchnorm`, `instancenorm`, `layernorm`, or `identity`; attention can be enabled with `decoder_attention_type: scse`. HRNet uses the standard MMSeg SyncBN layers, while the SegFormer, SMP DeepLabV3+, and torchvision models use their own architecture-specific normalization.

Run the HRNet OCR experiment with:

```bash
venv/bin/python -m src.train --config multiclassHRNetOCR.yaml
```

HRNet variants accept `model.decoder_type: fcn` (default) or `ocr`. The OCR path reuses MMSegmentation's [FCNHead](https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/models/decode_heads/fcn_head.py) for coarse predictions and [OCRHead](https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/models/decode_heads/ocr_head.py) for object-context refinement. Both consume all four HRNet branches. `model.ocr` exposes `coarse_channels` (defaults to the sum of backbone branch widths), `channels` (OCR feature width), `ocr_channels` (attention width), `dropout` (classifier probability in `[0, 1)`), and `align_corners` (bilinear resizing in the heads and final output). Widths must be positive integers. `encoder_weights: imagenet` initializes the backbone; `null` trains it from scratch. The coarse and OCR heads start from random weights and both use the decoder optimizer group. OCR attention scale stays at 1.

The configured project loss supervises the final full-resolution OCR logits. Gradients propagate through the coarse predictions into the FCN head; no separate coarse auxiliary loss is added. This preserves the SegFormer experiment's objective and differs from MMSegmentation's standard OCRNet training recipe, which also supervises its coarse predictions. The adapter returns the same raw tensor interface in training and inference, including binary one-logit models. Checkpoints retain all head weights, and TracIn's `head` selection resolves to the final OCR classifier. The new YAML is an independent experiment after creation; its other sections initially match `multiclass-config-segformer.yaml` exactly.


`experiments/model_comparison_XL/` compares U-Net++/ResNet101, DeepLabV3+/ResNet101, SegFormer MiT-B3 (without refinement), and HRNetV2-W40/FCN, all with ImageNet encoder weights. Run `venv/bin/python -m src.run_experiments model_comparison_XL --validate-only` to check the dataset/configs, then omit `--validate-only` to train. HRNet W40 uses branches `(40, 80, 160, 320)` and the OpenMMLab W40 checkpoint; W32 configs and checkpoint shapes remain supported. See [experiment notes](experiments/README.md) for GPU smoke-test measurements.

`multiclass-config.yaml`, `multiclass-config-HRNet.yaml`, `multiclass-config-deeplabV3+.yaml`, and `multiclass-config-segformer.yaml` are independent multiclass experiments. They may tune patching, augmentations, losses, optimization, scheduling, and training duration separately; consult the selected YAML for exact values.

Binary loss names include BCE aliases, `bce_dice`, `bce_dice_cldice`, `tversky`, `cldice`, `soft_cldice`, and `tversky_soft_cldice`. The clDice loss implementations use the paper's differentiable soft skeletonization, while reported hard-mask clDice uses CPU `skimage.morphology.skeletonize(method="zhang")`. Multiclass training supports `multiclass_ce_dice_loci_cldice`: cross-entropy plus foreground Dice plus loci soft-clDice.

`multiclass-config.yaml`, `multiclass-config-HRNet.yaml`, `multiclass-config-deeplabV3+.yaml`, and `multiclass-config-segformer.yaml` select `multiclass_adaptive_patch_ce_dice_loci_cldice`. For each sample independently, it detects whether the transformed target contains loci, inoculum, both, or neither and applies the corresponding `loss.patch_type_weights` formula. CE and categorical focal loss are per-patch means over pixels; loci Dice, inoculum Dice, loci Tversky, and loci soft-clDice are per-patch values. Terms with zero configured weight are not computed for that patch, and soft-clDice is evaluated only for loci-bearing patches. Final loss is the arithmetic mean of the composed patch losses. Each patch-type row must explicitly contain `cross_entropy`, `dice_loci`, `dice_inoculum`, and `loci_cldice`, and may add `focal` and `tversky_loci` (both default to zero for older configs); its values must be finite and non-negative with a positive total. Adaptive rows are used literally without normalization: disabling terms does not increase the remaining coefficients. Other multiclass experiment YAMLs retain the ordinary loss.

Categorical focal loss is an optional replacement for CE: set the desired focal coefficients and explicitly zero the corresponding CE coefficients in the active weight table. The current `multiclass-config-segformer.yaml` uses CE, with focal coefficients defaulting to zero. Set `loss.focal_gamma: 2.0` and `loss.focal_alpha: null` for unweighted categorical focal loss: `-alpha[target] * (1 - softmax(logits)[target])**gamma * log_softmax(logits)[target]`. Gamma must be finite and non-negative; alpha can be null (all classes have weight one) or a finite, non-negative three-element list ordered `[background, loci, inoculum]`. Alpha scales the pixel loss without renormalization. Gamma zero with null alpha is ordinary CE. This implementation uses stable PyTorch log-softmax; the installed SMP focal implementation uses one-vs-rest sigmoid losses, so it is not used for this categorical CE replacement. No dependency is added, and the existing adaptive loss name remains supported.

Metrics include `train_focal`, `val_focal`, `train_weighted_focal`, and `val_weighted_focal`. Raw CE/focal diagnostics average over the full batch with skipped samples contributing zero; a completely disabled term logs zero without being evaluated. Weighted diagnostics sum to the total loss. Both train and validation use the same focal parameters and patch-type weights. TracIn must also use matching focal parameters.

Loci Tversky is optional and is inactive in the current `multiclass-config-segformer.yaml`. Each `patch_type_weights` row accepts `tversky_loci`, defaulting to zero when omitted. To enable it, assign a positive coefficient to the desired loci-bearing rows. Adaptive coefficients are literal and are not normalized. The fixed-weight table also exposes the optional term with zero weight by default.

```yaml
loss:
  tversky_alpha: 0.3     # penalty for false-positive loci
  tversky_beta: 0.7      # penalty for missed loci (false negatives)
  tversky_smooth: 1.0e-6
  tversky_eps: 1.0e-7
  # In each complete patch_type_weights row, add:
  # tversky_loci: 0.1   # loci_only / loci_and_inoculum
  # tversky_loci: 0.0   # background_only / inoculum_only
```

The term uses `p = softmax(logits)[:, 1]` and `y = (target == 1)`, with score `(TP + smooth) / max(TP + alpha*FP + beta*FN + smooth, eps)` and loss `1 - score`. SMP's normal forward pass aggregates across the batch, so we reuse its public score method with spatial-only reduction and average the weighted per-patch losses ourselves. No sigmoid is applied to the isolated loci logit. Background and inoculum pixels inside a loci-bearing patch are valid negative pixels. Patches without target loci contribute zero, even in fixed mode. Zero-weight terms are skipped before evaluation. Alpha/beta must be finite, non-negative, and not both zero; smooth must be finite and non-negative, and eps finite and positive. Gamma is fixed at 1 (ordinary Tversky).

Current class Dice uses `(2*TP + s)/(sum(p) + sum(y) + s)` with `loss.smooth: 1e-6`; Soft-clDice has its separate `cldice_smooth: 1.0`. Installed SMP 0.5.0 Dice/Tversky defaults are `smooth=0`, `eps=1e-7`. SMP 0.5.0 Dice internally uses the Tversky form with alpha=beta=0.5, so matching this project's Dice additive smoothing exactly requires `tversky_smooth = loss.smooth / 2` at those alpha/beta values. Small smoothing avoids materially biasing scores on tiny targets; no universal optimum is assumed. Tune on validation data; increasing beta relative to alpha emphasizes loci recall. See [SMP loss documentation](https://smp.readthedocs.io/en/docs/losses.html).

Metrics add `train_loci_tversky_loss`, `val_loci_tversky_loss`, and their `weighted_loci_tversky_loss` counterparts to the existing CSV/JSON/TensorBoard diagnostics. Raw values average over the full batch with zero for skipped samples; only weighted values contribute to total loss. Saved configs retain all four Tversky parameters and weight tables; TracIn analysis must match these settings.

To switch these four adaptive experiments to a fixed formula, change only `loss.weighting` from `adaptive` to `fixed`. Keep the existing loss name. Both `patch_type_weights` and `fixed_weights` stay visible in the YAML and saved run config. Fixed weights default to:

```yaml
loss:
  name: multiclass_adaptive_patch_ce_dice_loci_cldice
  weighting: fixed # adaptive restores the patch-type table
  fixed_weights:
    cross_entropy: 0.25
    dice_loci: 0.25
    dice_inoculum: 0.25
    loci_cldice: 0.25
  # Retain patch_type_weights and shared iteration/smoothing settings.
```

The fixed weights (including optional `focal` and `tversky_loci`) are independently configurable, finite, non-negative, and must sum to `1.0`. Fixed mode applies the existing nonzero-weight terms to every patch, including patches with absent foreground classes. The optional loci Tversky term always skips loci-free targets, including in fixed mode. It averages complete patch losses across the batch and reports the same weighted components. In this mode, `validation.full_image.soft_cldice_foreground_only` does not mask diagnostic validation loss; the fixed formula also applies to every validation loss patch. Full-image hard-clDice, scheduler monitors, and checkpoint selection are unaffected. Old configs without `weighting` remain adaptive. For TracIn, set the same weighting mode and active fixed weights as the saved training config.

The `multiclass_geometry_ce_dice_loci_cldice` geometry-weighting loss is obsolete, retained only for compatibility with existing configs and checkpoints, and should not be selected for new experiments. It is planned for later removal.

## Patch inspection

For binary target-specific patch diagnostics:

```bash
python -m src.patching.explain --config multiclass-config-segformer.yaml --target loci --epoch 1
python -m src.patching.explain \
  --config multiclass-config-segformer.yaml \
  --target loci \
  --image "data/images/example.tif" \
  --epoch 1
```

The command reports candidate, kept, discarded, normal, and scaled-context patch counts, scale statistics, and split/source summaries. For a valid CSV split, its final stdout table shows how many background-only patches the train set would select at 5%, 10%, 15%, 20%, and 25%; each value applies the production quota independently per training image. With `--image`, it writes an overlay under `outputs/<project>/patching_explain/`. The maintained patching behavior and limitations of this binary diagnostic are described in [PATCHING_DESCRIPTION.md](PATCHING_DESCRIPTION.md).

## Development layout

See [DESCRIPTION.md](DESCRIPTION.md) for the module map, data flow, output ownership, and maintenance boundaries.

## Leave-one-group-out evaluation

Use `leave-one-out-hrnet-medium.yaml` to hold out one medium at a time, or
`leave-one-out-hrnet-strain.yaml` to hold out one strain at a time. Both use the
HRNetV2-W48/FCN recipe initialized from
`experiments/all-model-eval/hrnet/hrnetv2-w48-fcn.yaml`, including its data loading,
inoculum spreading, augmentation, loss, optimizer, and balanced-metric settings.
The two configurations differ only in `split.group_column`; both retain the
existing fast leave-one-out policy and optional nested inner-CV settings.
They are standalone configurations, so later edits to the all-model experiment
are not inherited automatically. The original `leave-one-out.yaml` remains
available as the legacy SegFormer configuration and the CLI's no-argument default.
This workflow uses every usable image assigned in the metadata CSV, ignoring its
original `split` label. It requires `filename` and the selected nonempty group column,
complete image/mask sets, unique metadata assignments, and at least two usable groups.
Unavailable CSV images produce named warnings. All splits are at source-image level.

```bash
venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-medium.yaml --validate-only
venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-strain.yaml --validate-only

venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-medium.yaml
venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-strain.yaml
venv/bin/python -m src.leave_one_out --resume-run <run-directory>
```

`--validate-only` discovers inputs and reports memberships, job counts, and policy
without creating a run or constructing models. `--config` and `--resume-run` are
mutually exclusive. Resume reloads the saved config and verifies its signature,
metadata, memberships, and frozen policy. It skips completed training/evaluation
stages and restarts interrupted training from epoch 1 with the recorded seed.
A failed stage stops the workflow while preserving completed stages.

The two values of `leave_one_out.mode` are:

- `fast` (selected in the supplied configurations): initialize one fresh model per held-out
  group and train on all remaining images for exactly `train.epochs`, without
  validation, early stopping, or validation-selected checkpoints. Use the absolute
  named rates in `leave_one_out.fast.lr_schedule`. `start_epoch` means the first
  epoch whose optimizer updates use those rates. Entries start at 1 and increase
  strictly; rates must be positive and finite and the first entry must match the
  optimizer. The final entry continues through any additional epochs; shorter
  runs use only their schedule prefix. The supplied policy came from previous
  training and is recorded as such, not as an independently nested estimate.
- `nested`: train `cv.n_splits` inner models for the full epoch budget, with
  ReduceLROnPlateau monitoring `val_loss` and best-checkpoint selection on
  `val_balanced`. Select the earliest epoch with the highest equally weighted
  complete inner-fold mean balanced score. Aggregate LR reductions by ordinal,
  requiring `ceil(minimum_fold_fraction * n_splits)` observations and rounding
  median reduction epochs upward. Replay reductions after their scheduled epoch,
  respecting factor, named minimum rates, and epsilon. Then train a fresh model
  on all development images for the selected epoch count.

An omitted mode defaults to `nested`. Fast mode ignores inner-CV, epoch-selection,
and aggregation settings and the copied top-level plateau scheduler; nested mode
ignores the fast schedule. Switching either HRNet configuration to `nested` is sufficient
because it retains the inner-training settings. With four outer groups and four
inner folds, fast mode runs 4 training jobs and nested mode runs 20.

Both modes save `outer_groups/<safe-group>/refit/final.pt` and evaluate it once on
that group's held-out images. Policy freezing precedes any outer evaluation;
outer scores never select epochs, rates, or checkpoints. Nested mode additionally
evaluates inner best checkpoints when `evaluate_inner_checkpoints` is true.
Explicit outer evaluation uses ordinary stitching, join-mask handling, masks,
probabilities, overlays, and metric plots. The dedicated workflow always evaluates
its final models; ordinary `test_evaluation.enabled` controls ordinary training only.

Each group has `policy/refit_policy.json`, `policy/fixed_lr_schedule.csv`, training
metrics, `refit/test-evaluation/`, and `comparison/`. Only nested mode creates
`inner/fold_<n>/` and mean-validation-curve CSV/PNG files. Root `comparison/` contains
`summary.csv`, `per_image_comparison.csv`, `report.json`, `metric_comparison.png`, and
`loss_curves.png`. Reports distinguish equal-weight group means from pooled image
means. Nested inner results average scores per image before pooling, without
ensembling predictions; per-image differences compare refit against that mean.
See [the workflow specification](leave-one-out-plan.md) for policy details.

### Audit fixes and compatibility

- Image/mask discovery rejects duplicate stems and names conflicting paths, including optional masks. Exclusion warnings name the affected sources.
- Source RGB decoding is shared by training, validation, and analysis: `I;16` TIFF values are converted to 8-bit by taking the high byte before RGB replication. Existing models trained with the earlier TIFF conversion may require retraining on consistently decoded inputs.
- Inference resizes probabilities back to the original patch footprint before edge cropping and overlap averaging when `data.image_size` changes model input size.
- Completed TracIn folds are reusable only when analysis settings, run identity, effective training config, memberships, patch manifest, and SHA-256 hashes of source/mask/checkpoint contents match. Validation happens before output metadata is changed. Older results without these fingerprints require a fresh output directory or `--force`; partial force must cover every incompatible fold. HRNet's `decoder.conv_seg` classifier is included in `head` scope.
- Training resume rebuilds final summaries even when all folds have completed, and marks the run complete only after those summaries are saved. Restarting an incomplete single-fold run removes that fold's direct `test-evaluation/epoch_*` artifacts.
- Nested leave-one-out accepts scalar, named mapping, or optimizer-group-ordered list `scheduler.min_lr` values and validates them before inner training. Group order is encoder then decoder for differential rates, or the single default group otherwise.

## Model complexity benchmark

```bash
python -m src.analysis.model_complexity --config experiments/all-model-eval/unet++/unetplusplus-resnet50.yaml
python -m src.analysis.model_complexity --config experiments/all-model-eval/unet++/unetplusplus-resnet50.yaml --patch-size 1024

# Add a full training epoch per variant, at batch size 4 and 1024x1024 inputs:
python -m src.analysis.model_complexity \
  --config experiments/all-model-eval/unet++/unetplusplus-resnet50.yaml \
  --training-vram --batch-size 4 --patch-size 1024
```

Exports `outputs/model_complexity/model_complexity.csv` and `model_complexity.md`
(use `--output-dir` to change this). Rows cover SegFormer B0–B3, DeepLabV3+ and
U-Net++ ResNet18/34/50/101, and HRNetV2-W18/W32/W40/W48 in size order. All widths use the existing MMSeg HRNet/FCN adapter and
matching `open-mmlab://msra/hrnetv2_w<width>` ImageNet checkpoints, without changing
backbone libraries. Factory names include `hrnetv2_w18`, `hrnetv2_w48`,
`deeplabv3plus_resnet18`, and `deeplabv3plus_resnet34`; use the same name for
HRNet's `encoder_name`, or the matching `resnet18`/`resnet34` for DeepLabV3+.

The supplied config provides patch size, input channels, output classes, and its
own architecture's model settings. Other architectures use their checked-in
`experiments/all-model-eval/` training YAMLs: SegFormer B3, DeepLabV3+ ResNet50,
U-Net++ ResNet50, and HRNet W32. Override these with repeated `--model-config 'SegFormer=path.yaml'`
(the architecture labels are `SegFormer`, `DeepLabV3+`, `UNet++`, `HRNet`). Each
variant changes only the factory name/backbone and forces `encoder_weights: imagenet`;
weights may download through the normal training loader. Effective model settings
are included in the CSV. Refinement settings are preserved: B0 with refinement
enabled is reported as unsupported, since the existing refinement supports B1–B3.

Uses the already-required **MMEngine FlopAnalyzer**, derived from fvcore, on CPU.
The column is **GFLOPs (FMA=1)**: one fused multiply-add counts as one operation,
plus supported normalization/interpolation operations. This is neither a pure MAC
count nor the convention counting a multiply and addition as two FLOPs. Uncounted
operators appear in Notes and mark the row `partial`; these estimates must not be
read as complete FLOP totals. Counts come from actual model and `.encoder`
parameters; CSV also includes trainable parameters, settings and runtime metadata.

CUDA measurements use batch 1, float32, eval and inference mode, two warmups,
synchronization and a peak reset immediately before the measured forward. Peak
VRAM is `max_memory_allocated` in GiB, including weights/input/output, excluding
reserved allocator memory. CPU profiling precedes CUDA transfer, and models,
tensors and cached CUDA allocations are released between rows. `--device cpu`
reports VRAM as N/A; default uses CUDA when available. The existing `peak_vram_gib`
column always measures inference. OOM, unsupported models and other errors are recorded per row; profiling failure does not prevent
an independent VRAM attempt. Results are saved after each row.

`--training-vram` additionally runs **one complete real training epoch per variant**
on CUDA. `--batch-size` requires that flag and defaults to the supplied config's
`data.batch_size`. The first configured split/fold (index 0), epoch 1 is used;
validation and test sources stay excluded. All variants share the base config's
loss, optimizer, AMP setting, gradient clipping, augmentations, patch geometry,
cache, inoculum spreading, and optional training-only FIVES. `--model-config`
affects architecture settings only. The seed and data transforms are reset for
each variant, independently of model initialization.

The training path uses the ordinary loader and trainer, including per-mask
soft-clDice iterations and training metrics. A CPU patch cache, when configured,
is prepared once for the first fold and reused by fresh training processes.
There is no training warmup: measurement begins before the first batch and
includes initial optimizer-state allocation. Validation, scheduler stepping,
checkpoint saving, and TensorBoard are omitted. Temporary caches and worker
results are removed afterward; normal training run directories are not used.

The additional `training_peak_allocated_gib` and `training_peak_reserved_gib`
columns are absolute PyTorch CUDA allocator peaks over the entire epoch, including
model weights, activations, loss, metrics, gradients, and optimizer state. Reserved
memory includes allocator-held blocks. Neither is total GPU usage reported by
`nvidia-smi`. The CSV also records the effective training recipe, precision, seed,
source membership fingerprint, fold, input dimensions, completed batch/sample
counts, and minimum/maximum observed batch sizes. Configured final-batch handling
is retained, so the last batch can be smaller. An empty loader fails the measurement.

`--patch-size` overrides both crop size and any configured `data.image_size`
resize for this benchmark; stride and overlap retain their configured values.
Without that override, a conflicting resize is rejected to avoid reporting a
misleading input size. Every batch's image and mask dimensions are checked.

Training OOMs, unsupported models, and other errors are recorded separately in
`training_status`/`training_notes`, without discarding inference/FLOP results or
stopping subsequent variants. Failed epochs have blank training peaks and report
only completed batches. Each training variant gets a fresh interpreter and CUDA
allocator. Training measurement requires an available CUDA device; the default
inference-only benchmark still supports CPU. Peaks describe this first epoch and
recipe; different settings or later epoch crops can produce different peaks.


### Paper-ready TracIn reports

Generate descriptive reports from completed combined-layer analysis outputs:

```bash
venv/bin/python -m src.analysis.tracin_report \
  --analysis-dir runs/<run>/tracin-analysis \
  --metadata-csv data/image_splits.csv
```

Use `--output-dir` to choose a destination; the default is `<analysis-dir>/report`.
Use `--plots-only` with the same destination to redraw exclusively from exported tables.
Metadata requires unique `filename`, `strain`, and `medium` fields matching source IDs.
The workflow validates fold membership and complete pair matrices, and checks the root
summary against equal-validation-image, equal-fold aggregation. It does not load models.

`tables/` contains `image_ranking.csv`, `image_labels.csv`, enriched `image_pairs.csv`,
ordered `matrix_fold_<n>.csv`, `condition_by_validation.csv`, and `condition_summary.csv`.
`figures/` contains PDF, SVG and 300-dpi PNG versions of the ranking, each fold matrix,
and cross-condition comparison, plus `influence_matrices.pdf`. `provenance.json`
records source hashes and definitions. Reusing a destination overwrites matching report files;
use a fresh destination when reporting a different set of folds.

The landscape ranking shows mean ± population SD across contributing folds, not a confidence
interval. Compact filename labels retain distinguishing tokens; `image_labels.csv` maps
back to full names. Matrices group both axes by strain then medium, with a common symmetric
linear scale and no clipping. Positive scores indicate alignment with validation-loss gradients;
negative scores indicate opposition. These are not causal retraining effects.

The condition figure compares the four same/different strain and medium combinations.
Each validation image's pair scores are divided by its mean absolute pair score, then
averaged within category. Black diamonds average validation-image means within folds,
then weight available folds equally. Blue points show individual validation images.
Missing categories and zero denominators remain missing, with coverage counts in the summary.
The result is descriptive; pairs and overlapping training folds are not independent replicates.

## Cardini fine-tuning experiment

Use `venv/bin/python -m src.fine_tuning --config fine_tuning.yaml` to initialize from a saved checkpoint, train on a seeded selection of Cardini images, and compare original/final loci predictions on the remaining images. Configure the image count, additional epochs, learning rate, and source model in `fine_tuning.yaml`. Results go into unique `runs/fine_tuning/` subdirectories. See [fine_tuning.md](fine_tuning.md) for target semantics, configuration, outputs, and checkpoint reuse.

Fine-tuning exposes `filter_empty_patches` and `min_foreground_pixels` (default 1) to retain sparse skeleton patches independently of the source threshold. The supplied YAML enables soft-clDice with `soft_cldice_weight: 0.2` and `soft_cldice_iterations: 5`; set its weight to zero for BCE/Dice only. The fixed iteration setting replaces the source loss iteration count and bypasses source iteration mappings.

# TracIn implementation and development record

This document tracks the shared post-training TracIn implementation and the
dedicated HRNet workflow. User commands are also documented in
[README.md](README.md#post-training-tracin-analysis); patch geometry is specified
in [PATCHING_DESCRIPTION.md](PATCHING_DESCRIPTION.md#post-training-tracin-patching).

## Scope and decisions

- Analyze a completed run or one completed fold using its saved `config.yaml`,
  `split_manifest.csv`, and immutable `epoch_NNN.pt` checkpoints.
- Use Captum sample-gradient hooks, configurable batch size, and `model.eval()`.
  Select ordinary supported `Conv2d`/`Linear` modules by explicit names or last N
  in registration order within all/encoder/decoder/head. Default to the final head.
- Compute gradients once per batch/checkpoint for all selected layers. Combined
  scores sum per-layer parameter dot products; optional layer diagnostics reuse
  those gradients without extra backward passes. Keep validation gradients on CPU
  for only one checkpoint at a time.
- Use each layer's recorded optimizer-group learning rate with `auto`; retain
  explicit single-group weighting for reproducibility. Do not reconstruct AdamW moments.
- Generate a single deterministic manifest over all train/validation source
  images before fold analysis. Use the saved patch size and strict starts
  `0, P, 2P, ...`; retain only full patches except that an image smaller than
  `P` is padded as one patch. Residual edge strips are omitted so patches never
  overlap.
- `sampling.mode: stratified` is the backward-compatible default when omitted.
  It selects without replacement using configurable quotas and shortage priority
  (the templates retain 24 patches per source). `sampling.mode: all` selects every
  grid candidate, including background. Quotas remain configured for switching
  back to stratified sampling. Neither mode adds residual edge patches.
- Recompute target-derived Soft-clDice iterations for each selected TracIn
  patch using the training config's margin and rounding policy.
- Use mean patch-pair influence for image-to-image and image-level aggregation,
  while also exporting raw sums and contributing counts.

## Implementation checklist

- [x] Review the saved config, checkpoint metadata, model head, loss interface,
  split manifest, and actual image-size constraints.
- [x] Record implementation plan and decisions in this file.
- [x] Add Captum as a runtime dependency.
- [x] Add dedicated TracIn configuration and validation.
- [x] Implement deterministic non-overlapping candidate generation,
  categorization, quota redistribution, manifest export, and patch loading.
- [x] Implement checkpoint discovery and validation without duplicate epochs.
- [x] Implement the adaptive-loss adapter with per-patch Soft-clDice iterations.
- [x] Implement layer-name and last-N resolution, layer listing, shared Captum gradients, per-layer diagnostics, optimizer-group weighting, and signature-checked result reuse.
- [x] Implement per-patch, image-pair, per-image, and cross-fold CSV aggregation.
- [x] Add the `python -m src.analysis.tracin` CLI and resumable output layout.
- [x] Add focused tests for geometry, sampling, checkpoint selection, loss
  adaptation, Captum scoring, and aggregation.
- [x] Update README, DESCRIPTION, PATCHING_DESCRIPTION, and AGENTS documentation.
- [x] Run focused tests and the full unittest suite; review the final diff.
- [x] Confirm the adaptive loss reduces independent per-sample terms by a final
  batch mean and expose `reduction = "mean"` through the TracIn wrapper.
- [x] Use configurable batched training and validation loaders with Captum
  sample-wise gradients; set the initial analysis batch size to 24.
- [x] Make TracIn objective parameters explicit and reject differences from the
  completed run's saved loss configuration. Permit independent soft-skeleton
  checkpointing settings because they control memory rather than the objective.
- [x] Add exhaustive grid sampling, mode validation, and mode-aware reuse signatures.
- [x] Validate analysis soft-skeleton checkpointing and test Captum sample gradients.
- [x] Configure and verify the dedicated all-image, four-layer HRNet workflow.
- [x] Add `python -m src.analysis.verify_tracin_batching` to compare mixed-category
  loss values and complete TracIn influence matrices across batching modes.

## Known interpretation limits

The selected patches and evaluation-mode gradients are a deterministic
post-training analysis dataset rather than the historical augmented crops used
during optimization. The scores measure checkpoint-weighted selected-layer gradient
alignment with the sampled validation loss; they are not causal retraining
effects. The selected validation grid patches define the analyzed objective,
whether exhaustive or stratified; it differs from stitched full-image validation
metrics. Exhaustive sampling can substantially increase CPU gradient storage,
score matrices, and patch-pair CSV sizes.

## Verification

The layer tests compare batched gradients with per-sample autograd, verify the
sum of contributions and optimizer-group weighting, compare the final-head
result with Captum `TracInCP`, and check diagnostics add no gradient calls.
Workflow tests cover report aggregation, matching-result reuse, rejection of
changed settings, and forced recomputation. Existing checkpoint endpoint tests
remain in `tests/test_tracin_analysis.py`.

## Reuse provenance

Fold completion metadata includes a versioned input signature of the canonical run path, effective training configuration, split memberships, sampled patch metadata, source/mask content hashes, and selected checkpoint content hashes. All reusable fold signatures are validated before changing output config or provenance. Legacy summaries without this signature require recomputation with `--force` or a new output directory. Partial recomputation cannot retain incompatible unselected folds. Source hashing uses SHA-256 rather than file size or modification time.

The shared RGB decoder is also used for TracIn cache construction. HRNet exposes `decoder.conv_seg` as its final head without changing checkpoint keys. The supplied loss template uses exact one-third loci-only weights and retains strict equality checks against the saved training loss.


## Dedicated HRNet workflow

Use `tracin-hrnet/hrnetv2-w32-fcn.yaml` for training and
`tracin-hrnet/tracin-config.yaml` for analysis:

```bash
venv/bin/python -m src.train \
  --config tracin-hrnet/hrnetv2-w32-fcn.yaml

venv/bin/python -m src.analysis.tracin \
  --config tracin-hrnet/tracin-config.yaml \
  --run-dir runs/YOUR_HRNET_RUN
```

The dedicated `kfold` configuration uses all 40 currently usable images, including
the seven formerly held-out CSV test images, without changing the dataset CSV.
Five deterministic folds each contain 32 training and eight validation images;
each image is validated once, and no test membership is reserved. TracIn uses
fold-specific validation images as references.

Training runs 30 epochs with early stopping disabled. Validation runs every epoch
for the `val_loss` scheduler. Each successful fold saves epochs 1, 2, 3, 5, 8, 12,
17, 21, 25, and 30, plus `best_val_loss.pt` for trainer compatibility. Analysis
inherits the ten scheduled checkpoints with `selection: null`, `epochs: null`,
and `require_all_configured: true`; it excludes the best-val-loss file.

| Measurement | Explicit module | Saved learning-rate group |
| --- | --- | --- |
| Final classifier | `decoder.conv_seg` | decoder |
| FCN feature convolution | `decoder.convs.0.conv` | decoder |
| Final high-resolution residual convolution | `encoder.stage4.2.branches.0.3.conv2` | encoder |
| Final low-resolution residual convolution | `encoder.stage4.2.branches.3.3.conv2` | encoder |

The branch measurements select their final residual-block convolutions before
the last cross-resolution fusion, not every branch parameter.
`learning_rate_group: auto` uses the selected layer's saved optimizer-group rate
at each checkpoint, including scheduler changes. Combined and per-layer reports,
patch-pair CSVs, and caching remain enabled. Analysis uses `sampling.mode: all`.

## Soft-skeleton checkpointing in TracIn

This block is supported under `loss` in the analysis YAML and is already enabled
in `tracin-hrnet/tracin-config.yaml`:

```yaml
loss:
  soft_skeleton_checkpointing:
    enabled: true
    iterations_per_checkpoint: 10
```

It recomputes chunks of soft-skeleton operations during backward to reduce
retained activation memory. The chunk size does not replace the per-patch
iteration count or change the loss objective. It is independent of saved model
epoch checkpoints. Training may leave this setting disabled while analysis
enables it. Both dedicated configs explicitly use `loss.iterations_csv: null`.
The analysis loader requires a boolean enable flag and a positive integer chunk
size; booleans, fractions, and nonpositive values are rejected as chunk sizes.

Implementation ownership:

- `src/analysis/tracin.py` validates the analysis settings, constructs the manifest,
  and passes the analysis loss to the existing factory and `TracinAdaptiveLoss`.
- `src/losses/factory.py`, `src/losses/combined.py`, and
  `src/metrics/segmentation.py` provide the shared loss and skeleton checkpointing.
- `src/analysis/tracin_layers.py` retains the existing shared Captum gradient and
  per-layer influence engine; no separate gradient implementation was added.
- Resolved sampling mode and analysis loss settings participate in reuse
  signatures. Changing them requires a separate output directory or whole-run
  `--force` when incompatible completed results exist.

## HRNet upgrade verification (2026-10-26)

- All 29 tests in `test_tracin_analysis.py` and `test_tracin_layers.py` passed.
  Coverage includes five-fold membership, checkpoint schedule, real HRNet module
  resolution and rate groups, exhaustive/stratified deterministic membership,
  reuse invalidation, checkpointed adaptive-loss sample gradients, and combined
  versus per-layer scores with differing checkpoint learning rates.
- The workflow test uses a self-contained matching loss fixture, so independent
  root experiment YAMLs no longer need matching loss settings.
- All six tests in `test_soft_skeleton_checkpointing.py` passed.
- Actual dataset discovery verified 40 images, five 32/8/0 train/validation/test
  memberships, and inclusion of all seven former CSV test images.
- A single-patch CUDA smoke check at the configured 768×768 size computed finite
  sample gradients for all four actual HRNet layers with analysis checkpointing
  enabled and 140 skeleton iterations. Peak allocated memory was approximately
  2.90 GiB. It used a randomly initialized model without downloading pretrained
  weights; it does not establish memory requirements for analysis batch size 4
  or for complete influence matrices.
- The full suite ran 389 tests: seven failures from other experiment/holdout
  assertions and 64 errors from missing legacy YAML files remained. The focused
  TracIn tests passed in that run. These unrelated issues were left outside scope.
- No full training or complete production-run influence analysis was launched.

Repeat the focused checks with:

```bash
OMP_NUM_THREADS=1 venv/bin/python -m unittest discover -s tests -p 'test_tracin*.py'
OMP_NUM_THREADS=1 venv/bin/python -m unittest discover -s tests -p 'test_soft_skeleton_checkpointing.py'
```

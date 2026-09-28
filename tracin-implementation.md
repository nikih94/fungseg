# TracIn implementation plan

This checklist tracks implementation of post-training TracIn analysis for the
multiclass SegFormer experiment. It is intentionally kept current so unfinished
work remains explicit if implementation is interrupted.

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
- Request 24 unique patches per source in category quotas 2 background-only,
  1 inoculum-only, 3 loci-and-inoculum, and 18 loci-only. Redistribute category
  shortages to loci-only, then loci-and-inoculum, then any remaining category.
  If fewer than 24 spatial candidates exist, retain every available candidate.
- Recompute target-derived Soft-clDice iterations for each selected TracIn
  patch using the training config's margin and rounding policy.
- Use mean patch-pair influence for image-to-image and image-level aggregation,
  while also exporting raw sums and contributing counts.

## TO-DO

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
- [x] Make all TracIn loss parameters explicit and reject differences from the
  completed run's saved loss configuration.
- [x] Add `python -m src.analysis.verify_tracin_batching` to compare mixed-category
  loss values and complete TracIn influence matrices across batching modes.

## Known interpretation limits

The selected patches and evaluation-mode gradients are a deterministic
post-training analysis dataset rather than the historical augmented crops used
during optimization. The scores measure checkpoint-weighted selected-layer gradient
alignment with the sampled validation loss; they are not causal retraining
effects. Validation stratification defines the analyzed objective and differs
from full-image validation metrics.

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

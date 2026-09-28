# Astra audit: training, leave-one-out, and TracIn

Audit date: **2026-09-25**. Audited the current working tree, including existing uncommitted changes, following `AUDIT_plan.md`. The requested filename replaces the plan's `bug_reportv2.md` destination; that earlier report is preserved. Scope includes the effective `multiclass-config-segformer.yaml`, temporary `csv_kfold` overrides, model sections of all existing root YAMLs, and the requested extension to fast/nested leave-one-out and TracIn analysis. `experiments/` configurations were excluded.

**13 confirmed findings** are listed below. Severity follows the plan's 1–5 scale. Triggers matter: the severity-5 manual-split defect does **not** affect the checked CSV, CSV-kfold, or leave-one-out memberships. The automatic soft-clDice boundary defect affects an enabled computation, but its frequency and impact on this dataset's trained models were not measured. The original audit made no application fixes. The subsequent correction status is recorded below; the evidence sections retain the pre-fix observations and historical line numbers.

## Correction status — 2026-09-25

All thirteen findings now have corrections in the working tree. AST-02 was fixed previously and its boundary/count implementation is preserved. The remaining fixes also cover F-01 through F-04 in `bug_reportv2.md`.

| Finding | Correction | Main files |
| --- | --- | --- |
| AST-01 | Removed the manual split implementation, config default field, and evaluation branch; `train_val` configs fail explicitly. Evaluation shares CSV/CSV-kfold/kfold membership construction. | `src/data/folds.py`, `src/data/training_setup.py`, `src/utils/config.py`, `src/inference/val_train_set_eval.py` |
| AST-02 | Previously fixed; in-bounds erosion counts and final-target checks retained. | `src/data/soft_cldice_iterations.py`, cache/validation/TracIn consumers |
| AST-03 | Hash run identity, effective training config, memberships, sampled patch metadata, image/mask contents, and checkpoint contents. Validate completed folds before output metadata changes, including unselected folds used in aggregation. | `src/analysis/tracin.py` |
| AST-04 / F-01 | Reject duplicate stems with all conflicting paths for images, required masks, and optional masks. | `src/data/discovery.py` |
| AST-05 / F-02 | Share one RGB/TIFF decoder across direct datasets, training/validation caches, direct validation, TracIn, inference, and source-image diagnostics. | `src/utils/io.py` and decoding callers |
| AST-06 | Resize probability tensors back to the source patch footprint before edge cropping and stitching; retain binary spatial dimensions. | `src/inference/core.py` |
| AST-07 | Expose HRNet's classifier through a non-registering property and resolve head scope by module identity, preserving checkpoint keys. | `src/models/hrnet.py`, `src/analysis/tracin_layers.py` |
| AST-08 | Completed-fold resume reconstructs final aggregation without training or cache creation; completion is written after final summaries. | `src/train.py` |
| AST-09 | Normalize scalar/list/named LR floors and validate lengths, names, finiteness, and non-negativity before inner training. | `src/utils/leave_one_out.py` |
| AST-10 | Use exact one-third loci-only coefficients; preserve strict training-loss compatibility validation. | `tracin-config.yaml` |
| AST-11 / F-03 | Use shared named discovery diagnostics for required/optional exclusions and orphan masks. | `src/data/training_setup.py` |
| AST-12 | Single-fold restart removes the direct test-evaluation tree; multi-fold restart preserves completed fold directories. | `src/utils/run_resume.py` |
| AST-13 / F-04 | Correct active config inventory, quickstart, checkpoint/refinement claims, supported splits, and configurable group-holdout settings. | `README.md`, `DESCRIPTION.md`, `AGENTS.md`, `PATCHING_DESCRIPTION.md`, `leave-one-out-plan.md`, `tracin-implementation.md` |

### Compatibility and verification

Old `train_val` runs/configs must migrate to explicit CSV memberships. Existing TracIn results without input signatures must be recomputed using a new output directory or `--force`; a partial invocation must include every incompatible completed fold. TIFF inputs now use inference's high-byte conversion consistently, so previously trained models that saw the old clipped TIFF values may need retraining. AST-02's soft-clDice objective and border convention are unchanged by this correction batch. No datasets, checkpoints, or saved runs were modified.

Regression coverage includes same-size/same-timestamp file-content changes, checkpoint and normalization/membership changes rejected without altering output files, exact TIFF pixel agreement across datasets/caches/TracIn, smaller/larger inference inputs, HRNet head scope, completed-fold aggregation, single-fold cleanup, named exclusions, removed manual mode, and list/scalar/mapping LR floors. Final verification:

- **73 focused tests passed**, including the unchanged AST-02 regressions and all new regression cases. Modules: training setup, image loading/inference, TracIn analysis/layers, soft-skeleton iteration pipeline, static caches, cross-validation, train/validation evaluation, and nested LR-floor regression.
- Full requested command: `venv/bin/python -m unittest discover -s tests -p 'test_*.py'`: **314 tests; 6 failures and 38 errors**. All 38 errors are missing historical YAML fixtures. The six failures are stale refinement-enabled, nonzero-Tversky, and strain/schedule assertions against current independent experiment settings. Comparison with the AST-02 baseline found **no new failing identities**; the former TracIn workflow loss-mismatch error is resolved.
- `git diff --check` passed. Maintained README/architecture/agent-guide YAML references were checked against the files present. The AST-02 iteration-bound and skeletonizer files match the turn-start snapshot byte for byte.
- No full dataset training, pretrained weight download, or environment changes were performed. Baseline fixture/assertion reconciliation remains separate from these application fixes.

Test logs for this session: `/tmp/astra-remaining-focused-final.log` and `/tmp/astra-remaining-full-suite-final.log`.

## Findings, highest severity first

| ID | Severity | Finding | Applicability |
| --- | --- | --- | --- |
| AST-01 | 5 — Highest | Manual test sources remain in training/validation | Shared split helper; `train_val` with `test_source_ids`, inactive in audited YAMLs |
| AST-02 | 4 — Major | Automatic soft-clDice counts use the wrong border convention | Enabled static iteration calculation; edge-touching foreground |
| AST-03 | 4 — Major | TracIn reuses scores from different runs or changed inputs | Completed output directory reused with the same analysis settings |
| AST-04 | 3 — Moderate | Duplicate filename stems silently overwrite inputs | Multiple allowed files with one stem |
| AST-05 | 3 — Moderate | Training and inference decode 16-bit TIFFs differently | Supported `I;16` TIFF input; current 40 sources are RGB |
| AST-06 | 3 — Moderate | Resized inference patches are stitched at the wrong resolution | `data.image_size` differs from `patching.patch_size` |
| AST-07 | 3 — Moderate | TracIn cannot select HRNet's classifier through head scope | HRNet with default `layers: auto` or `scope: head` |
| AST-08 | 3 — Moderate | Resume cannot finish interrupted run-level aggregation | Last fold complete, final summary absent/stale |
| AST-09 | 2 — Minor | Nested policy accepts LR floor lists, then crashes after inner training | `scheduler.min_lr` list and an applicable LR reduction |
| AST-10 | 2 — Minor | Shipped TracIn loss does not match the advertised training config | Current root SegFormer and analysis YAMLs |
| AST-11 | 2 — Minor | Training discovery omits names from exclusion warnings | Dimension mismatches and orphan masks |
| AST-12 | 2 — Minor | Single-fold resume leaves obsolete test artifacts | Interrupted ordinary `csv` run |
| AST-13 | 1 — Lowest | Guides describe missing configs and inactive experiment settings | Repository map, quickstart, checkpoint and holdout descriptions |

## Confirmed findings and evidence

### AST-01 — Manual test membership overlaps development membership

**Trigger/config:** `split.mode: train_val`, nonempty `split.test_source_ids`.

**Code:** `src/data/training_setup.py:74–90` builds the train/validation split first, then attaches test sources without removing them from either development list. `run_training_stage()` consumes those training IDs at `src/train.py:565–571` and builds patches from them. Ordinary training calls evaluation without passing its resolved records (`src/train.py:1185–1187`); the evaluator then rejects non-CSV modes at `src/inference/test_evaluation.py:90–96`. Thus the built test membership is contaminated, although ordinary automatic evaluation currently fails before producing manual-split test scores.

**Expected / observed:** Test sources must be excluded before patching. For source IDs `a,v,t`, validation `v`, and test `t`, `build_splits()` returned:

```text
SplitDefinition(train_sources=['a', 't'], val_sources=['v'], test_sources=['t'])
```

This is direct train/test leakage in the supported helper. Choosing a validation source as test also leaves validation/test overlap. This was an incidental finding while reviewing the shared split implementation, not evidence of leakage in the active CSV run.

**Suggested correction:** Resolve all requested memberships together, reject validation/test conflicts, subtract test IDs from training, and pass the resolved test records into evaluation.

### AST-02 — Automatic skeleton iteration bounds disagree with the actual erosion boundary

**Fix status (2026-09-25): implemented.** Verification: 32 focused iteration/cache/TracIn tests passed; the full suite ran 301 tests with the same 6 failures and 39 errors classified below. The historical reproduction and source references below describe the audited version. The corrected helper uses only in-bounds background; cached training recalculates after crop selection and augmentation, validation recalculates after resizing, and TracIn shares the corrected calculation with versioned completion signatures. `_soft_erode()` and the soft-clDice formula are unchanged. Empty/all-foreground targets receive a zero base count plus the configured margin. CSV overrides retain precedence. Regression tests cover the reported slab, all 512 binary 3×3 masks, rotated border geometries, crop versus region bounds, augmentation, resizing, and validation/TracIn loss metadata.

**Trigger/config:** `loss.static_patch_iterations.enabled: true`, `iterations_csv: null`; enabled in the primary and leave-one-out YAMLs. Margin `10` and rounding `10` do not guarantee protection.

**Code:** `src/data/soft_cldice_iterations.py:13–20` pads the mask with background before its taxicab distance transform. In contrast, `_soft_erode()` in `src/metrics/segmentation.py:34–38` uses negative max pooling with implicit padding; the outside does not behave like zero-valued foreground input. Counts flow into training regions at `src/data/patch_cache.py:379–392`, validation targets at `:572–582`, and TracIn patches at `src/analysis/tracin.py:201–205,295`.

**Expected / observed:** The claimed exact/conservative target count must cover all useful erosions of the implemented skeletonizer. A `64×64` mask whose left 40 columns are foreground yields a required count of **19**, and a configured adjusted count of **30**. The actual target skeleton remains empty at 30 and appears at iteration **39**. At 64 iterations it has 64 pixels. A full cache/crop reproduction using a `128×128` source, patch 64, overlap 32, stride 32 retained the origin crop with the same incorrect count of 30.

Minimal numerical reproduction:

```python
import numpy as np
import torch
from src.data.soft_cldice_iterations import required_soft_skeleton_iterations
from src.metrics.segmentation import soft_skeletonize, soft_cldice_scores_from_probabilities

mask = np.zeros((64, 64), dtype=bool)
mask[:, :40] = True
target = torch.from_numpy(mask).float()[None, None]
pred = torch.zeros_like(target)
pred[:, :, :, 20:40] = 1
print(required_soft_skeleton_iterations(mask))  # 19
print(soft_skeletonize(target, 30).sum())       # 0
print(soft_skeletonize(target, 64).sum())       # 64
print(soft_cldice_scores_from_probabilities(pred, target, iterations=30))  # 1.0
print(soft_cldice_scores_from_probabilities(pred, target, iterations=64))  # 0.030303...
```

The missing target skeleton removes the sensitivity penalty and changes the differentiable objective. This can affect optimized loss and validation loss used by the plateau scheduler. It does not directly change the separate Zhang hard-clDice implementation used in the balanced monitor.

**Suggested correction:** Make the count calculation and skeletonizer use the same border convention, with explicit handling of edge-touching and all-foreground masks. Check both cached region bounds and final crop bounds before claiming a conservative count. Changing the skeletonizer itself would change the training objective and needs compatibility consideration.

### AST-03 — TracIn completion signatures omit training identity and data/checkpoint provenance

**Trigger/config:** Reuse `output.directory` for another run with identical analysis settings; or change masks, the split manifest, saved training preprocessing, or checkpoints and rerun into existing completed output.

**Code:** `analysis_signature()` at `src/analysis/tracin.py:469–475` includes only analysis settings. `analyze_fold()` returns saved CSV rows at `:693–701` before inspecting the supplied patches, memberships, or checkpoints. `run_analysis()` overwrites manifests/provenance at `:814–823`, and its later fold aggregation checks the same incomplete signature at `:832–842`. Patch-cache fingerprint validation does not validate already-computed influence scores.

**Expected / observed:** Changed training inputs must cause a provenance mismatch or recomputation. A temporary completed `fold_0` with a matching analysis signature and an `OLD_RUN` score was passed to `analyze_fold()` with a different run directory, `NEW/NEW_VAL` memberships, and no patches. It returned the old score `123` without error. The outer workflow checks that checkpoints exist, but never compares their identity with the saved scores, so two valid runs can hit the same path.

**Impact:** Scores can silently refer to another model or older targets while the newly written provenance claims the current inputs.

**Suggested correction:** Include run identity, effective training config, split membership, patch/target fingerprint, and selected checkpoint fingerprints in completion signatures. Validate these before replacing provenance or reusing any completed fold.

### AST-04 — Ambiguous stems are silently collapsed

**Trigger/config:** `data.image_extensions` admits both `same.jpg` and `same.png`, or multiple masks share a stem.

**Code:** Dictionary comprehensions at `src/data/discovery.py:24–25,55–62` overwrite earlier entries. The later leave-one-out source-ambiguity check cannot detect candidates already discarded by discovery.

**Expected / observed:** Reject or explicitly diagnose ambiguity. A temporary fixture with both image files and complete masks returned only `same.png`; every discovery diagnostic was empty. Wrong image/mask pairing is possible. Current real sources have no demonstrated collision.

**Suggested correction:** Detect stem collisions in image, required-mask, and optional-mask directories before building lookup maps. Include both paths in the error.

### AST-05 — TIFF preprocessing differs between training and inference

**Trigger/config:** Allowed `.tif`/`.tiff` image with Pillow mode `I;16`.

**Code:** Training cache (`src/data/patch_cache.py:338–339`), direct dataset (`src/data/dataset.py:159–160`), validation cache (`src/data/patch_cache.py:512–513`), and TracIn (`src/analysis/tracin.py:329–331,382–383`) convert directly to RGB. `src/inference/core.py:86–93` instead right-shifts 16-bit TIFF pixels by eight bits.

**Expected / observed:** Identical deterministic input decoding across phases. Pixels `[256,32768]` became `[255,255]` through training conversion and `[1,128]` through inference, replicated in RGB. This changes model inputs between training/validation and test/outer evaluation. All 40 current source images reported RGB mode, so this is a supported-input defect rather than a measured problem in those images.

**Suggested correction:** Use one shared, explicitly specified image loader throughout training, validation, inference, and analysis.

### AST-06 — Inference does not restore resized predictions to patch coordinates

**Trigger/config:** Non-null `data.image_size`, smaller or larger than `patching.patch_size`; primary YAML uses null.

**Code:** `src/inference/core.py:100–103` builds resizing transforms, but `:133–150` directly slices/adds model probabilities into original patch-sized regions. Full-image validation already interpolates probabilities back (`src/engine/trainer.py:1292–1299`).

**Expected / observed:** Resize probabilities to the original patch footprint before stitching. With patch size 8, image size 4, an `8×8` source, and a model producing input-sized logits, inference raises:

```text
ValueError: operands could not be broadcast together with shapes (3,8,8) (3,4,4) (3,8,8)
```

Larger model outputs can instead be cropped into the wrong spatial footprint. Shared test and leave-one-out evaluation call this inference function.

**Suggested correction:** Interpolate probabilities to `(patch_size, patch_size)` before cropping valid source extents, consistently with validation.

### AST-07 — HRNet classifier is mislabeled as decoder rather than head

**Trigger/config:** HRNet analysis with `layers: auto` or `{mode: last_n, scope: head, count: 1}`.

**Code:** `src/analysis/tracin_layers.py:58` recognizes a head only by the `segmentation_head` name. The supported HRNet adapter places its classifier at `decoder.conv_seg` (`src/models/hrnet.py:223–246`).

**Expected / observed:** Default head selection finds the final classifier. Building the root HRNet model with pretrained initialization disabled succeeds, but `resolve_layers(model, 'auto')` raises `Requested 1 layers but only 0 eligible in head.` Its actual eligible classifier is cataloged as `decoder.conv_seg`, 1,443 parameters, scope `decoder`.

**Suggested correction:** Use explicit architecture-aware classifier identification in the layer catalog. Explicit names selecting `decoder.conv_seg` provide a workaround. This is an analysis-selection issue; HRNet forward/backward smoke checks passed.

### AST-08 — A completed-fold resume skips unfinished final aggregation

**Trigger/config:** Interruption after the last `fold_metrics.csv` row/state update and before `cv_summary.json` is written, or a missing final summary on an otherwise completed run.

**Code:** The last fold is marked complete at `src/train.py:1223–1228`; root summary writes occur at `:1290–1293`. Resume returns at `:1035–1041` whenever every fold row exists, before reconstructing aggregation state or validating final summary artifacts.

**Expected / observed:** Resume must finish missing run-level outputs without retraining completed folds. A temporary one-fold run with valid required fold artifacts, a matching real-data split manifest, and no `cv_summary.json` was passed through `main()` in resume mode. It logged “nothing to resume,” marked complete, and left the summary absent.

**Suggested correction:** Distinguish fold completion from run finalization; rebuild/validate final aggregates before returning success for a completed-fold prefix.

### AST-09 — Nested LR policy fails late on a list-valued floor

**Trigger/config:** Nested mode with `scheduler.min_lr: [1e-7, 1e-6]` and at least one supported reduction before the selected final epoch. The current named mapping is unaffected.

**Code:** `src/schedulers/factory.py:36–39` passes a list through to PyTorch's scheduler. `src/utils/leave_one_out.py:46–71` accepts it, but `:101–110` treats every non-dict as one scalar and eventually calls `float(list)`.

**Expected / observed:** Normalize a list to optimizer groups or reject it during preflight. `validate_config()` accepted the fixture; four synthetic inner histories selecting epoch 3 with reduction events at epoch 1 caused `nested_policy()` to raise `TypeError: float() argument must be a string or a real number, not 'list'`. In a real run this occurs after completing inner training.

**Suggested correction:** Validate policy-replay-compatible scheduler settings before starting jobs; normalize floors through one shared helper. The documented named-floor path passed its boundary tests.

### AST-10 — The advertised matching TracIn configuration is mismatched

**Trigger/config:** Current root training YAML and unmodified `tracin-config.yaml`.

**Code/config:** Training `loss.patch_type_weights.loci_only` has three coefficients of `0.3333333333333333` (`multiclass-config-segformer.yaml:180–186`); analysis uses `0.33` (`tracin-config.yaml:41–47`). `validate_tracin_loss_matches_training()` at `src/analysis/tracin.py:149–179` correctly rejects the mismatch.

**Expected / observed:** The README's advertised matching pair should pass validation. Calling the validator with both loaded YAMLs raises `ValueError: TracIn loss settings differ from the completed run for: patch_type_weights`. The baseline end-to-end TracIn report test stops here too.

**Suggested correction:** Match analysis loss coefficients to the saved run being analyzed and remove the inaccurate universal matching claim. Do not weaken the loss-mismatch guard. Separately, the current training YAML intentionally disables explicit checkpoints; that experiment choice is not itself a bug and cannot be repaired retrospectively by an audit.

### AST-11 — Training exclusions are not named

**Trigger/config:** Invalid required dimensions, mismatched optional join masks, or masks without images.

**Code:** `src/data/training_setup.py:142–153` logs counts without the affected stems/classes; optional orphan diagnostics are not logged. Discovery contains the names, and `discovery_diagnostic_messages()` at `src/data/discovery.py:119` already formats them for evaluation.

**Expected / observed:** Repository instructions require named warnings. The training format strings omit filename placeholders, so users cannot identify excluded sources from these warnings.

**Suggested correction:** Reuse the named diagnostic formatter during shared training discovery. This also improves leave-one-out and preflight diagnostics.

### AST-12 — Single-fold restart cleanup uses a different evaluation layout

**Trigger/config:** Resume an incomplete ordinary `csv` fold after some test artifacts were written.

**Code:** `src/train.py:1165–1169,1184` stores single-fold evaluations in `<run>/test-evaluation/epoch_<n>/`. `clean_incomplete_folds()` at `src/utils/run_resume.py:73–83` removes only `<run>/test-evaluation/fold_<n>/`.

**Expected / observed:** Disposable outputs of the incomplete fold are removed. A temporary `test-evaluation/epoch_9/masks/old.png` survived `clean_incomplete_folds(run, 0, 1)`, while `fold_0` was removed. A restart can leave obsolete checkpoint folders and masks mixed with its new outputs.

**Suggested correction:** Make cleanup aware of single-fold versus multi-fold evaluation layouts, preserving completed-fold artifacts only. This finding concerns stale outputs; it does not demonstrate that the current comparison CSV reads them.

### AST-13 — Repository guides misstate current inputs and outputs

**Evidence:** `DESCRIPTION.md:7–17` and the `AGENTS.md` tree list absent root configs, including `config.yaml`; the README quickstart uses that missing default. `DESCRIPTION.md:11` claims active refinement, and its multiclass flow paragraph claims val-loss-primary selection and explicit checkpoint saving. Effective configuration instead has refinement disabled, primary `balanced`, val-loss selection disabled, and explicit saving disabled. `README.md:438` also says the SegFormer explicit schedule is enabled. `README.md:692–693` and `leave-one-out-plan.md:7–8` describe strain/40-epoch defaults; the current leave-one-out YAML selects medium/30 epochs.

**Expected / observed:** Guides must point to existing files and describe configurable capabilities accurately. These contradictions were checked against disk inventory and `load_config()`, not inferred from historical tests. The mismatched analysis-loss claim is covered by AST-10.

**Suggested correction:** Update the repository inventory and use option-level descriptions instead of copying experiment tunables. These statements remain recorded as findings; this audit adds report references without implementing their corrections.

## Coverage and outcomes

| Area | Reviewed implementation / configuration | Outcome |
| --- | --- | --- |
| Effective config | `src/utils/config.py`; primary YAML merged through `load_config()` | Three classes 0/1/2, plain MiT-B3, adaptive loss, static training/validation caches, random crop offsets and all listed train augmentations active. FIVES, training join merge, scaled context, refinement, fixed/focal/Tversky contributions, qualitative evaluation, explicit/interval/last checkpoints inactive. Disabled focal/Tversky terms do not contribute to the optimized loss. |
| Discovery and labels | `src/data/discovery.py`, `dataset.py`, `training_setup.py` | Required dimensions, stem matching, optional masks, and inoculum precedence traced. 40 usable RGB sources. AST-04/05/11 are exceptions; AST-01 is confined to manual splitting. |
| CSV and CSV-kfold | `src/data/folds.py`, `training_setup.py`, real metadata | CSV: 27 train / 6 validation / 7 test. Temporary five-fold override: validation counts 7/7/7/6/6, every development source once, seven fixed test sources, no pairwise membership overlap. Repeated membership construction is deterministic. |
| Static regions/crops | `src/data/patch_cache.py`, `src/patching/core.py` | Active region side 1152, final crop 768, anchors stride 512; bounded epoch crop randomization and fixed edge anchors traced. Filtering uses final crop targets; background quota is per source. A minimum-one background sample even at zero percent is documented policy, not a newly reported bug. Fold filtering retains source ownership. |
| Validation geometry | `src/train.py:325`, `trainer.py:_evaluate_full_images`, validation cache | Half-patch stride, final edge anchoring, probability averaging, argmax, strict non-overlapping loss subset, sample-count loss weighting, padded small images, residual strips and cache cleanup reviewed. Residual strips are intentionally excluded from patch loss while covered by stitched metrics. Existing fixtures exercise small/non-divisible images and partial batches. |
| Iteration propagation | `soft_cldice_iterations.py`, cached datasets, loss and TracIn adapters | Margin/rounding, CSV override, metadata collation and per-count grouping traced. AST-02 disproves the conservative bound for boundary-touching masks. |
| Augmentations/workers | `dataset.py`, `src/train.py:54–87,379`, trainer cleanup | Image/mask transforms share coordinates; target masks use discrete IDs. Normalize, flips, rotations, affine, brightness/contrast, gamma, CLAHE, blur and noise are constructed from active values. Worker transform reseeding and loader replacement/cleanup reviewed. No full 16-worker production run performed. |
| Adaptive loss | `src/losses/combined.py:307–561`, factory and diagnostics | Four-category CPU fixture: each fraction 0.25, finite gradients; total 1.10547483 agrees with sum of logged weighted terms within float32 rounding. Per-sample gates, absent classes, zero-weight skipping and FP32 loss computation reviewed. AST-02 is a skeleton-depth issue, separate from reduction/weighting. |
| Optimizer/scheduler/AMP | Optimizer and scheduler factories, trainer, checkpoint helper | Unique trainable optimizer membership for all four distinct root models. Plateau uses `val_loss`, steps after validation, preserves used/post-step named rates. CUDA autocast, scaling, unscale-before-clip and AdamW update passed on a small model. Fixed LR next-epoch timing and nested median/support/floor/epsilon behavior covered by tests; AST-09 is the list-valued exception. |
| Validation/monitor/stopping | `src/metrics/segmentation.py`, trainer, full-image tests | Foreground macros, per-class precision/recall, absent-mask conventions, Zhang hard-clDice, configured balanced weights, stopping warmup/delta/patience and fold-local state traced. Existing stopping tests passed. AMP-skipped updates do not advance weights; no claim that a full-scale AMP run was validated. |
| Checkpoint/evaluation/resume | `checkpoint.py`, `src/train.py`, `run_resume.py`, `test_evaluation.py` | Small CUDA checkpoint round trip preserved every parameter. Enabled balanced selection and CSV test artifacts traced, including rediscovery of optional join masks, ordinary versus join-only targets, class masks/probability PNGs/overlays, and saved summaries. AST-08/12 cover resume gaps. |
| Leave-one-out memberships | `src/data/leave_one_out.py`; real data, fast and nested, both group columns | Medium test counts AGAR 14 / MEA 5 / SNA 11 / YNA 10; strain counts IN123 7 / IN125 10 / IN183 18 / IN7 5. Complete outer exclusion and exact inner validation coverage checked. Current configuration is fast/medium, 4 jobs; nested has 20. |
| Leave-one-out stages/policies/reports | `src/leave_one_out.py`, `src/utils/leave_one_out.py`, `src/analysis/leave_one_out.py`, fixed scheduler | Policy freezes before outer evaluation; refit starts fresh with deterministic seed; no validation in refit; held-out records passed explicitly; completed stages reused. Baseline tiny CPU fast/nested workflows, ordinary-stage integration, interruptions, policy tampering, joins, and unequal group/image weighting tests passed. AST-09 and shared defects remain. Inner folds intentionally partition images, not entire remaining strains/media. |
| TracIn analysis | `tracin.py`, `tracin_layers.py`, `verify_tracin_batching.py` | Strict patch sampling, quotas, shortages, normalization, cache fingerprint, best-endpoint inclusion, per-layer LR weighting, shared gradients and image/fold aggregation traced. AST-03/07/10 plus shared AST-02/04/05 apply. Batch-size-3 verifier passed with a partial batch: zero loss difference; maximum influence difference `9.313225746e-10`. Existing shared-gradient/autograd and Captum comparison tests passed. |

### Existing root model inventory

Only five existing root YAMLs contain model sections; these form four distinct model definitions. `tracin-config.yaml` has no model section. Missing historical YAMLs were not reconstructed, and grouped experiment configs were not inspected.

| YAML(s) | Model | CPU forward/backward result with `encoder_weights: null` | Unique optimizer parameter tensors |
| --- | --- | --- | --- |
| `multiclass-config-segformer.yaml`, `leave-one-out.yaml` | SegFormer MiT-B3, refinement disabled | `(1,3,64,64)`, finite gradients | 585 |
| `multiclass-config.yaml` | U-Net++ / ResNet50 | `(1,3,64,64)`, finite gradients | 227 |
| `multiclass-config-deeplabV3+.yaml` | DeepLabV3+ / ResNet50 | `(1,3,64,64)`, finite gradients | 193 |
| `multiclass-config-HRNet.yaml` | HRNetV2-W32 / FCN | `(1,3,64,64)`, finite gradients | 920 |

Factory dispatch, pretrained initialization call paths, encoder/head wiring, normalization and output extraction were read. Actual pretrained weight loading was not exercised. Other root configs' training hyperparameters were not audited. HRNet's analysis head-scope failure is AST-07, not a forward/backward defect.

## Verification results and baseline classification

Ran the complete suite **once**:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

Result: **296 tests in 46.368 seconds; 6 failures, 39 errors**. Counts include failing subtests; they should not be subtracted to infer a passed-test count.

- **38 errors:** missing historical YAMLs: `config.yaml` (5), `config_segformer_mit_b3.yaml` (6), `multiclass-segformer-config.yaml` (8), MiT-B1 refinement (6), MiT-B2 refinement (6), MiT-B3 geometry (7). These establish a broken baseline/inventory, not 38 independent model bugs.
- **1 error:** `test_workflow_reports_reuse_and_force` rejects the actual analysis/training loss mismatch, AST-10.
- **2 failures:** tests demand refinement be enabled in the current SegFormer YAML.
- **2 failing subtests:** validation test demands positive Tversky contribution at batch sizes 1 and 8 despite its configured zero weight.
- **2 failures:** leave-one-out policy test assumes strain defaults; metadata test edits strain while current selected grouping is medium, so the expected rejection is inapplicable. The underlying grouping validations and workflow tests otherwise passed.

The YAML-specific assertions are stale relative to independent experiment choices and the repository rule against pinning tunables. No configuration was changed to appease them.

Additional checks used temporary fixtures: four-model smoke/backward/optimizer checks; four loss categories; real CSV and both leave-one-out groupings; duplicate stems; TIFF decoding; actual cached skeleton boundary reproduction; TracIn completion reuse; resize failure; nested floor replay; completed-fold resume and cleanup; CUDA AMP/update/checkpoint round trip. The supplied TracIn numerical verifier ran with batch size 3. No full training or production-run outputs were modified.

Local reproduction scripts/logs are retained for this workspace session under `/tmp`: `fungseg_astra_audit.py`, `fungseg_astra_boundary.py`, `fungseg_astra_models.py`, `fungseg_astra_resume.py`, and `fungseg-astra-{unittest,reproductions,models,resume,batching}.log`. Run scripts from the repository root with `venv/bin/python`. They use temporary artifact directories and do not install packages or request pretrained weights. The central boundary reproduction is also embedded above so the finding does not depend on temporary files.

## Verification gaps and intentional behaviors

- The full-resolution 768-pixel model, all production worker/cache combinations, pretrained checkpoint loading, and long-run GPU behavior were not exercised. No claim of an exhaustive absence of further bugs is made.
- AST-02's numerical and cache-path reproduction is confirmed, but the full real dataset was not decoded into training regions to quantify affected crops. Affine scaling can additionally change target thickness after iteration metadata is chosen; its effect remains unquantified.
- TracIn intentionally recomputes patch-local skeleton counts, as specified in `tracin-implementation.md:29–30`. With `static_patch_iterations.enabled: false` and fixed training iterations 140, the fixture still used 20 in analysis. This is a contract ambiguity about supporting fixed-iteration runs, **not counted as a confirmed bug**, because the explicit analysis plan requires recomputation. Either restrict supported runs or document this objective difference.
- TracIn `require_all_configured: true` intentionally rejects missing requested checkpoints, including configured epochs beyond the actual training budget when no best selection truncates the request. A two-epoch fixture with requested `[1,2,5]` rejected epoch 5. This strict behavior and the currently disabled explicit saving are not reported as implementation bugs.
- TracIn's numerical verifier exercises its tiny Captum reference path, while existing layer tests exercise the custom shared-gradient implementation. The selected real SegFormer Linear layer received a smoke comparison, but no tolerance-qualified whole-model influence equivalence claim is made.
- The earlier report's duplicate-stem, TIFF, warning and documentation findings remain reproducible; they were rechecked rather than assumed. Their corresponding IDs here are AST-04, AST-05, AST-11 and AST-13.

Original audit deliverable changes were limited to this report and short references in `README.md`, `DESCRIPTION.md`, and `AGENTS.md`. Other fixes remain suggestions only; the AST-02 follow-up modifies the iteration helper, cache/dataset handling, validation, TracIn signature, regression tests, and corresponding guides.

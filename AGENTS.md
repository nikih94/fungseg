# Agent Guide for `fungseg`

This file is the repository-level working agreement for coding agents. It applies to the entire repository unless a more specific `AGENTS.md` is added in a subdirectory.

## Mission and source of truth

`fungseg` is a config-driven PyTorch project for patch-based fungal-network segmentation. It supports:

- binary segmentation of one configured target (`loci` or `inoculum`); and
- multiclass segmentation with background `0`, loci `1`, and inoculum `2`.

When documentation and implementation disagree, inspect the code, active YAML configurations, and tests first. Then update the documentation in the same change. Do not preserve a stale behavior in docs merely because it appears in an older document.

## Repository structure

```text
.
├── AGENTS.md                         # agent instructions and maintenance rules
├── simple_inference/                # Standalone HRNetV2-W48 runner, requirements, guide and local model
├── README.md                         # user quickstart and operational guide
├── DESCRIPTION.md                    # architecture and module map
├── methodology.md                    # paper methodology and selected model/holdout protocols
├── PATCHING_DESCRIPTION.md           # detailed patch-generation behavior
├── FIVES_REMOVAL.md                  # removal checklist for optional FIVES training support
├── bug_reportv2.md                   # active multiclass SegFormer audit findings and coverage
├── bug_reportv2astra.md              # expanded audit findings, corrections, and verification
├── bug_reportv2astra.md              # expanded training, leave-one-out, and TracIn audit
├── leave-one-out-plan.md            # nested and fast group-holdout workflow contract
├── leave-one-out.yaml               # legacy fast SegFormer group-holdout configuration
├── leave-one-out-hrnet-medium.yaml   # HRNetV2-W48/FCN leave-one-medium-out configuration
├── leave-one-out-hrnet-strain.yaml   # matching HRNetV2-W48/FCN leave-one-strain-out configuration
├── tracin-hrnet/                     # dedicated all-image HRNet training and exhaustive TracIn configs
│   ├── hrnetv2-w32-fcn.yaml          # five folds, 30 epochs, ten scheduled checkpoints
│   └── tracin-config.yaml           # four explicit layers, fold-validation references
├── tracin-config.yaml                # post-training TracIn analysis settings
├── tracin-implementation.md          # TracIn implementation checklist
├── multiclassHRNetOCR.yaml          # HRNetV2-W40/OCR variant of the SegFormer experiment
├── multiclass-config-segformer.yaml  # matching multiclass SegFormer MiT-B3 experiment
├── fine_tuning.yaml                 # Small Cardini fine-tuning experiment settings
├── fine_tuning.md                   # Fine-tuning usage, target semantics, and artifacts
├── requirements.txt                  # runtime dependencies
├── experiments/                      # grouped training YAMLs and usage README
│   ├── hrnet-leave-one-out/          # local HRNet medium/strain sequential holdout queue
│   ├── all-model-eval/               # 16 configs under segformer, deeplabV3+, unet++, hrnet
│   └── encoder-train/                # two model baselines plus zero/equal encoder-LR variants
├── data/                             # local datasets and split metadata
├── src/                              # application code
│   ├── fine_tuning/                  # Isolated Cardini checkpoint adaptation and evaluation
│   ├── leave_one_out.py              # fast/nested group-holdout CLI and atomic stages
│   ├── data/leave_one_out.py         # metadata groups, memberships, deterministic seeds
│   ├── utils/leave_one_out.py        # frozen fast/nested refit policies
│   ├── schedulers/fixed.py           # absolute named-group LR replay
│   ├── analysis/leave_one_out.py     # explicit outer-evaluation comparisons
│   ├── run_experiments.py             # sequential experiment queue CLI
│   ├── utils/experiment_runner.py     # preflight, subprocess cleanup, queue state
│   ├── data/training_setup.py         # shared discovery, splits and epoch training loaders
│   ├── analyze_soft_skeleton_iterations.py # Soft-clDice iteration diagnostic
│   ├── build_soft_cldice_iteration_map.py # Exact per-loci-mask iteration CSV
│   ├── add_soft_cldice_iteration_margin.py # Safety-margin training CSV
│   ├── benchmark_cldice.py           # Reference Zhang CPU/CUDA diagnostic benchmark
│   ├── benchmark_cldice_patches.py   # Batched foreground-patch hard-clDice benchmark
│   ├── analysis/tracin_report.py     # CSV-first publication report CLI
│   ├── analysis/tracin_reporting/    # Table validation, aggregation, and figure rendering
│   ├── analysis/tracin.py             # Captum TracIn patch/image influence workflow
│   ├── analysis/tracin_layers.py      # Layer selection and shared-gradient influence
│   ├── analysis/model_complexity.py # Model complexity and soft-skeleton checkpoint sweep reports
│   ├── analysis/training_memory.py # Isolated real-epoch CUDA memory workers
│   ├── analysis/dataset_statistics.py # CSV split pixel and partial-edge patch statistics
│   ├── analysis/compare_experiments.py # Shared saved-metric comparisons and report CLI
│   ├── analysis/backfill_composites.py # Idempotent saved test-composite enrichment
│   ├── metrics/composite.py          # Shared validation/test composite scores and aliases
│   ├── analysis/experiment_summary.py # Nested inventory and overall tables/plots
│   ├── analysis/verify_tracin_batching.py # TracIn batch-equivalence diagnostic
│   ├── data/soft_cldice_iterations.py # Per-mask training-iteration CSV mapping
│   ├── data/sampling.py             # Patch diagnostics and inoculum-spreading batch sampler
│   ├── data/patch_cache.py           # Run-level training and fold-local validation caches
│   ├── utils/run_resume.py           # Atomic fold-resume state and cleanup helpers
│   ├── inference/                    # inference, recursive prediction, and evaluation workflows
│   ├── models/hrnet.py               # MMSeg HRNetV2-W18/W32/W40/W48 plus FCN/OCR-head adapters
│   ├── models/segformer_refinement.py # MiT-B1/B2/B3 full-resolution refinement model
│   └── ...                           # data, engine, models, patching, metrics, and utilities
├── tests/                            # unit and integration tests
│   ├── test_fine_tuning.py           # Pairing, splits, adapter, and CPU workflow tests
│   ├── test_tracin_report.py        # TracIn reporting and rendering coverage
│   ├── test_composite_metrics.py     # Composite, backfill, and balanced ranking coverage
│   ├── test_soft_skeleton_checkpointing.py # Numerical/gradient/storage/config checkpoint coverage
│   ├── test_soft_skeleton_sweep.py # Sweep isolation, partial OOM and report coverage
│   ├── test_training_memory.py      # Real-epoch memory benchmark and loader coverage
│   └── test_spread_inoculum.py       # Batch coverage, crop metadata, augmentation and config tests
├── runs/                             # standalone runs and grouped experiment results
├── outputs/                          # generated inference/diagnostic outputs
├── extract-mask.py                   # standalone mask-extraction utility
└── venv/                             # local virtual environment, if present
```

The shared experiment README and `experiments/all-model-eval/` are versioned; other local experiment groups remain ignored by Git.

Archives, historical output folders, checkpoints, generated images, `__pycache__`, and the local virtual environment are artifacts rather than application modules. Do not edit or commit generated artifacts unless the task explicitly requires it.

## Data organization

The default dataset is organized as follows:

```text
data/
├── FIVES/                  # optional training-only retinal images and masks
│   ├── Original/
│   └── Ground truth/
├── images/                 # source microscopy/macroscopy images
├── loci_masks/             # binary loci masks, matched by filename stem
├── inoculum_masks/         # binary inoculum masks, matched by filename stem
├── join_masks/             # optional sparse join-region masks, matched by filename stem
├── image_splits.csv        # filename,split assignments for train/validation/test
├── other-test-data/        # external paper image collections for inference
├── small-test/             # auxiliary local test data
└── test/                   # auxiliary local test data
```

Rules:

- Training discovery is top-level within the configured image and mask directories; matching is by filename stem, and duplicate stems are rejected with the conflicting paths.
- Binary mode uses the directory selected by `segmentation.target` and `paths.mask_dirs`.
- Multiclass mode uses only complete, dimension-matched image/loci-mask/inoculum-mask sets. Training and evaluation exclude incomplete or mismatched required sets with named warnings. Configured join masks are optional per image; valid masks can be merged into loci for training, or loaded only by CSV test evaluation for join metrics and red overlay boundaries. Absent masks leave targets unchanged and dimension-mismatched optional masks are ignored with warnings.
- `data/image_splits.csv` must contain `filename,split`. Forward-looking rows without a currently usable pair are validated, named in a warning, and ignored. Every currently usable pair must be assigned to exactly one non-empty `train`, `validation`/`val`, or `test` split. In `csv_kfold` mode, test membership remains fixed in every fold while the combined train/validation pool is partitioned for cross-validation.
- The dedicated leave-one-group-out workflow requires `filename` and a selected group column (normally `strain` or `medium`), ignores original split labels, and excludes the complete outer group before patch generation. Optional FIVES remains training-only.
- Split membership is assigned to original images, never to individual patches. Never introduce patch-level leakage between train and validation/test.
- `data/other-test-data/` is recursively processed by `src.inference.other_test_data_evaluation`; its generated results belong under its results directory and must not be treated as training data.
- `data/FIVES/` is optional auxiliary training data controlled by `data.use_fives`; it never participates in fungal splits, validation, or test evaluation.
- `data/small-test/` and `data/test/` are auxiliary local data locations, not inputs to the root multiclass runs unless a configuration explicitly points to them.

Do not commit private datasets, large archives, checkpoints, or generated masks unless the repository explicitly requires them.

## Code organization

### Entrypoints

- `src/analysis/model_complexity.py`: training-factory ImageNet model comparison; exports parameter counts, MMEngine FMA=1 FLOP estimates with uncounted operators, isolated inference CUDA peaks, and optional real-epoch training allocated/reserved CUDA peaks to `outputs/model_complexity/model_complexity.{csv,md}`. Its `--soft-skeleton-checkpoint-sweep` mode uses the exact supplied model and writes incremental `soft_skeleton_checkpoint_sweep.{csv,json,md}` in the selected output directory (recommended `outputs/soft_skeleton_checkpoint_sweep/`).
- `src/analysis/training_memory.py`: internal benchmark setup and fresh-process workers; shares the first fold’s CPU cache, reuses the trainer’s `train_one_epoch` without validation/persistence, and returns independent training peaks, synchronized epoch time, completion/throughput, loss metrics, encountered iteration histograms, effective recipe, device/software metadata, and source membership fingerprint; failed epochs retain partial measurements. Temporary files stay outside normal runs.

- `src/leave_one_out.py`: dedicated fast or nested leave-one-group-out evaluation. Uses all usable metadata images independently of original split labels, freezes policies before outer evaluation, and resumes atomic training/policy/evaluation stages. Fast mode uses configured epochs and fixed LRs with no validation; nested mode preserves inner CV and final refit.

- `src/analysis/backfill_composites.py`: enriches saved evaluation and linked summaries from saved run weights via `compare_experiments --backfill-composites`. Validate each run before atomic per-file updates; preserve checkpoint provenance and unrelated fields. Comparisons include descending `balanced_ranking.png` charts and definition provenance.

- `src/analysis/compare_experiments.py`: compares saved metrics within each config-containing folder and detects nested queues; `src/analysis/experiment_summary.py` produces current-hash latest-success overall CSV/JSON and paginated metric, score, image-distribution, and training-time plots. The queue refreshes the affected subgroup and root after each success, and all subgroups at queue end. Mixed layouts put direct-root comparisons in `comparison/direct/`.

- `src/run_experiments.py`: dispatches leave-one-group-out configs to the dedicated CLI with an exact new `--run-dir` and holdout artifact validation; `--skip-comparison` suppresses per-success and final queue reports while preserving per-run holdout reports. Also provides recursive preflight and sequential training of `experiments/<group>/` YAMLs into matching `runs/<group>/` subfolders. Invalid configs and runtime failures continue; relative-path/hash identities and completion/test artifacts govern success skipping. Queue state and snapshots preserve attempt provenance; reporting errors continue but yield a nonzero final exit code.

- `src/analysis/dataset_statistics.py`: multiclass whole-image and non-overlapping partial-edge patch statistics, including foreground-plus-background comparison across original CSV splits; writes three reports under `outputs/<project>/dataset_statistics/`.
- `src/train.py`: shared `run_training_stage` setup plus discovery, split construction, loaders, model/loss/optimizer/scheduler construction, fold execution, per-fold test evaluation and aggregation, and optional qualitative evaluation.
- `src/analysis/tracin_report.py` and `src/analysis/tracin_reporting/`: CSV-first reporting of saved combined-layer TracIn results, including ranked image influence, fold matrices, and normalized strain/medium comparisons. Outputs live under `<analysis-dir>/report/{tables,figures}/` with provenance. `tests/test_tracin_report.py` covers reporting validation, aggregation, labels, and rendering.
- `src/analysis/tracin.py`: post-training batched sample-wise selected-layer TracIn analysis using saved explicit checkpoints and split metadata, optionally accumulated through a monitor-selected best epoch into separate `tracin-analysis-<selection>/` outputs; combined scores and optional `layers/<module-name>/` diagnostics share gradients through `src/analysis/tracin_layers.py`.
- `src/analysis/verify_tracin_batching.py`: CPU diagnostic comparing adaptive loss and TracIn influence across unbatched and sample-wise-batched execution.
- `src/benchmark_cldice_patches.py`: seeded foreground-patch CPU/CUDA hard-clDice timing and per-patch equivalence artifacts.
- `src/benchmark_cldice.py`: paper-reference Zhang CPU/CUDA diagnostic timing and equivalence overlays for a prediction/target mask pair; production hard-clDice uses scikit-image on CPU.
- `src/inference/__main__.py`: single-image or non-recursive directory inference with overlapping-patch stitching.
- `src/inference/recursive_masks.py`: recursive binary/multiclass mask-only inference into a mirrored sibling directory.
- `src/inference/in_folder.py`: legacy recursive binary inference that writes masks next to source images.
- `src/inference/other_test_data_evaluation.py`: recursive inference for external paper image collections.
- `src/inference/test_evaluation.py`: CSV test-split evaluation with stitched per-image precision/recall/F1, multiclass foreground macros, and threshold/class metric artifacts (including binary `f1_by_threshold.png`).
- `src/inference/val_train_set_eval.py`: train/validation evaluation for a supplied best checkpoint, with aggregate CSV metrics and split-specific overlays.
- `src/inference/qualitative_evaluation.py`: checkpoint comparison on selected labeled crops.
- `src/visualize_fives_patches.py`: one-image diagnostic for optional FIVES center-patch geometry.

### Core packages

- `src/inference/`: shared image loading, patch prediction, stitching, output conversion, and inference/evaluation entrypoints.
- `src/data/`: discovery, source-level split logic, lazy datasets, transforms, and patch diagnostics.
- `src/patching/`: `OriginalImageRecord`, `PatchRecord`, deterministic edge-covering grids, training randomization, scaled context, resampling, and foreground filtering.
- `src/models/`: model factory, SegFormer full-resolution refinement, output normalization, and decoder normalization helpers.
- `src/losses/`: binary and multiclass loss implementations plus the loss factory; `combined.py` owns adaptive/fixed CE, categorical focal, Dice, loci-only Tversky, and soft-clDice composition with per-sample zero-weight skipping.
- `src/metrics/`: config-defined full-image composites shared by validation and test evaluation (`composite.py`), segmentation metrics (including hard-mask F1 and foreground-macro precision/recall/F1) and loss-component diagnostics.
- `src/engine/`: training/validation loop, single-pass stitched full-image validation with patch loss, per-fold early stopping, checkpointing, metric export, and TensorBoard logging.
- `src/optim/` and `src/schedulers/`: configurable optimizer and scheduler factories.
- `src/utils/`: shared source RGB decoding, experiment queue orchestration/state/process cleanup, config merging/compatibility, checkpoint I/O, serialization, logging, and reproducibility helpers.

Keep responsibilities within these boundaries. Add behavior to the appropriate package and expose it through an entrypoint only when it is an actual user workflow. Avoid putting model-specific logic in the trainer, split logic in datasets, or hard-coded paths in reusable modules.

## Development invariants

1. Configuration is the source of truth. Add new user-tunable behavior to YAML and `src/utils/config.py` defaults rather than hard-coding it in an entrypoint.
2. Preserve source-image grouping. Any new sampler, patch transform, or validation path must retain source IDs and prevent data leakage.
3. Keep binary and multiclass semantics explicit. Binary models use one sigmoid output and thresholding; multiclass models use three class logits, softmax, and argmax. Do not silently apply binary threshold logic to multiclass outputs.
4. Preserve deterministic geometry. Stitched full-image validation, test evaluation, and inference must cover edges and average overlapping predictions consistently.
5. Use the existing factories for models, losses, optimizers, and schedulers. When adding a supported option, update the relevant factory, configuration example, tests, and docs together.
6. Treat each checked-in experiment YAML as an independent source of truth. Tests may enforce shared pipeline semantics such as multiclass class IDs, output shape, and monitor availability, but must not require tunable patching, augmentation, loss, optimizer, scheduler, or training values to match another experiment. Architecture guides document option behavior; exact experiment values belong in the active YAML.
7. Keep masks and predictions shape-safe. Check image/mask dimensions at discovery or evaluation boundaries and preserve class IDs or binary encoding when saving outputs.
8. Prefer small, composable functions with type hints and `pathlib.Path`. Keep entrypoints thin and make reusable behavior testable without requiring a full training run.
9. Avoid unnecessary dependencies. If a dependency is required at runtime, add it to `requirements.txt` and document why.
10. Do not change user data, runs, outputs, checkpoints, or environment files as part of a code change unless that mutation is explicitly requested.

## Standard workflow for agents

Before editing:

1. Read this file and the relevant section of `README.md`, `DESCRIPTION.md`, or `PATCHING_DESCRIPTION.md`.
2. Inspect the active configuration and the implementation that owns the behavior.
3. Search for callers, tests, output names, and documentation references before renaming or removing anything.
4. Check the working tree and preserve unrelated user changes.

While editing:

- Make the smallest coherent change that satisfies the task.
- Reuse existing helpers and conventions before adding parallel implementations.
- Update tests for changed behavior, especially for split logic, patch geometry, output encoding, configuration compatibility, and multiclass behavior.
- Keep generated files out of the patch.

After editing:

```bash
venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

Also run focused tests or lightweight module checks relevant to the change. Do not launch a full training run unless requested or necessary for verification. Review the final diff for stale names, hard-coded run timestamps, undocumented files, and accidental generated artifacts.

## Documentation synchronization policy

Documentation is part of the implementation contract. Every code, config, data-layout, CLI, output, or repository-structure change must include the corresponding documentation update in the same change.

Use these ownership rules:

- `README.md`: user-facing commands, supported workflows, data setup, configuration behavior, model/loss choices, and output usage.
- `DESCRIPTION.md`: architecture, module responsibilities, data flow, ownership boundaries, and run-artifact structure.
- `PATCHING_DESCRIPTION.md`: patch size/stride/overlap, edge coverage, offsets, scaled context, resampling, foreground filtering, phase behavior, and patch diagnostics.
- `FIVES_REMOVAL.md`: complete removal checklist for optional FIVES support; update it when that support's integration points change.
- `AGENTS.md`: repository tree, data organization, development invariants, workflow, and documentation-maintenance rules.

Mandatory synchronization checklist:

- If a file, directory, module, entrypoint, config, or output location is added, removed, renamed, or repurposed, update the repository tree and relevant descriptions in `AGENTS.md` and `DESCRIPTION.md`.
- If a CLI flag, config key, model, loss, split mode, output artifact, or data requirement changes, update `README.md` and the owning architecture/patching guide.
- If patch construction or filtering changes, update `PATCHING_DESCRIPTION.md` and its references in `README.md`/`DESCRIPTION.md`.
- Remove obsolete commands, filenames, hard-coded run examples, and claims about behavior that no longer exists.
- Keep links and command examples pointing to files that actually exist. The canonical patching filename is `PATCHING_DESCRIPTION.md`.
- Do not mirror tunable YAML values in architecture guides unless an example is explicitly illustrative; changing only an experiment parameter does not require a documentation edit.
- Do not finish a structural change while `AGENTS.md` still describes the old repository layout. The structure section must be updated in the same change.

At the end of every task, search the documentation for the old name or behavior and verify that the documented tree, commands, and outputs match the current repository.

## Handoff expectations

Final reports should state:

- what changed and which files were touched;
- what verification was run and its result;
- any known limitations or intentionally unchanged compatibility paths; and
- any user action still required.

### Inoculum-spreading maintenance

`data.spread_inoculum` is a multiclass, model-independent training-only option; `enabled` and `allow_repetition` default to false. Preserve all retained epoch crops when `data.drop_last` is false; when true, pack full batches and omit at most one incomplete batch. Classify inoculum from final crop masks and use only current-fold sources. Repetition must cover every emitted batch when inoculum is available, and diagnostics must report dropped sample entries. Repetition can extend epochs; absent inoculum warns and falls back to ordinary batching. Both cached/direct datasets share inoculum-preserving augmentation retries and deterministic fallback in `dataset.py`. FIVES indices count as non-inoculum. Keep README, PATCHING_DESCRIPTION, and DESCRIPTION synchronized with sampler and augmentation behavior.

### Cardini fine-tuning maintenance

`src/fine_tuning/` is an isolated experiment configured by `fine_tuning.yaml` and documented in `fine_tuning.md`. Preserve whole-image splits, direct skeleton targets, and loci-versus-rest semantics. Reuse shared training/inference helpers without changing ordinary workflows. Save unwrapped checkpoint keys and distinguish the adapter task configuration from the original-head inference configuration. Artifacts belong in unique `runs/fine_tuning/` directories; source data and runs remain untouched.

Fine-tuning foreground filtering and soft-clDice weight/iterations are explicit local settings. Keep their semantics synchronized in fine_tuning.md, README, DESCRIPTION, and PATCHING_DESCRIPTION; do not restore source iteration CSVs or automatic iteration policies in this workflow.

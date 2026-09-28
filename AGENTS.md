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
├── README.md                         # user quickstart and operational guide
├── DESCRIPTION.md                    # architecture and module map
├── PATCHING_DESCRIPTION.md           # detailed patch-generation behavior
├── FIVES_REMOVAL.md                  # removal checklist for optional FIVES training support
├── bug_reportv2.md                   # active multiclass SegFormer audit findings and coverage
├── bug_reportv2astra.md              # expanded audit findings, corrections, and verification
├── bug_reportv2astra.md              # expanded training, leave-one-out, and TracIn audit
├── leave-one-out-plan.md            # nested and fast group-holdout workflow contract
├── leave-one-out.yaml               # fast SegFormer group-holdout configuration
├── tracin-config.yaml                # post-training TracIn analysis settings
├── tracin-implementation.md          # TracIn implementation checklist
├── multiclass-config.yaml            # multiclass U-Net++/ResNet50 experiment
├── multiclass-config-HRNet.yaml      # matching multiclass HRNetV2-W32 experiment
├── multiclass-config-deeplabV3+.yaml # matching multiclass DeepLabV3+/ResNet50 experiment
├── multiclassHRNetOCR.yaml          # HRNetV2-W40/OCR variant of the SegFormer experiment
├── multiclass-config-segformer.yaml  # matching multiclass SegFormer MiT-B3 experiment
├── requirements.txt                  # runtime dependencies
├── experiments/                      # grouped training YAMLs and usage README
│   └── encoder-train/                # two model baselines plus zero/equal encoder-LR variants
├── data/                             # local datasets and split metadata
├── src/                              # application code
│   ├── leave_one_out.py              # fast/nested group-holdout CLI and atomic stages
│   ├── data/leave_one_out.py         # metadata groups, memberships, deterministic seeds
│   ├── utils/leave_one_out.py        # frozen fast/nested refit policies
│   ├── schedulers/fixed.py           # absolute named-group LR replay
│   ├── analysis/leave_one_out.py     # explicit outer-evaluation comparisons
│   ├── run_experiments.py             # sequential experiment queue CLI
│   ├── utils/experiment_runner.py     # preflight, subprocess cleanup, queue state
│   ├── data/training_setup.py         # shared discovery, metadata and split setup
│   ├── analyze_soft_skeleton_iterations.py # Soft-clDice iteration diagnostic
│   ├── build_soft_cldice_iteration_map.py # Exact per-loci-mask iteration CSV
│   ├── add_soft_cldice_iteration_margin.py # Safety-margin training CSV
│   ├── benchmark_cldice.py           # Reference Zhang CPU/CUDA diagnostic benchmark
│   ├── benchmark_cldice_patches.py   # Batched foreground-patch hard-clDice benchmark
│   ├── analysis/tracin.py             # Captum TracIn patch/image influence workflow
│   ├── analysis/tracin_layers.py      # Layer selection and shared-gradient influence
│   ├── analysis/model_complexity.py # Factory model parameter/FLOP/inference VRAM reports
│   ├── analysis/dataset_statistics.py # CSV split pixel and partial-edge patch statistics
│   ├── analysis/compare_experiments.py # Saved-metric group comparisons and plots
│   ├── analysis/verify_tracin_batching.py # TracIn batch-equivalence diagnostic
│   ├── data/soft_cldice_iterations.py # Per-mask training-iteration CSV mapping
│   ├── data/patch_cache.py           # Run-level training and fold-local validation caches
│   ├── utils/run_resume.py           # Atomic fold-resume state and cleanup helpers
│   ├── inference/                    # inference, recursive prediction, and evaluation workflows
│   ├── models/hrnet.py               # MMSeg HRNetV2-W18/W32/W40/W48 plus FCN/OCR-head adapters
│   ├── models/segformer_refinement.py # MiT-B1/B2/B3 full-resolution refinement model
│   └── ...                           # data, engine, models, patching, metrics, and utilities
├── tests/                            # unit and integration tests
├── runs/                             # standalone runs and grouped experiment results
├── outputs/                          # generated inference/diagnostic outputs
├── extract-mask.py                   # standalone mask-extraction utility
└── venv/                             # local virtual environment, if present
```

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

- `src/analysis/model_complexity.py`: training-factory ImageNet model comparison; exports parameter counts, MMEngine FMA=1 FLOP estimates with uncounted operators, and isolated inference CUDA peaks to `outputs/model_complexity/model_complexity.{csv,md}`.

- `src/leave_one_out.py`: dedicated fast or nested leave-one-group-out evaluation. Uses all usable metadata images independently of original split labels, freezes policies before outer evaluation, and resumes atomic training/policy/evaluation stages. Fast mode uses configured epochs and fixed LRs with no validation; nested mode preserves inner CV and final refit.

- `src/analysis/compare_experiments.py`: compares completed immediate-child runs from saved metrics and writes plots, `summary.csv`, and `report.json` under `<group>/comparison/`; the experiment queue refreshes these after each success and at queue end.

- `src/run_experiments.py`: preflight and sequential training of `experiments/<group>/` YAMLs into `runs/<group>/`, with runtime-failure continuation and recorded-success skipping.

- `src/analysis/dataset_statistics.py`: multiclass whole-image and non-overlapping partial-edge patch statistics, including foreground-plus-background comparison across original CSV splits; writes three reports under `outputs/<project>/dataset_statistics/`.
- `src/train.py`: shared `run_training_stage` setup plus discovery, split construction, loaders, model/loss/optimizer/scheduler construction, fold execution, per-fold test evaluation and aggregation, and optional qualitative evaluation.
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
- `src/metrics/`: segmentation metrics (including hard-mask F1 and foreground-macro precision/recall/F1) and loss-component diagnostics.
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

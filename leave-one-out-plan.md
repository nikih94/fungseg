# Leave-one-group-out evaluation: nested and fast


The queue dispatches `split.mode: leave_one_group_out` configs to `src.leave_one_out` automatically, with holdout-specific preflight and completion checks. Use the local `experiments/hrnet-leave-one-out/` group to run medium then strain sequentially:

```bash
venv/bin/python -m src.run_experiments hrnet-leave-one-out --skip-comparison --validate-only
venv/bin/python -m src.run_experiments hrnet-leave-one-out --skip-comparison
```

`--skip-comparison` suppresses queue comparisons both after each success and at queue end. Each leave-one-out run still produces its own outer-group evaluation reports. A completed holdout run is checked using its manifest, completed stages, refit checkpoints, and held-out image metrics instead of `cv_summary.json`. Failed queue attempts restart in fresh directories; manual stage resume remains available through `src.leave_one_out --resume-run`. The dedicated CLI also accepts `--run-dir` for a new exact destination, mutually exclusive with `--resume-run`.

The HRNet holdout recipes enable `loss.soft_skeleton_checkpointing` to reduce soft-clDice activation memory through recomputation, preserving the loss and batch size. Per-crop iteration counts can exceed the base iteration count, so successful dataset preflight does not guarantee that every training batch fits GPU memory.

## Implemented modes and default configuration

The nested workflow below is retained in full. The current HRNetV2-W48/FCN recipes
are `leave-one-out-hrnet-medium.yaml` and `leave-one-out-hrnet-strain.yaml`, initialized
from the all-model-eval W48 configuration while retaining the existing holdout policy.
They differ only in `split.group_column` and default to `leave_one_out.mode: fast`.
`train.epochs` sets the training budget. The original `leave-one-out.yaml` remains
the legacy SegFormer recipe and the CLI fallback.
Changing the mode to `nested` enables the original workflow; an omitted mode also
defaults to `nested`. Use `strain` to hold out strains or `medium` to hold out media.

Both modes use all usable metadata images, ignore original split labels, exclude
each complete outer group, initialize fresh ImageNet-pretrained models, and reuse
ordinary patching, augmentation, losses, caching, inference, and join-mask behavior.
Previously trained model weights and optimizer state are never reused.

## Fast workflow

For each outer group, freeze a policy from the configured epoch count and supplied
LR schedule, train once on every remaining image, save `refit/final.pt`, and evaluate
that checkpoint once on the held-out group. No inner folds, validation data,
validation metrics, early stopping, or validation-selected checkpoints are created.
With four groups this requires four training jobs instead of twenty.

Illustrative schedule (consult the active YAML for experiment values):

```yaml
leave_one_out:
  mode: fast
  fast:
    lr_schedule:
      - start_epoch: 1
        encoder_lr: 0.00001
        decoder_lr: 0.0001
      - start_epoch: 27
        encoder_lr: 0.000005
        decoder_lr: 0.00005
      - start_epoch: 39
        encoder_lr: 0.0000025
        decoder_lr: 0.000025
```

These are the rates used during epochs 1–26, 27–38, and 39 onward respectively.
The supplied `fold` column is provenance, not an inner-fold request; logged `lr`
is the decoder-rate compatibility alias. `train.epochs` alone determines duration.
Shorter budgets use the schedule prefix; longer budgets retain the final rates.
Schedule entries must begin at 1, have strictly increasing positive integer start
epochs, match optimizer groups, use positive finite rates, and start at the optimizer's
configured rates. Scalar optimizers can use `lr` instead of encoder/decoder keys.

Fast mode ignores `cv`, epoch-selection and LR-aggregation settings, the copied
plateau scheduler, and inner-checkpoint evaluation. The YAML retains those settings
so a single mode change enables nested training. Fixed replay is available through
the scheduler factory and preserves per-epoch/checkpoint LR metadata. Refit mode is
explicit in the shared trainer; ordinary training retains validation requirements.

Fast artifacts reuse the nested `policy/`, `refit/`, and `comparison/` layout below,
but omit `inner/` and mean-validation-curve files. Frozen policy records the mode,
epoch count, named rates, memberships, seed, and user-supplied previous-training
provenance. Fast comparisons contain only final-model scores, group-weighted means,
and pooled per-image means, with no invented inner-model statistics.

## Shared lifecycle and implementation ownership

The dedicated CLI supports `--config`, `--validate-only`, and `--resume-run` as shown
below. Validation-only reports jobs, group image counts, and the applicable policy
without creating a run. Configuration and metadata are saved alongside exact
memberships and seeds. Each completed training, policy, or evaluation stage writes
`stage_result.json` before atomic completion in `run_state.json`. Resume verifies
configuration/metadata signatures, memberships, required outputs, and frozen policy;
completed stages are reused and interrupted training restarts at epoch 1 with its
recorded seed. Final outer evaluation is required in both modes.

- `src/leave_one_out.py`: CLI and atomic stage orchestration.
- `src/data/leave_one_out.py`: grouping metadata, source memberships, stable seeds.
- `src/utils/leave_one_out.py`: validation and frozen fast/nested policies.
- `src/train.py::run_training_stage`: shared ordinary/inner/refit training setup.
- `src/schedulers/fixed.py`: named absolute LR replay, stepped after each epoch.
- `src/analysis/leave_one_out.py`: reports from explicit outer evaluations.

In addition to the original validation checklist below, test the configured per-epoch
rates, schedule boundaries, shorter/longer budgets, invalid schedules, fast-mode
independence from inner-fold count, absence of validation, fresh model creation,
final checkpoints, mode-aware reports, policy verification, and tiny CPU end-to-end
runs for both modes. Retain an ordinary-training integration regression test.

## Nested workflow

The retained nested configuration is:

```yaml
split:
  mode: leave_one_group_out
  csv_path: data/image_splits.csv
  group_column: strain
cv:
  n_splits: 4
  shuffle_groups: true
  random_state: 42
early_stopping:
  enabled: false
  monitor: balanced
  mode: max
  patience: 8
  min_delta: 0.001
  start_epoch: 8
leave_one_out:
  mode: nested
  epoch_selection:
    monitor: balanced
    mode: max
  lr_schedule:
    aggregation: median
    minimum_fold_fraction: 0.75
  evaluate_inner_checkpoints: true
```

### CLI and splitting

```bash
venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-medium.yaml --validate-only
venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-strain.yaml --validate-only
venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-medium.yaml
venv/bin/python -m src.leave_one_out --config leave-one-out-hrnet-strain.yaml
venv/bin/python -m src.leave_one_out --resume-run <run-directory>
```

- Match metadata by filename stem with existing required image/mask dimension checks.
  Require nonempty selected group values, unique metadata assignments, assignments
  for every usable image, and at least two groups. Warn about unavailable CSV images.
- Trim surrounding whitespace without changing spelling. Process groups in sorted
  order and use safe, collision-resistant directory names.
- Exclude the whole outer group. Partition the development sources into shuffled,
  non-stratified inner folds before patch generation, using the existing round-robin
  fold builder. Reject development pools smaller than the inner fold count.
- Persist exact outer/inner membership and seeds. Derive stage seeds by stable hash
  of configured seed, group identity, and stage/fold identity.
- Share ordinary training setup, factories, patching, optional auxiliary FIVES,
  caches, cleanup, and artifact writing. Training caches exclude held-out images;
  each inner validation cache includes only its own validation sources.

### Inner training and policy derivation

Train each inner model for the full configured epoch budget, with early stopping
disabled. Keep ReduceLROnPlateau on `val_loss` and checkpoint selection on full-image
`val_balanced`. Store every epoch's metrics, best balanced checkpoint and epoch,
and actual LR reduction events with named rates before/after scheduler stepping.
Do not automatically evaluate outer data during inner training.

For every completed validation epoch, compute the arithmetic mean across all inner
folds with equal fold weights. Require all observations; do not interpolate or
average incomplete epochs. Select the highest mean, breaking ties toward the earliest
epoch. Save the mean curve, population standard deviation, and contributing count.

Number actual LR reductions chronologically in each inner fold. Include ordinal k
only with support from `ceil(minimum_fold_fraction * n_splits)` folds (three of four
for the supplied settings). Use the median observed reduction epoch rounded upward.
Apply reductions at the end of that epoch, affecting the next epoch. Discard events
at or after the selected final epoch. Preserve multiple reductions at the same
epoch, applying factor, named minimum rates, and epsilon successively. Retain initial
rates if none qualify. Save source events, support, aggregated events, and expanded
per-epoch rates in the frozen policy.

Initialize a fresh model with the same configured ImageNet initialization policy
and a new optimizer. Refit on all development images for exactly the selected epoch
count, without validation, early stopping, or validation-selected checkpoints. Save
training history and `final.pt` with the fixed schedule's normal LR metadata.

### Outer evaluation and comparisons

Freeze the policy before any outer evaluation. Optionally evaluate each inner best
balanced checkpoint once, then evaluate the final refit once after training. Scores
are reporting inputs only and never select the policy or model.

Explicit outer record evaluation retains the ordinary optional join-mask checks,
inference, masks, probabilities, overlays, metrics, and plots. CSV-based evaluation
remains the ordinary default.

```text
<run>/
  config.yaml
  metadata.csv
  split_manifest.json
  run_state.json
  outer_groups/<group>/
    inner/fold_<n>/
      metrics.csv, metrics.json, lr_reductions.csv, lr_reductions.json
      best_balanced.pt, stage_result.json
      test-evaluation/
    policy/
      mean_validation_curve.csv, mean_validation_curve.png
      refit_policy.json, fixed_lr_schedule.csv, stage_result.json
    refit/
      metrics.csv, metrics.json, final.pt, stage_result.json
      test-evaluation/
    comparison/
  comparison/
```

Training directories retain normal checkpoint manifests, TensorBoard and patch
statistics. Evaluations contain their own stage result. Comparison outputs are
`summary.csv`, `per_image_comparison.csv`, `report.json`, metric-comparison plots,
and separate training/validation loss plots.

Compare individual inner models, their mean and population standard deviation,
and the final model per outer group. Include checkpoint epochs, image counts,
training durations, and per-image differences. Root comparisons report equal-weight
group averages and pooled per-image averages. Average inner model scores per image
before pooling so each image receives equal weight; this is not a prediction ensemble.
Reuse existing comparison formatting/plotting helpers.

### Validation and documentation

Test both group columns, deterministic membership, metadata errors, exact inner
validation coverage, and full outer-group exclusion. Test complete mean curves,
earliest ties, missing observations, and independence from outer scores. Test LR
event detection, required support, median rounding, duplicate epochs, minimum rates,
epsilon, and next-epoch timing. Verify fresh initialization, exact duration, absent
validation in refit, final checkpoint creation, explicit-record evaluation and its
artifacts, one evaluation per model, unequal-size group/image aggregation, interrupted
stage restart, completed-stage reuse, and tiny end-to-end execution.

Run focused tests and the repository unittest suite, distinguishing pre-existing
failures from regressions. No full SegFormer training is required for verification.
Keep README, architecture, agent guide, and affected patching/FIVES integration
references synchronized. Preserve ordinary CSV/CV workflows, independent experiment
configs, user data, and unrelated working-tree changes.

Nested `scheduler.min_lr` supports a scalar, a mapping matching the optimizer group names, or a list in optimizer order (encoder, decoder for differential rates). Floors must be finite and non-negative, and list lengths and mapping names are checked before inner training.

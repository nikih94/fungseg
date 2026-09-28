  # Audit active training behavior and write bug_reportv2.md

  ## Objective and boundaries

  Inspect the code used by multiclass-config-segformer.yaml in depth, reproduce defects where practical, and create a concise report at
  the repository root.

  - Audit the current working tree, including existing uncommitted changes.
  - Treat the effective configuration after default merging as the starting point. Distinguish active features from disabled settings
    and unused parameters.

  - Review both the currently selected csv split and the explicitly requested csv_kfold variant, using temporary configuration
    overrides.

  - For other root-level YAML files only, review their model sections and the associated implementations. Exclude experiments/
    configurations.

  - Produce findings rather than implement fixes. Preserve application code, configuration values, datasets, environments, checkpoints,
    and existing outputs.

  ## Detailed inspection

  Trace the primary configuration from loading through training, checkpoint selection, test evaluation, and saved results. Record the
  relevant config keys and implementation locations in a coverage checklist.

  ### Configuration, discovery, and splits

  - Verify default merging, validation, effective parameter values, and whether active settings reach the intended code.
  - Check image/mask discovery, filename matching, dimension validation, multiclass IDs, and inoculum overlap precedence.
  - Review CSV assignment validation, duplicates, missing and unavailable sources, and deterministic source ordering.
  - For csv_kfold, verify that test membership remains fixed, the train/validation pool is partitioned correctly, and each pooled
    source appears in validation exactly once.

  - Check image-level separation throughout patching and caching, including whether cached targets or metadata can cross a fold
    boundary incorrectly.

  ### Patches, caches, and augmentation

  - Inspect static training-region construction, epoch-specific crop selection, edge anchoring, padding, stride/overlap interpretation,
    foreground filtering, and background sampling.

  - Verify static validation-cache construction, source membership, reuse, cleanup, and agreement with the intended validation
    geometry.

  - Check automatic per-region soft-clDice iteration counts, safety margins, rounding, and propagation to batches.
  - Review image and mask resampling, class preservation, image/mask alignment, normalization, and every enabled augmentation.
  - Check seed propagation, randomness across epochs and workers, worker lifecycle, partial batches, and cache/resource cleanup.

  ### Model, loss, and optimization

  - Trace SegFormer MiT-B3 construction, ImageNet initialization, encoder/decoder outputs, channel counts, resolution, output
    normalization, and disabled-refinement handling.

  - Inspect adaptive CE, class Dice, and loci soft-clDice composition for each patch category: background-only, inoculum-only, loci-
    only, and both foreground classes.

  - Verify absent-class behavior, zero-weight skipping, reduction across samples, gradient flow, numerical stability, and agreement
    between logged loss components and the optimized loss.

  - Verify that fixed-weight, focal, and Tversky settings do not affect this adaptive configuration when their terms are inactive.
  - Review AdamW parameter grouping for missing or duplicated trainable parameters, encoder/decoder rates, and weight decay.
  - Check mixed precision, gradient scaling, clipping order, skipped optimizer updates, and nonfinite-value handling.
  - Inspect plateau-scheduler monitor selection, step timing, patience, thresholds, named LR floors, and checkpoint LR metadata.

  ### Validation, stopping, checkpoints, and evaluation

  - Verify full-image patch coverage, overlapping-probability averaging, and multiclass argmax conversion.
  - Check the non-overlapping validation-loss subset, padding and partial-edge behavior, weighting across batches, and reuse of
    predictions.

  - Verify class and macro metrics, empty-mask conventions, hard-clDice, and the balanced monitor.
  - Inspect early-stopping warmup, improvement thresholds, patience counting, fold-local state, and interaction with scheduling and
    checkpoint updates.

  - Check best-checkpoint selection, save/load fidelity, fold summaries, resume behavior, and aggregation across folds.
  - Follow enabled test evaluation through optional join-mask discovery, metrics, masks, probability files, overlays, and saved
    summaries.

  Review disabled workflows only far enough to establish that they do not inadvertently affect the active run. Leave-one-out
  orchestration, FIVES, qualitative evaluation, and TracIn analysis are outside the deep audit, except for shared code or checkpoint
  metadata used by this config.

  ### Other root configs: model-only review

  Inventory all existing root YAMLs with model sections and group identical model definitions to avoid duplicate work. The current
  distinct models include SegFormer MiT-B3, HRNetV2-W32, DeepLabV3+/ResNet50, and U-Net++/ResNet50.

  Inspect factory dispatch, model arguments, pretrained-weight loading, encoder/head wiring, normalization, optional model subsections,
  output shapes, trainable parameters, and forward/backward behavior. Do not investigate those configs’ losses, splits, schedules, or
  other training settings.

  ## Verification and evidence

  - Run the repository unittest suite once to establish the current baseline, then use focused existing tests and small synthetic
    reproductions for suspected defects.

  - Exercise loss patch categories, small and non-divisible image sizes, unequal fold sizes, empty classes, partial batches, LR
    reductions, stopping boundaries, and checkpoint round trips.

  - Use CPU fixtures first. Use short CUDA checks for mixed precision and relevant model behavior if local hardware and dependencies
    permit.

  - Do not launch full training, install dependencies, or download weights. Record unavailable verification explicitly.
  - Keep temporary reproduction scripts and artifacts outside the repository’s training data and output directories.
  - Confirm findings through a reproducible failure or a precise, demonstrably incorrect code path. Do not label a hypothesis as a
    confirmed bug.

  - Separate stale tests, missing historical configs, and intentional experiment choices from implementation defects. Existing test
    failures are evidence to investigate, not automatic bug entries.

  ## Report format and completion criteria

  Create bug_reportv2.md with a brief scope statement, a findings table sorted by descending severity, compact details for each
  finding, and a verification/coverage summary.

  Use this severity scale:

   Severity        Meaning
  ━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   5 — Highest     Data loss, train/test leakage, or a systemic defect that invalidates reported results.
  ──────────────  ──────────────────────────────────────────────────────────────────────────────────────────────────────────
   4 — Major       Supported training/evaluation is blocked or a central computation produces materially incorrect results.
  ──────────────  ──────────────────────────────────────────────────────────────────────────────────────────────────────────
   3 — Moderate    Incorrect behavior under a specific supported condition, with meaningful impact.
  ──────────────  ──────────────────────────────────────────────────────────────────────────────────────────────────────────
   2 — Minor       Limited reporting, performance, resource-management, or usability defect.
  ──────────────  ──────────────────────────────────────────────────────────────────────────────────────────────────────────
   1 — Lowest      Small inconsistency or documentation issue with little effect on results.

  Each confirmed finding must contain:

  - Stable ID, short title, and severity 1–5.
  - A short description of the trigger, incorrect behavior, and impact.
  - Relevant config keys and source-file line references.
  - Expected versus observed behavior.
  - Minimal reproduction or concrete code evidence.
  - A brief suggested correction, without applying it.

  Keep unresolved suspicions in a separate, clearly labeled verification-gaps section, without confirmed-bug severity ratings.
  Consolidate duplicate symptoms under their shared cause.

  Finish only when every primary audit area and every distinct root model has a recorded review outcome, all findings have supporting
  evidence, and test limitations are documented. If no confirmed bugs are found, state that explicitly. Add brief report references to
  the repository and architecture guides as required by the repository’s documentation policy.
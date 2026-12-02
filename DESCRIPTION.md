# Repository Description

This repository contains a config-driven PyTorch segmentation pipeline. The main workflow discovers source images and masks, creates image-grouped patch records, trains a selected model, evaluates stitched full images, and stores auditable run artifacts.

## Repository map

- [simple_inference/](simple_inference/README.md) contains the portable HRNetV2-W48 inference CLI, requirements and local TorchScript export. The standalone runtime handles RGB decoding, normalization, overlapping patch prediction and class mask or probability TIFF output.

- `experiments/hrnet-leave-one-out/`: local medium/strain HRNet holdout queue configs; other local groups remain ignored by Git.

- [methodology.md](methodology.md): paper-oriented snapshot of the shared SegFormer-config training methodology, simplified and detailed patch sampling, CSV/CSV-k-fold splits, four selected model implementations, and planned strain/medium holdout protocols; contains no results.

- `multiclassHRNetOCR.yaml`: HRNetV2-W40/OCR experiment initialized from the SegFormer YAML with only the model section replaced.

- `experiments/all-model-eval/unet++/unetplusplus-resnet50.yaml`: loci/inoculum multiclass U-Net++/ResNet50 experiment.
- `experiments/all-model-eval/hrnet/hrnetv2-w32-fcn.yaml`: matching loci/inoculum multiclass HRNetV2-W32/FCN experiment with ImageNet backbone weights.
- `experiments/all-model-eval/deeplabV3+/deeplabv3plus-resnet50.yaml`: matching loci/inoculum multiclass DeepLabV3+/ResNet50 experiment with ImageNet encoder weights.
- `multiclass-config-segformer.yaml`: matching loci/inoculum multiclass experiment with optional full-resolution refinement support on SegFormer MiT-B3.
- `leave-one-out-hrnet-medium.yaml` and `leave-one-out-hrnet-strain.yaml`: standalone HRNetV2-W48/FCN holdout recipes initialized from the all-model-eval W48 experiment, retaining fast leave-one-out policy and optional nested inner CV; only `split.group_column` differs between the pair.
- `leave-one-out.yaml`: legacy fast SegFormer group-holdout configuration and CLI fallback; switch its mode to enable nested inner CV.
- `leave-one-out-plan.md`: shared contract for fast and nested group-holdout evaluation.
- `tracin-hrnet/`: dedicated all-image five-fold HRNetV2-W32/FCN training (`hrnetv2-w32-fcn.yaml`) and matching exhaustive four-layer analysis (`tracin-config.yaml`); ten scheduled checkpoints plus a compatibility best-val-loss file per fold, with only scheduled files analyzed. Fold validation images supply references; no test split is reserved.
- `tracin-config.yaml`: post-training TracIn batching, explicit loss, sampling, checkpoint, cache, and output settings.
- `tracin-implementation.md`: TracIn implementation checklist and interpretation decisions.
- `FIVES_REMOVAL.md`: removal checklist for optional FIVES training support.
- `bug_reportv2.md`: audit findings and verification coverage for the active multiclass SegFormer training workflow.
- `bug_reportv2astra.md`: expanded audit findings and verification coverage for training, leave-one-out, and TracIn analysis.
- `requirements.txt`: runtime dependencies.
- `data/`: local images, masks, split CSV, and external evaluation data.
- `experiments/`: user-supplied training configs grouped recursively beneath an immediate group folder; `README.md` explains usage. Git includes the shared README and `all-model-eval/`, while other local groups remain ignored. `all-model-eval/` holds 16 ImageNet model configs in `segformer`, `deeplabV3+`, `unet++`, and `hrnet` subfolders, initialized from `multiclass-config-segformer.yaml` outside their preserved model sections, plus `data.drop_last: true` for DeepLabV3+. All train for 30 epochs per fold with early stopping disabled, while retaining validation-selected primary checkpoints for test evaluation. They remain independent configs. `encoder-train/` holds U-Net++ and SegFormer baselines plus zero-encoder-LR and equal-encoder/decoder-LR variants (six configs total); zero LR preserves weights but leaves training-mode encoder buffers active.
- `runs/`: standalone training outputs and grouped experiment queues.
- `outputs/`: inference and diagnostic outputs.
- `src/`: application code.
- `tests/`: unit and integration tests.

Generated data, archives, checkpoints, and exported images are not part of the application architecture.

## Application modules

### Entrypoints

- `src/analysis/model_complexity.py`: training-factory ImageNet model comparison; exports parameter counts, MMEngine FMA=1 FLOP estimates with uncounted operators, isolated inference CUDA peaks, and optional real-epoch training allocated/reserved CUDA peaks to `outputs/model_complexity/model_complexity.{csv,md}`. Its `--soft-skeleton-checkpoint-sweep` mode uses the exact supplied model and writes incremental `soft_skeleton_checkpoint_sweep.{csv,json,md}` in the selected output directory (recommended `outputs/soft_skeleton_checkpoint_sweep/`).
- `src/analysis/training_memory.py`: internal benchmark setup and fresh-process workers; shares the first fold’s CPU cache, reuses the trainer’s `train_one_epoch` without validation/persistence, and returns independent training peaks, synchronized epoch time, completion/throughput, loss metrics, encountered iteration histograms, effective recipe, device/software metadata, and source membership fingerprint; failed epochs retain partial measurements. Temporary files stay outside normal runs.

- `src/leave_one_out.py`: fast/nested leave-one-group-out CLI with policy freezing, atomic stage resume, and outer evaluation.

- `src/analysis/dataset_statistics.py`: CPU mask-only balance analysis using validated original CSV splits; exports per-image, per-split, and overall pixel/patch statistics without checkpoints.
- `src/analysis/compare_experiments.py`: saved-metric comparison of completed group runs; owns checkpoint selection, fold/image aggregation, loss and test-score plots, and comparison CSV/JSON reports under `runs/<group>/comparison/`.
- `src/analysis/backfill_composites.py`: saved-artifact enrichment invoked by the comparison CLI with `--backfill-composites`; validates a run before atomic per-file updates of evaluation and linked summary metrics, without inference.
- `src/analysis/experiment_summary.py`: nested inventory, current-hash latest-success selection, atomic overall CSV/JSON, and paginated cross-subgroup plots; reuses the comparison module’s metric loading and aggregation.
- `src/run_experiments.py`: CLI for validated sequential experiment queues with optional timeouts, repeat-launch success skipping, and `--skip-comparison` to suppress all queue report refreshes. The runner dispatches holdout configs to `src.leave_one_out --run-dir`; `src.utils.leave_one_out.validate_run_artifacts` checks holdout manifests, stages, checkpoints, and evaluation membership. Ordinary configs retain `src.train` dispatch.
- `src/train.py`: discovers data, builds splits, prepares loaders, constructs training components, runs folds, evaluates CSV test images, and optionally runs qualitative evaluation.
- `src/analysis/tracin_report.py` and `src/analysis/tracin_reporting/`: CSV-first reporting of saved combined-layer TracIn results, including ranked image influence, fold matrices, and normalized strain/medium comparisons. Outputs live under `<analysis-dir>/report/{tables,figures}/` with provenance. `tests/test_tracin_report.py` covers reporting validation, aggregation, labels, and rendering.
- `src/analysis/tracin.py`: performs post-training TracIn analysis on explicit checkpoints, using one cross-fold exhaustive or stratified patch manifest and Captum batched sample-wise gradients, then exports combined and per-layer patch/image influence tables.
- `src/analysis/verify_tracin_batching.py`: checks mixed-category adaptive-loss averaging and batch-size-1 versus sample-wise-batched TracIn influence equivalence on a tiny CPU fixture.
- `src/build_soft_cldice_iteration_map.py`: computes the exact crisp-target soft-skeleton completion count for every top-level loci mask and writes the raw per-mask CSV.
- `src/add_soft_cldice_iteration_margin.py`: converts the raw iteration CSV into training values by applying configurable absolute safety margins, upward iteration bucketing, and optional bounds.
- `src/analyze_soft_skeleton_iterations.py`: sweeps the production differentiable skeletonizer over full-resolution binary masks in exact haloed tiles, reports per-image and aggregate convergence, computes the crisp-target city-block radius bound, and writes Zhang-reference visual contact sheets.
- `src/benchmark_cldice.py`: benchmarks paper-reference Zhang hard-clDice using scikit-image on CPU and an equivalent lookup-table implementation on CUDA, with timing, skeleton-equivalence, and visual overlap artifacts; production evaluation remains CPU-based.
- `src/benchmark_cldice_patches.py`: benchmarks the same hard-clDice path on a seeded foreground-only patch subset with configurable patch and batch sizes.
- `src/inference/__main__.py`: predicts on one image or a non-recursive directory using stitched overlapping patches.
- `src/inference/recursive_masks.py`: recursively writes combined and class-specific masks, plus optional class probability maps, into a mirrored sibling directory.
- `src/inference/in_folder.py`: legacy recursive binary inference that writes masks next to source images.
- `src/inference/other_test_data_evaluation.py`: recursive inference for external paper image collections, preserving their folder structure in a results directory.
- `src/inference/test_evaluation.py`: evaluates a checkpoint on the CSV `test` split and writes full-image metrics (including per-class and foreground-macro precision/recall/F1) and artifacts.
- `src/inference/val_train_set_eval.py`: train/validation checkpoint evaluation with split-specific overlays and aggregate metrics.
- `src/inference/qualitative_evaluation.py`: compares manifest checkpoints on selected labeled crops.
- `src/visualize_fives_patches.py`: draws the four fixed center patches used for one FIVES training image.

The shared `src/utils/io.py` RGB decoder is used by datasets, caches, validation, TracIn, and inference. The `src/inference/core.py` module owns deterministic patch prediction, probability stitching, mask conversion, and overlays shared by these entrypoints. `src/inference/__init__.py` re-exports its public helpers, and `src/inference/__main__.py` provides the `python -m src.inference` command.

### `src/data/`

- `discovery.py`: matches images and masks by filename stem. Multiclass discovery also checks that every required mask exists and has the image dimensions.
- `training_setup.py`: shared training/preflight source discovery, optional FIVES records, Soft-clDice iteration mapping, split construction, worker seeding, and epoch training-loader factories. Ordinary training and the training VRAM benchmark share cached/direct fungal datasets, auxiliary FIVES, augmentations, and inoculum spreading; callers own static cache construction.
- `fives.py`: strictly discovers optional FIVES pairs, builds their centered 2×2 records, and maps vessel masks to binary foreground or multiclass loci.
- `folds.py`: implements CSV, CSV-held-out grouped cross-validation, and plain grouped k-fold source splits.
- `dataset.py`: shared inoculum-preserving augmentation retries/fallback for enabled spreading, direct lazy patch loading, binary/multiclass mask composition, normalization, Albumentations transforms, and optional post-transform target-weight construction.
- `patch_cache.py`: run-level randomized-training-region and fold-local deterministic-validation-patch cache construction, adaptive Soft-clDice metadata, mask-only epoch crop planning, and lazy uint8 NumPy-memmap loading; runtime transforms and target weighting remain outside the caches.
- `sampling.py`: patch-distribution summaries and deterministic inoculum-spreading training batch sampler, with optional minimal inoculum repetition while retaining all crops.
- `soft_cldice_iterations.py`: in-bounds crisp-mask erosion bounds (stationary empty/full masks need zero additional erosions), shared margin/rounding, plus strict loading and source-record mapping for adjusted training CSVs.
- `utils/run_resume.py`: atomic run state/history writes, legacy completed-fold inference, artifact validation, and partial-fold cleanup.

The dataset layer keeps source-image grouping separate from patch-level samples, so train/validation boundaries cannot be created by splitting patches from the same original image.

### `src/patching/`

- `core.py`: `OriginalImageRecord` and `PatchRecord`, deterministic edge-covering grids, epoch-specific training offsets, scaled-context crops, source-crop containment filtering, deterministic per-source background-only retention based on the background candidate count, mask resampling, and foreground filtering.
- `explain.py`: binary target patch diagnostics, configured background sampling percentage, total and per-source available/selected background counts, a final train-only 5–25% quota comparison for CSV splits, and optional color-coded overlay generation.

The full patching contract is maintained in [PATCHING_DESCRIPTION.md](PATCHING_DESCRIPTION.md).

Dataset statistics uses its own partial-edge, non-overlapping analysis grid and the shared per-source background sampler. It composes effective targets with the dataset helper while preserving separate raw-mask intersection counts. One image's masks are held at a time; aggregate rows are written to `outputs/<project>/dataset_statistics/{whole_images,all_patches,foreground_plus_background}.csv` (or `--output-dir`). No run artifacts or training configuration are modified.

### `src/models/`

- `factory.py`: builds MMSeg HRNetV2-W18/W32/W40/W48 with FCN or OCR heads, SMP U-Net++ and DeepLabV3+ (ResNet18/34/50/101), SMP SegFormer (including MiT-B4) with an optional refinement subsection for supported refinement encoders, the legacy MiT-B1/B2 refinement variants, or torchvision FCN/DeepLabV3 models from config.
- `hrnet.py`: selectively loads the upstream MMSeg HRNetV2 backbone and standard resize-concat FCN and cascaded OCR heads with `mmcv-lite`, avoiding compiled operators used only by unrelated MMSeg models, and adapts them to fungseg's raw full-resolution-logit interface. W18, W32, W40 and W48 select matching branch widths and ImageNet checkpoints.
- `segformer_refinement.py`: combines a standard MiT-B1, MiT-B2, or MiT-B3 encoder and quarter-resolution SegFormer decoder with shallow half/full-resolution features and convolutional fusion blocks.
- `wrappers.py`: normalizes SMP and torchvision outputs through `extract_logits()`.
- `norms.py`: channel-wise 2D LayerNorm used for U-Net++ decoder normalization.

### `src/losses/`

- `factory.py`: maps configured loss names to implementations.
- `combined.py`: SMP-based per-patch loci Tversky plus binary BCE/Dice, Tversky, clDice, soft-clDice, combined losses, multiclass ordinary CE/Dice/loci-clDice, config-driven adaptive per-patch CE/class-Dice/loci-clDice, and the obsolete compatibility-only geometry-aware variant. Multiclass components are promoted to FP32 for mixed-precision stability and accept per-sample skeleton iteration counts. The adaptive loss also accepts `loss.weighting: fixed`, which uses `fixed_weights` on all samples for CE, both class Dice losses, and loci soft-clDice, including target-empty samples in training and validation. This overrides validation's foreground-only soft-clDice mask. Both weight tables persist in run configs; TracIn checks the selected mode and active fixed weights. The default remains adaptive and full-image hard-metric monitors are independent of this switch.
- `geometry.py`: obsolete compatibility implementation for target-derived geometry weights; retained temporarily pending removal.

### `src/metrics/`

- `composite.py`: shared weighted composite calculation and explicit translation from evaluation fields to full-image validation component names. Multiclass `dice_per_image` retains the arithmetic mean of both class Dice scores, distinct from presence-filtered foreground macro Dice.

- `segmentation.py`: binary and multiclass Dice, IoU, precision, recall, shared differentiable soft-clDice math with iteration-grouped batches, paper-reference CPU Zhang hard-mask skeletonization through scikit-image, and clDice evaluation from generated or precomputed skeletons.
- `loss_components.py`: diagnostics for loss terms and component scores written with training metrics; clDice diagnostics reuse the loss implementation.

### `src/engine/`

- `trainer.py`: fold training without hard-clDice, cached or direct single-pass stitched full-image Dice/IoU/Zhang hard-clDice validation, strict non-overlapping patch loss, configurable composites/checkpoints, phase timing, finite checks, scheduler stepping, TensorBoard logging, and checkpoint manifests.

### `src/optim/` and `src/schedulers/`

- `optim/factory.py` builds scalar-learning-rate optimizers or labeled encoder/decoder parameter groups; the decoder group includes every trainable non-encoder parameter, including the segmentation head.
- `schedulers/factory.py` builds the configured scheduler and resolves named per-group minimum learning rates into optimizer group order.

### `src/analysis/`

- `tracin_layers.py`: resolves explicit names or last-N eligible layers by scope; isolates Captum sample-gradient hooks; computes combined and per-layer influence in one shared backward pass per batch/checkpoint, using saved optimizer-group rates and CPU validation gradients for one checkpoint at a time.
- `tracin.py`: validates analysis settings, explicit loss equality, and saved split/checkpoint metadata; optionally selects each fold’s trajectory through a named best checkpoint; builds strict non-overlapping multiclass patches with `sampling.mode: all` or default `stratified` and optional memmaps; validates independent analysis skeleton-checkpoint memory settings; orchestrates selected-layer gradient computation, layer listing, manifests, and signature-checked result reuse; and aggregates patch scores with equal validation-image and fold weighting.
- `verify_tracin_batching.py`: runnable numerical regression check for adaptive-loss separability and Captum sample-wise influence equivalence.

### `src/utils/`

- `config.py`: deep-merges YAML over defaults, derives patch stride, resolves the active mask directory, and preserves compatibility with older `paths.masks_dir` configs.
- `checkpoint.py`: checkpoint save/load helpers.
- `io.py`: JSON, YAML, CSV, mask, and directory helpers.
- `logging.py`: console/file logging setup.
- `seed.py`: reproducibility setup.

## Data and model flow

### Binary training

1. `train.py` resolves `segmentation.target` to one mask directory.
2. `discovery.py` matches image/mask stems.
3. `patching/core.py` creates source records and deterministic phase geometry; `data/patch_cache.py` owns static training regions and fold-local validation patches.
4. `folds.py` assigns source images to CSV, CSV-held-out cross-validation, manual, or grouped k-fold splits.
5. With the cache enabled, `patch_cache.py` decodes the run-wide union of training sources once into `patch_size + overlap` regions. Each epoch plans independently randomized final crops from cached masks, applies final-crop foreground and background-only selection, and lets workers crop aligned RGB/mask arrays before transforms. FIVES retains direct loading.
   When `data.use_fives` is enabled, the fixed FIVES dataset is concatenated here only for training and uses the same training augmentations.
   When `loss.iterations_csv` is configured, its adjusted per-source value overrides automatic counts. Otherwise cache-enabled Soft-clDice training recomputes required iterations from the final augmented target, adds and buckets the configured margin, while FIVES uses `loss.iterations`. Region counts are diagnostics only; crop planning also records counts for unaugmented crops. Validation reuses cached target counts unless resizing changes their geometry.
6. The model, loss, optimizer, and scheduler factories build the training stack.
   The epoch training loader applies `data.drop_last`; some DeepLabV3+ experiments enable it to prevent a singleton batch from reaching BatchNorm after ASPP global pooling. The synchronized `all-model-eval/` DeepLabV3+ configs enable it with inoculum spreading; the batch sampler packs full batches and omits at most one incomplete batch.
7. Before each fold, `patch_cache.py` optionally decodes its selected validation sources once into the exact half-stride RGB grid. Targets and adaptive Soft-clDice iterations are cached only at strict disjoint starts separated by one patch size; overlap-only and residual-edge positions remain prediction inputs. `trainer.py` forwards every overlap patch once, stitches all probabilities, and indexes the same logits for patch-count-weighted `val_loss`. Background-only disjoint patches remain eligible; configured validation soft-clDice may mask only its own target-empty samples. The cache is removed after the fold. Schedulers and checkpoints independently select patch-based `val_loss` (minimize) or configured hard-mask composites (maximize).
8. `inference/test_evaluation.py` reloads every monitor-specific best checkpoint and, when configured, the final `last.pt` checkpoint for CSV-backed test evaluation, then writes direct-comparison CSVs in addition to each checkpoint’s standard artifacts.
9. `inference/qualitative_evaluation.py` compares checkpoints when enabled.

### Multiclass training

Multiclass discovery makes only complete, dimension-matched image/loci-mask/inoculum-mask sets available to downstream workflows; incomplete or mismatched required sets are excluded with named warnings. Configured `join_masks` are optional per source: matching, dimension-safe masks are attached to records, absent masks leave the source usable, and invalid optional masks are ignored with named diagnostics. When training `enabled` and `merge_with_loci` are both true, the dataset unions join pixels into loci before applying inoculum precedence. With training disabled and `evaluation_enabled: true`, training and ordinary evaluation targets remain unchanged while CSV test evaluation loads join masks for join-only metrics and red overlay boundaries. Join-only scoring composes a separate loci target containing the join annotation, so it remains defined without changing ordinary metrics. The geometry-aware loss path is obsolete and retained only for compatibility with existing configs and checkpoints. Models output three logits. The adaptive loss selected by `multiclass-config.yaml`, `multiclass-config-HRNet.yaml`, `multiclass-config-deeplabV3+.yaml`, and `multiclass-config-segformer.yaml` classifies each transformed target patch as background-only, inoculum-only, loci-only, or loci-and-inoculum; it combines independently weighted per-sample CE and categorical softmax focal loss with only the applicable per-class Dice/loci soft-clDice terms using the YAML weight table, then averages complete patch losses across the batch. Adaptive weight rows have finite, non-negative coefficients with a positive total and are not renormalized; training and validation use the same formula. Its diagnostics expose raw CE/focal/loci-Tversky and the six weighted contributions that form total loss. Zero-weight terms are skipped per sample before computation; raw diagnostics include zero for skipped samples. `src/losses/combined.py` owns stable categorical focal loss, with configurable gamma and optional three-class alpha weights, and the loss factory passes those parameters. Older weight tables may omit focal and loci Tversky; both retain zero weights when absent. Loci Tversky uses SMP 0.5.0's public `TverskyLoss.compute_score` with spatial-only reduction over the loci softmax channel, gated by target loci presence and nonzero weight. Its alpha/beta and smoothing/epsilon parameters are persisted and checked by TracIn. Loci soft-clDice evaluates only the loci-bearing subset and carries the matching per-patch iteration counts. Full-image validation forwards the complete half-stride grid once and stitches softmax probabilities before `argmax`; only strict non-overlapping logits and targets enter patch-count-weighted `val_loss`. It reports that patch-based loss, loci/inoculum Dice, IoU, precision, and recall, foreground-macro Dice/IoU, and loci Zhang hard-clDice. With foreground-only validation soft-clDice, loci-free target samples skip only that component unless `loss.weighting: fixed` retains the original nonzero-weight components for all patches (loci Tversky always requires target loci). `Dice_FG = (Dice_loci + Dice_inoculum) / 2` is `val_dice_per_image`. Explicit named formulas under `validation.full_image.composite_metrics` are used exactly as configured. Scheduler monitors, enabled checkpoint selections, the primary summary selection, and optional last/interval/explicit-epoch files are controlled independently by the selected YAML. TracIn can truncate the explicit epoch trajectory at each fold’s selected best checkpoint, including that endpoint once. Other experiments retain their own monitor and checkpoint selections. A class absent from both prediction and target is excluded from that sample’s foreground macro, while a completely foreground-empty sample scores `1.0`. Binary sigmoid thresholds and binary threshold sweeps are not used for this mode.

The U-Net++, HRNetV2-W32, DeepLabV3+, and SegFormer multiclass YAML files, including `multiclass-config-segformer.yaml`, the MiT-B1/B2 refinement experiments and the obsolete MiT-B3 geometry-loss compatibility experiment, are independent experiments using the same architecture-neutral dataset, trainer, test-evaluation, inference, and qualitative-evaluation paths. The refinement architecture keeps SegFormer context fusion at quarter resolution, then combines it with a shallow input branch at half and full resolution before classification. Its tunable patching, channel widths, augmentation, loss, optimization, scheduling, and training values come from the selected YAML.

The HRNetV2-W32 experiment uses MMSegmentation's standard W32 branches, resizes all four outputs to the highest-resolution branch, concatenates 480 channels, applies a 1×1 FCN feature convolution with SyncBN and ReLU, and then applies the final 1×1 three-class classifier. It has no auxiliary or context head, and the adapter bilinearly upsamples raw logits to the input patch size with `align_corners=False`.

`model.decoder_type: ocr` keeps the selected HRNet encoder and uses upstream MMSeg `FCNHead` coarse predictions as the input to upstream `OCRHead` spatial gathering and object attention. The selective module loader additionally loads MMSeg's cascade base and shared attention block, without compiled MMCV operators. `model.ocr` controls coarse/feature/attention widths, classifier dropout, and resize alignment; attention scale is fixed at 1. The W40 experiment uses its matching ImageNet checkpoint. Both heads belong to the decoder optimizer group; `segmentation_head` exposes the final OCR classifier for TracIn. Only final logits enter the existing configured loss; the coarse head receives gradients through OCR, with no additional auxiliary objective. Inference returns full-resolution raw logits, and persistence retains the OCR settings and both heads' parameters. Existing FCN state-dict names remain compatible.


The `experiments/model_comparison_XL/` group selects ResNet101 for U-Net++ and DeepLabV3+, MiT-B3 for plain SegFormer, and HRNetV2-W40. W40 keeps the same stage depths as W32 with branch widths `(40, 80, 160, 320)` and a 600-channel FCN feature convolution. The W32 class and state-dict layout remain compatible. Named model variants are recognized by config persistence, so saved runs retain their relevant decoder settings.

### Inference

`src/inference/core.py` uses the same validation normalization and deterministic patch geometry as full-image validation. It averages overlapping sigmoid probabilities for binary models or softmax probabilities for multiclass models. Edge patches are padded for model input and cropped back to the valid image area before stitching.

`src/inference/recursive_masks.py` discovers source images recursively, excludes existing `*_mask.png` inputs, and mirrors relative paths under a sibling `<input-name>_masks/` directory. It saves the effective inference configuration as `<input-name>_masks/config.yaml`, preserving the run's training date when available. Multiclass prediction writes a class-ID `*_mask.png` plus binary `*_loci.png` and `*_inoculum.png`. When `inference.save_probabilities` is enabled, it also writes grayscale `*_prob_loci.png` and `*_prob_inoculum.png` maps with probabilities scaled from `[0.0, 1.0]` to `[0, 255]`. It never copies originals or writes overlays. Binary prediction writes `*_mask.png` and the configured target-specific mask when the target is loci or inoculum. Existing matching outputs and the saved configuration are overwritten without clearing the output tree, and same-directory source-stem collisions fail before model loading.

## Splits and patch ownership

Splits are always made from original image IDs, never from patch records. In CSV-backed modes, the file may pre-register future sources that do not yet have a complete usable pair; these rows are validated, reported by filename, and ignored by training, qualitative evaluation, and test evaluation. Every currently usable pair must remain assigned, and the resulting train, validation, and test groups must each be non-empty. `csv_kfold` fixes the CSV test group in every fold and distributes the combined CSV train/validation pool across seeded grouped validation folds, with every pooled source validating once. Plain k-fold mode distributes all discovered source images across grouped validation folds without a held-out test set. The obsolete manual `train_val` mode is rejected.

Static training anchors use the configured stride and edge coverage. Interior final-crop coordinates are independently regenerated from the seed, fold, epoch, source, and region; edge anchors remain fixed. Stitched validation covers every deterministic grid position with stride `patching.patch_size // 2`, including background-only regions, for sources selected by `validation.full_image`; `smallest_area` sorts by pixel area and source ID. CSV test evaluation uses the same half-patch stride and averages overlapping probabilities; ordinary inference continues to use the configured `patching.stride`.

FIVES source IDs are namespaced with `FIVES/` and never enter fungal split construction or manifests. Their four records per image remain fixed across epochs, use scale `1.0`, and bypass fungal offsets, scaled context, and foreground filtering. Only the configured Albumentations training pipeline varies their samples.

## Run artifacts

The concise per-fold history places learning rates directly after the epoch,
keeps the four train and validation patch-type fractions after the important
validation scores, and puts train/validation durations at the end.

The trainer evaluates optional top-level `early_stopping` after stitched full-image validation and checkpoint updates. Its monitor, mode, minimum improvement, warmup, and patience are independent of the scheduler and checkpoint selection. State is reset per fold, persisted in fold `metrics.json`, and normal fold completion proceeds after a stop.

Each run stores an effective config, exact split manifest, and atomic `run_state.json` at its root. Run-level epoch CSV/JSON/TensorBoard metrics include cache-plus-training and validation durations. Per-fold `metrics.csv` and `metrics.json` expose a concise ordered view: train loss/components, validation loss/components, the configured balanced score, stitched class and macro overlap metrics, per-class precision/recall, topology/join scores, and learning rates. Adaptive train and validation loss components include raw cross-entropy/focal and the weighted terms that sum to total loss. A fold becomes complete only after training, required test evaluation, and its root fold row are written. Folds store every enabled config-specific `checkpointing.selections` entry, plus configured last, interval-best, and explicit `epoch_NNN.pt` checkpoints, history, diagnostics, TensorBoard data, and checkpoint manifests. Every newly written checkpoint records named learning rates used during the completed epoch and after scheduler stepping; `learning_rate_metadata.tracin_learning_rates` preserves all group weights, and `make_tracin_checkpoint_load_func()` selects one group for Captum. Post-training TracIn results live under `tracin-analysis/` (or `tracin-analysis-<selection>/` with `checkpoints.selection` / `--checkpoint-selection`), with one shared patch/cache manifest, per-fold patch and image tables, and a cross-fold image summary. The resolved config and fold summaries record the analysis batch size; selected layers use Captum sample-wise gradients and require supported ordinary `Conv2d` or `Linear` modules. `layers.csv` records resolved names, parameter counts, and optimizer groups. Combined influence sums all selected parameter contributions; optional per-layer tables live in `fold_<n>/layers/<module-name>/`, with cross-fold image summaries in `layers/<module-name>/`. Automatic weighting uses each layer’s saved group rate; explicit single-group weighting remains compatible. Changed analysis signatures cannot reuse completed folds. The signature also versions the soft-clDice iteration boundary policy; pre-correction influence results require recomputation with a fresh output directory or whole-run `--force`. `--resume-run` loads only the saved config, verifies the manifest, validates the contiguous completed-fold prefix (inferred from `fold_metrics.csv` for legacy runs), removes the first incomplete and later fold/test artifacts, records `resume_history.json`, and restarts that fold from epoch 1 with its deterministic fold seed. Completed fold artifacts are not rewritten, so legacy completed folds may legitimately lack newly introduced monitor checkpoints; cross-fold monitor summaries report their actual contributing-fold counts.

CSV-backed test evaluation exports configured full-image composites per image (for example, `balanced`) and as `mean_<name>` summary fields. Checkpoint and cross-fold summaries retain their means, population standard deviations, and fold counts. Binary threshold tables include composites; multiclass evaluation charts include balanced when configured. CSV-backed test evaluation writes masks, ground-truth-versus-prediction overlays, `test_metrics.csv`, `threshold_metrics.csv`, and `summary.json`. The shared `src/metrics/segmentation.py` computes per-image hard-mask F1 from confusion counts and multiclass precision/recall/F1 macros over foreground classes present in either prediction or target. Test and manual train/validation evaluation export these per-image fields and equally weighted image means. F1 uses exact counts without Dice's additive smoothing; both-empty masks score one. Binary threshold evaluation additionally writes `f1_by_threshold.png`, and the multiclass chart includes the three foreground-macro classification scores. It always uses half-patch stride (`patching.patch_size // 2`) for stitched prediction, independently of the experiment's main stride. Full-image validation uses the same half-patch stride. Checkpoint selections, plus optional `last.pt` inclusion, are grouped by selected epoch. Each unique state is evaluated once under `test-evaluation/fold_<n>/epoch_<epoch>/` (or `epoch_<epoch>/` for one fold), while root and per-fold comparison CSVs retain one row per checkpoint mapping with the canonical checkpoint, shared-evaluation flag, evaluation ID, and all matching checkpoint names. Optional final-checkpoint inclusion through `test_evaluation.include_last_checkpoint` requires `checkpointing.save_last`. The SegFormer MiT-B3 experiment evaluates its two best selections and excludes the final checkpoint. `monitor_comparison_summary.csv` retains cross-fold checkpoint summaries. Multi-fold runs also write a comparison CSV inside each fold directory. The root `fold_metrics.csv`, `summary.csv`, and `summary.json` aggregate the configured primary checkpoint (for example, `multiclass-config.yaml` uses `best_balanced.pt`). The run-level `cv_summary.json` embeds the same aggregate payload. Each overlay has a bottom-right legend and distinct colors for ground-truth-only, prediction-only, and correct-overlap pixels. Multiclass overlays distinguish these states per foreground class, mark wrong-class overlap separately, and draw the boundary of an available join mask in red without obscuring the result inside it. Binary evaluation also writes per-metric threshold plots. Multiclass evaluation writes class metrics and `multiclass_metrics.png` without a threshold sweep. For configured join masks, full-image validation and evaluation artifacts additionally report loci Dice/IoU restricted to effective join pixels. Empty or absent join regions use `None`/blank scores and are excluded from aggregate join means.
Train/validation evaluation writes `val-train-set-evaluation/` with `val_train_set_metrics.csv`, `summary.json`, and overlays under separate `overlays/train/` and `overlays/validation/` folders; it does not write masks, probabilities, or threshold plots.

Qualitative evaluation writes grids, selected crop metadata, crop-level metrics, and optional masks/probabilities under `qualitative_evaluation/`. Binary crop foreground uses the configured source-mask threshold; multiclass crop foreground is any non-background class ID. K-fold runs additionally write the best-per-fold comparison artifacts.

## Configuration boundaries

Configuration is the source of truth for paths, segmentation mode, target/classes, optional join-mask supervision, optional FIVES training data, patch geometry, augmentations, split strategy, model, loss, optimizer, scheduler, training, inference, test evaluation, and qualitative evaluation. `loss.iterations_csv` optionally selects a strict adjusted per-mask override. With static caching and a null CSV, `loss.static_patch_iterations` controls automatic final-target counts; `loss.iterations` remains the uncached and FIVES fallback. Checked-in YAML files are independent experiments and are not required to share tunable values. `config.py` supplies defaults for omitted keys, removes the inherited scalar optimizer rate when a config selects differential rates, and supports old single-mask configs through `paths.masks_dir`; new configs should use `paths.mask_dirs` and an explicit segmentation target or mode. Optimizers accept either scalar `lr` or paired `encoder_lr`/`decoder_lr`; ReduceLROnPlateau accepts either scalar `min_lr` or a mapping keyed by the labeled optimizer groups.

The patch-specific options and their phase behavior belong in [PATCHING_DESCRIPTION.md](PATCHING_DESCRIPTION.md), rather than being duplicated here.

## Dependencies and tests

The runtime stack is PyTorch/torchvision, segmentation-models-pytorch, Albumentations, Pillow, NumPy, SciPy, scikit-image, PyYAML, TensorBoard, tqdm, and Matplotlib. Tests cover configuration and split compatibility, patching and multiscale crops, models, losses, metrics, optimization, DataLoader behavior, binary/multiclass inference and evaluation, qualitative evaluation, and optional FIVES support.

Run the test suite with:

```bash
venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

## Experiment queue orchestration

The queue refreshes `comparison/` after each successful run and at queue end (including all-skipped launches). Reporting errors are recorded without changing training status or stopping later jobs, but make the final queue exit nonzero; validation-only launches do not report. Comparison uses each saved config's primary checkpoint by default, never test-selected checkpoints. Repeated completed attempts remain separate within each containing directory; nested overall reports select one latest successful attempt matching each current config path/hash. The root report retains invalid/failed entries with unavailable scores and separates the selected result from latest-attempt status. Test scores average saved fold image-means equally; per-image displays average across available folds, and loss curves average available folds at each epoch without extrapolation. Missing image membership is reported, not silently intersected. `summary.csv` includes checkpoint epochs, scores, counts, and summed recorded train/validation durations; `report.json` records source runs, per-image scores/counts, exclusions, warnings, and artifacts. This workflow reads CSV/YAML/JSON only and does not load models or datasets. Balanced ranks descend globally before pagination and use stable label/path ties, with unavailable values last. Balanced is also included in metric heatmaps, score panels, and image distributions; report provenance retains composite definitions and warns about differing recipes. The optional backfill updates unique evaluation directories once and every referencing checkpoint row, existing cross-fold summaries, and embedded run-level test summaries. It preserves unrelated historical fields, reports failures per run, and is idempotent. Atomicity is per file; rerunning repairs interrupted multi-file updates. Historical evaluation PNGs remain unchanged; comparison plots are regenerated.

`src/utils/experiment_runner.py` discovers YAML files recursively in relative-path order beneath one immediate `experiments/<group>/` folder, without following symlinks, snapshots inputs, and validates all configs before any training starts, then skips invalid configs and trains the valid ones. Subfolder names `batches` and `comparison` are reserved to prevent output collisions. Relative config paths use the repository root. `src/data/training_setup.py` owns setup shared with ordinary training; `src.train.build_splits` remains an import-compatible alias. Preflight runs config/data checks, not model construction or training steps. The DeepLabV3+ config in `experiments/model_comparison_big/` enables training `data.drop_last` to prevent singleton batches from reaching the ASPP pooling BatchNorm.

The runner creates `runs/<group>/batches/<launch-id>/configs/` and `preflight.json`; training launches additionally have an atomically refreshed `summary.json`. Group-level `queue_state.json` tracks the launch config inventory, group-relative identities, attempts, and successful effective-config hashes. Snapshots and live logs preserve relative subfolders. Success reuse requires the same relative config path/hash plus `cv_summary.json`, complete `run_state.json`, and usable per-image test artifacts for every enabled checkpoint/fold when a CSV test split requires evaluation; code/data changes require `--force`. Failed or interrupted jobs restart as new attempts, leaving previous artifacts intact. A POSIX file lock prevents simultaneous queues for one group.

Each subprocess uses the active interpreter and its own process group, with stdout/stderr captured in a live batch log and moved to `<run>/console.log` after termination. Failures/timeouts advance the queue after worker cleanup; SIGINT/SIGTERM stops it. Group cleanup allows 10 seconds after SIGTERM before SIGKILL. Optional `--timeout-hours` limits each subprocess, including setup and evaluation.

Both `src.train --run-dir` and `src.leave_one_out --run-dir` exclusively creates the requested fresh directory, persists the overridden run/output roots, and routes auxiliary output summaries to `<run>/outputs/<project>/`. The queue assigns unique `<config-stem>_<timestamp>_<unique-id>` directories under `runs/<group>/<config-parent>/` (the parent is omitted for flat configs). Normal standalone and manual fold-resume behavior remain available. Validation-only runs do not create model, checkpoint, or cache artifacts.

Nested comparisons are owned by `src/analysis/experiment_summary.py`. Containing folders retain the standard comparison plots; the root `comparison/` contains `summary.csv`, `report.json`, `metric_heatmap.png`, `balanced_ranking.png` (when configured), `score_panels.png`, `image_distributions.png`, and `training_time_scores.png`. Overall plots paginate above 24 models and separate incompatible segmentation tasks; absent metrics remain blank/gray. Mixed layouts place the direct-root comparison in `comparison/direct/`. Unless `--skip-comparison` is supplied, each success refreshes its subgroup and the overall report; queue completion refreshes every subgroup, independently catching report failures. Manual comparison discovers the same hierarchy and checks current source hashes, while live queues use immutable launch snapshots. CSV/JSON publication uses atomic replacement; previous report-owned plots are retired when unavailable. Training-time plots use recorded epoch training duration, excluding validation; they do not measure inference speed.

## Leave-one-group-out orchestration

`src/leave_one_out.py` owns the dedicated fast/nested CLI and atomic stage lifecycle.
`src/data/leave_one_out.py` owns CSV group metadata validation, deterministic outer
memberships, inner source folds, safe group directory names, and stable stage seeds.
`prepare_training_inputs(..., discover_only=True)` shares discovery and auxiliary
training setup without applying ordinary CSV split membership. `run_training_stage`
in `src/train.py` shares loader/cache integration and model/loss/optimizer/trainer
construction between ordinary folds, inner folds, and refits. Outer stages build
training caches only from their training sources; held-out sources are excluded.

`src/utils/leave_one_out.py` validates configuration and derives frozen fast or
nested policies. `src/schedulers/fixed.py` replays absolute named optimizer-group
rates, initialized for epoch 1 and stepped after each completed epoch. The trainer's
explicit `refit=True` mode permits no validation records and disables validation
selection and early stopping; ordinary training still requires full-image validation.
`final.pt` carries ordinary checkpoint LR metadata. Actual reductions are recorded
as epoch and named before/after rates in `lr_reductions.csv`/`.json`.

The evaluator accepts an optional explicit record list, rediscovers those sources
with the usual required/optional-mask checks, and bypasses CSV test membership.
`src/analysis/leave_one_out.py` reads explicit evaluation manifests, reuses experiment
comparison helpers, and produces group/image-weighted reports without model selection.

```text
<run>/
  config.yaml, metadata.csv, split_manifest.json, run_state.json
  logs/
  outer_groups/<safe-group>/
    inner/fold_<n>/                 # nested only
      metrics.csv, metrics.json, best_balanced.pt
      lr_reductions.csv, lr_reductions.json, stage_result.json
      test-evaluation/             # when inner evaluation is enabled
    policy/
      refit_policy.json, fixed_lr_schedule.csv, stage_result.json
      mean_validation_curve.csv, mean_validation_curve.png  # nested only
    refit/
      metrics.csv, metrics.json, final.pt, stage_result.json
      checkpoint_manifest.csv, checkpoint_manifest.json
      patch_distribution.json, tensorboard/
      lr_reductions.csv, lr_reductions.json
      test-evaluation/
    comparison/
  comparison/
```

Training directories also contain normal diagnostic/checkpoint artifacts; each
completed evaluation directory has its own `stage_result.json`. Completion is
recorded atomically after required stage outputs exist. Resume verifies the saved
configuration and metadata signature and exact split manifest; interrupted training
restarts with fresh weights and its saved seed. Completed evaluations are reused.
Policies are checked again before reuse. Fast runs never create inner stages or
validation curves. Their schedule provenance explicitly states previous training.
The full contract is in `leave-one-out-plan.md`; current HRNet recipes are
`leave-one-out-hrnet-medium.yaml` and `leave-one-out-hrnet-strain.yaml`. The legacy
`leave-one-out.yaml` remains the CLI fallback. The runner uses shared model and
training factories, so both architectures use the same holdout lifecycle;
ordinary CSV/CV workflows keep their existing semantics.

### Audit correction contracts

Shared source-image decoding lives in `src/utils/io.py`; training, cached/direct validation, TracIn, and inference use the same 16-bit TIFF conversion. Discovery rejects ambiguous stems before constructing pairs and shared diagnostics name excluded sources. Source splitting supports `csv`, `csv_kfold`, and `kfold`; the obsolete manual `train_val` implementation was removed. Train/validation evaluation uses the same split builder and saved `cv` settings.

Inference restores probability tensors to the source patch footprint before stitching. HRNet exposes its final classifier through a property, preserving existing checkpoint parameter names while allowing TracIn head selection. TracIn validates per-fold content fingerprints before reusing scores or writing current provenance. Completed-fold resume still executes run-level aggregation; single-fold cleanup follows the evaluator's direct epoch-directory layout. Nested refit policy normalizes and validates scalar, list, and named LR floors before starting inner jobs.

Training's `data.spread_inoculum` configuration is shared across model factories and training stages. Final direct/cached crop records expose `has_inoculum`; `src/train.py` passes the corresponding current-fold indices (plus non-inoculum FIVES indices) to `InoculumBatchSampler` through the DataLoader `batch_sampler` interface. Augmentation protection preserves actual model-input inoculum. The shared epoch-loader factory passes `data.drop_last` into the sampler. When enabled, planned entries are packed into full batches plus at most one incomplete batch, which is omitted; repetition covers every emitted batch when inoculum is available. Without `drop_last`, every retained crop remains included. Epoch log diagnostics record unique pool sizes, emitted repetitions, batch count and coverage, and dropped sample entries; repetition can increase epoch length. The default remains disabled, and no additional run artifacts are introduced. `tests/test_spread_inoculum.py` covers batching, crop classification, augmentation and configuration compatibility.

Soft-clDice checkpointing lives in `src/metrics/segmentation.py`: the loss factory and every binary/multiclass Soft-clDice loss pass optional settings to the shared skeletonizer. Non-reentrant chunks carry both mask and skeleton without detachment; grouped per-sample budgets and zero-weight skipping remain unchanged. `tests/test_soft_skeleton_checkpointing.py` covers outputs, gradients, optimizer updates, retained storage, AMP and configuration identities; `tests/test_soft_skeleton_sweep.py` covers variant isolation, OOM continuation, partial accounting and reports.

## Isolated fine-tuning experiment

`src/fine_tuning/` owns the Cardini adapter workflow and CLI (`python -m src.fine_tuning`). Root `fine_tuning.yaml` contains experiment settings; `fine_tuning.md` documents usage. It matches skeleton masks, splits original images before patching, adapts existing heads to binary loci logits, and reuses the shared loader factory and epoch trainer. Its local evaluator reuses stitched inference, metrics, and overlays while accepting explicit held-out records, avoiding ordinary CSV discovery. Existing training/evaluation entrypoints are unchanged. Unique `runs/fine_tuning/` runs contain resolved settings, original/task/inference configurations, provenance, split manifest, epoch metrics, final checkpoint, before/after masks/overlays/metrics, and comparison tables. `tests/test_fine_tuning.py` covers pairing, splitting, adapters, and a tiny CPU end-to-end run.

Fine-tuning configuration owns foreground-filter overrides and a fixed `soft_cldice_iterations` count. A positive `soft_cldice_weight` selects the existing binary BCE/Dice/soft-clDice factory loss; remaining weight is split equally between BCE and Dice. Zero selects BCE/Dice only. Source per-mask and automatic iteration mappings are excluded. Ordinary trainer and patching implementations remain shared and unchanged.

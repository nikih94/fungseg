# Cardini fine-tuning experiment

This small experiment loads a saved model, fine-tunes it on a seeded selection of X Cardini images, and evaluates the original and final weights on every remaining image. It supports architectures in the existing model factory with either three output classes (background 0, loci 1, inoculum 2) or one binary loci output. Binary inoculum checkpoints are rejected. Select a checkpoint together with its matching saved run configuration.

## Run

From the repository root:

```bash
venv/bin/python -m src.fine_tuning --config fine_tuning.yaml
```

Edit `fine_tuning.yaml` first. Its initial source paths select the HRNet-W48 checkpoint requested for this experiment. Relative paths resolve from the working directory. `source_config` describes the original architecture and preprocessing; `source_checkpoint` supplies its weights. `image_dir` and `mask_dir` contain top-level image/mask pairs such as `a.jpg` and `GT_skeleton_a.png`. Masks must be single-channel 0/255 images of the same dimensions as the source. Missing matches, duplicate identities, and invalid masks fail before training.

| Setting | Meaning | Default |
| --- | --- | --- |
| `train_images` | Number of whole images used for training; at least 1 and less than the dataset size | 5 |
| `seed` | Reproducible image selection and training seed | 42 |
| `epochs` | Additional epochs, starting with a fresh optimizer | 5 |
| `learning_rate` | Constant AdamW learning rate for all parameters | 0.00001 |
| `batch_size` | Training patch batch size | 2 |
| `device` | `auto`, `cpu`, or an available CUDA device | auto |
| `threshold` | Fixed loci probability threshold for both evaluations | 0.5 |
| `output_root` | Parent directory for new, unique runs | runs/fine_tuning |
| `filter_empty_patches` | Enable training foreground filtering; false keeps background candidates too | true |
| `min_foreground_pixels` | Minimum positive foreground count to retain a training patch | 1 |
| `soft_cldice_weight` | Soft-clDice share of the loss; remaining weight is split equally between BCE and Dice | 0.2 in supplied YAML; 0 if omitted |
| `soft_cldice_iterations` | Fixed soft-skeleton iterations for fine-tuning, replacing the source loss setting | 5 |

These are experimental starting values. The current Cardini collection has 20 pairs, so the defaults train on 5 images and evaluate on 15. The split is saved before patch generation. There is no validation set, early stopping, threshold search, or best-checkpoint selection: evaluation always compares the starting weights with the final epoch. Repeated tuning based on these results makes the held-out set a development set rather than an independent final test.

## Training and target interpretation

White pixels are complete foreground targets; all remaining pixels are negative. The supplied skeletons are used directly without dilation. Training therefore encourages thin skeleton predictions rather than full-width fungal regions.

For three-class models a local adapter exposes `loci_logit - logsumexp(background_logit, inoculum_logit)` as a binary logit. Its sigmoid is exactly the loci softmax probability. This preserves the original head and optimizes loci versus everything else, without inventing inoculum labels. Binary loci models use their original logits. All model parameters remain trainable; inoculum and original-domain performance are not evaluated or guaranteed to be preserved.

The workflow reuses the model and loss factories, patch generation, binary datasets and augmentations, epoch trainer, stitched prediction, segmentation metrics, and evaluation overlays. It uses configurable BCE/Dice/soft-clDice loss, AdamW with zero weight decay, and no scheduler. With `soft_cldice_weight: 0.2`, the weights are 0.4 BCE, 0.4 Dice, and 0.2 soft-clDice. Setting the weight to 0 restores equal-weight BCE/Dice without soft-clDice computation. Source patch geometry, normalization, and augmentation are inherited; inspect them in the saved source configuration. Every retained patch is eligible (`drop_last: false`); training uses zero loader workers for a simple, reproducible setup. An empty loader fails clearly. FIVES, join masks, inoculum spreading, training caches, and source-specific skeleton iteration mappings are disabled. No original images, source checkpoints, or existing results are modified.

Fine-tuning overrides the source foreground minimum (128 pixels in the selected HRNet run) with `min_foreground_pixels: 1`, retaining sparse nonempty skeleton patches. With filtering enabled, completely empty patches still follow the inherited `patching.train.background_only` policy. To retain all foreground/background candidates irrespective of pixel count, set `filter_empty_patches: false`; inherited scaled-context containment rules still apply. These settings affect training only; held-out evaluation covers whole images.

`soft_cldice_iterations` must be a positive integer and is used for both prediction and target soft skeletonization. It is independent of the original model's iteration count (140 in the selected run); source iteration CSVs and automatic per-patch iteration settings are not used. Five is an initial experimental value, not a validated optimum: thin targets do not guarantee thin predictions. Iterations have no effect on the loss when `soft_cldice_weight` is zero. The effective values are recorded in `task_config.yaml` and resolved experiment settings.

## Outputs and checkpoint reuse

Each invocation creates a unique directory under `output_root` containing:

- `fine_tuning.yaml`: resolved experiment settings; `source_config.yaml`: original loaded configuration; `task_config.yaml`: binary adapter configuration used by this workflow.
- `config.yaml`: effective configuration with the original head and class semantics, for ordinary inference; `provenance.json`: source checkpoint/config paths and task identity.
- `split_manifest.csv`: exact image paths, mask paths, and train/test membership.
- `epoch_metrics.csv` and `final.pt`: additional-epoch history and final underlying model checkpoint.
- `before/` and `after/`: `per_image_metrics.csv`, `summary.json`, `masks/`, and `overlays/` for held-out images only.
- `comparison.csv` and `comparison.json`: mean-per-image precision, recall, F1, Dice, and IoU before/after, with `delta = after - before`.

Evaluation uses the same inherited inference patch geometry and threshold for both models. Overlays use the existing binary evaluation legend. Only loci is evaluated; these are not three-class evaluation scores.

`final.pt` has the original model's state-dictionary keys and can be loaded by ordinary inference using the adjacent `config.yaml`. For a three-class model, ordinary inference still uses three-class argmax, so its outputs can differ from this experiment's thresholded loci masks. Do not pass `task_config.yaml` to the ordinary model factory: it describes the adapter output, not a replacement architecture. Runs are not resumable; rerunning creates a new directory. If a run fails, its partial artifacts remain for inspection.

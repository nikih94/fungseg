# Methodology for fungal-network segmentation

This report documents the shared experimental protocol specified by [multiclass-config-segformer.yaml](multiclass-config-segformer.yaml), as inspected on 29 September 2026. It is intended as a source for the paper's Methods section and contains no experimental results. The shared settings apply to all four selected models; their model-specific settings are given in Section 7. CSV k-fold and leave-one-group-out are described as separate protocols. Leave-one-group-out training durations and learning-rate schedules remain to be specified.

Values explicitly configured in YAML take precedence over project defaults. Where the YAML omits a relevant value, this report uses the effective project or installed-library default. This is a snapshot of the intended protocol, not evidence that every existing experiment or saved run used these settings.

## 1. Task, inputs, and target construction

The task is semantic segmentation of fungal images into three mutually exclusive classes: background (0), loci (1), and inoculum (2). Source images are loaded as three-channel RGB arrays. Each image is matched by filename stem to its loci and inoculum masks; both masks must exist and match the source dimensions. Duplicate stems are rejected, and incomplete or dimension-mismatched required sets are excluded with warnings.

Each annotation mask is binarized using intensity greater than 127. The multiclass target is initialized as background, loci pixels are assigned class 1, and inoculum pixels are assigned class 2. Thus, inoculum takes precedence wherever the original foreground masks overlap. Foreground patch selection uses the union of the two masks, whereas the loss uses the resulting exclusive class labels.

Images retain their original spatial scale: no additional model-input resizing is configured. The shared decoder converts `I;16` TIFF images to 8-bit intensity using the high byte and replicates that intensity across RGB channels; other images are converted to RGB. Image acquisition, physical pixel size, annotation procedures, and dataset composition require separate study-specific descriptions and are not established by this training configuration.

Sources: [data discovery](src/data/discovery.py), [target composition and transforms](src/data/dataset.py), and [image decoding](src/utils/io.py).

## 2. Data partitioning

### 2.1. Fixed CSV training, validation, and test split

The active `split.mode: csv` protocol reads image assignments from `data/image_splits.csv`, using the `filename` and `split` columns. Every usable source image must have one unambiguous assignment to training, validation, or test. Assignments for images without currently usable image/mask sets are reported and ignored. The configuration does not specify numerical split proportions; those are determined by the CSV.

Partitioning precedes patch construction. All crops originating from one image remain within that image's partition, preventing patches from the same source appearing in both training and validation or test. Validation controls learning-rate adaptation, stopping, and checkpoint selection. Test images are evaluated using the selected checkpoint after training.

### 2.2. Alternative CSV k-fold protocol

With `split.mode: csv_kfold`, the original CSV test membership remains fixed. The original training and validation images are combined into a development pool, which is divided into five folds. Unique source IDs are shuffled using seed 42, then assigned to folds in round-robin order. Each fold serves once as validation while the remaining four folds supply training images, with a fresh model for each fold.

This procedure groups patches by source image; it does not stratify by class proportions, strain, or medium. Each fold uses the same optimization and checkpoint-selection procedure and evaluates its selected checkpoint on the same held-out test images. Fold summaries describe repeated fitted models on that shared test set, not five independent test datasets or a prediction ensemble. The five-fold settings are inactive under the ordinary CSV protocol.

Source: [split construction](src/data/folds.py).

## 3. Patch sampling

The following two descriptions present the same training procedure at different levels of detail. Section 3.1 can be adapted directly into the paper; Section 3.2 provides implementation details for reproducibility.

### 3.1. Simplified description for the paper

Training samples are obtained by extracting 768 × 768-pixel crops from the original images. Candidate locations follow a spatial grid with a nominal stride of 512 pixels, corresponding to 256 pixels of overlap between neighboring unshifted crops. Crop positions are randomized between epochs within bounded neighborhoods, providing spatial variation while retaining the original image resolution. Consequently, realized overlaps vary across training crops.

Sampling emphasizes foreground: a candidate crop is retained if the union of loci and inoculum contains at least 128 pixels. To include examples of non-target appearance, 15% of the available strictly background-only candidates are additionally sampled independently within each source image. The quota is rounded upward and capped by availability; an image with background-only candidates contributes at least one such crop. This percentage refers to available background candidates, rather than the final training-set composition. Crops containing 1–127 foreground pixels are discarded. Foreground filtering occurs before data augmentation.

At image boundaries, candidate grids include the final valid crop position, and images smaller than a crop are padded. Validation and test evaluation use complete, unfiltered image coverage with 768 × 768-pixel patches and a 384-pixel stride (50% nominal overlap). Overlapping class probabilities are averaged before assigning the final class at each pixel. Additional edge overlap is allowed where the regular stride does not reach the image boundary.

### 3.2. Detailed description including static patching

Training uses a static cache of source regions. Anchors are placed at stride 512, with the final position `image_dimension − 768` appended where needed. Each anchor stores an image/mask region of side `patch_size + overlap = 1152` pixels, centered around the anchor's 768-pixel crop where source boundaries permit. Regions extending beyond small source images are padded.

At each epoch, one 768 × 768 crop is proposed per cached region. The total movement span per axis is bounded by the minimum of the configured overlap (384), stride minus one (511), and half the patch size (384). For an unconstrained interior anchor, this allows an offset from −192 to +192 pixels, sampled independently on each axis. Source and cache boundaries can narrow that interval. Origin and final-edge anchors remain fixed along their boundary axis. Crop sampling is reproducible from the base seed, fold, epoch, source identity, and region index.

Foreground counts are calculated inside the proposed final crop; foreground elsewhere in the cached region does not qualify it for retention. The foreground threshold and background quota in Section 3.1 are then applied per image. Cached RGB and mask content stays fixed, but crop positions, retained crop membership, and runtime augmentations can vary across epochs. Caching therefore does not make the model's training samples identical across epochs.

The configured `overlap: 384` controls cached-region extent and crop movement; nominal training-grid overlap is instead `768 − 512 = 256`. Scaled-context sampling is disabled. The configured Lanczos image resampling and foreground-preserving mask resampling describe the optional crop-resizing path; they do not introduce multiscale sampling in this protocol, and affine augmentation has its own interpolation settings.

Full-image validation has a separate deterministic patch cache. Validation and test inference include foreground and background regions without training foreground filtering. Ordinary standalone inference uses the configured 512-pixel stride; validation and test explicitly use the half-patch stride of 384 pixels.

Sources: [patch-cache implementation](src/data/patch_cache.py) and [patching specification](PATCHING_DESCRIPTION.md).

## 4. Preprocessing and data augmentation

Training crops receive the following Albumentations transformations in the listed order, followed by normalization and conversion to tensors. Geometric transformations are applied jointly to the image and target mask; intensity transformations affect only the image. Validation and test preprocessing use normalization without random augmentation.

| Transformation | Application probability | Parameters |
| --- | ---: | --- |
| Horizontal flip | 0.8 | Reflect horizontally |
| Vertical flip | 0.5 | Reflect vertically |
| Random right-angle rotation | 0.8 | Uniform choice among 0°, 90°, 180°, and 270° when invoked; identity is possible |
| Affine transformation | 0.4 | Translation independently within ±2% on each axis; scale 0.90–1.10; rotation −10° to +10°; no shear |
| Brightness and contrast | 0.2 | Brightness and contrast limits each −0.15 to +0.15 |
| Gamma | 0.2 | Gamma limit 90–110, corresponding to exponents 0.90–1.10 |
| CLAHE | 0.1 | Clip limit 1.0–2.0; tile grid 8 × 8 |
| Blur selection | 0.1 overall | Equal choice of Gaussian blur or defocus; Gaussian kernel 3 or 5, sigma 0.2–0.8; defocus radius 2–3, alias blur 0.1–0.3 |
| Gaussian noise | 0.05 | Installed default: zero mean, standard-deviation range 0.20–0.44 of the maximum intensity, independent per-channel noise |

Affine augmentation uses the installed defaults of bilinear image interpolation, nearest-neighbor mask interpolation, and constant zero fill outside the image. These preserve categorical target IDs and assign newly exposed target pixels to background. Gaussian-noise magnitude is inherited from Albumentations 2.0.8 rather than specified in the YAML; it should be reported with that version.

RGB values are normalized channel-wise as `(I / 255 − mean) / std`, using means `(0.485, 0.456, 0.406)` and standard deviations `(0.229, 0.224, 0.225)`. These are shared across all models.

Source: [augmentation pipeline](src/data/dataset.py).

## 5. Training objective

### 5.1. Adaptive loss composition

The objective combines pixel-wise categorical cross-entropy, soft Dice for each foreground class, and a topology-sensitive soft-clDice term for loci. For patch `i`, let `p_{i,c}(x)` be the softmax probability of class `c` at pixel `x`, and `y_{i,c}(x)` the corresponding one-hot target. With `N` pixels per patch,

$$
L_{\mathrm{CE},i}=-\frac{1}{N}\sum_x\log p_{i,y_i(x)}(x),
\qquad
L_{\mathrm{Dice},i,c}=1-\frac{2\sum_x p_{i,c}(x)y_{i,c}(x)+\epsilon}{\sum_x p_{i,c}(x)+\sum_x y_{i,c}(x)+\epsilon},
$$

where Dice smoothing is `ε = 10⁻⁶`. Cross-entropy is unweighted across classes. For each patch, the presence of loci and inoculum in the final transformed target selects the coefficients below.

| Patch target content | Cross-entropy | Loci Dice | Inoculum Dice | Loci soft-clDice |
| --- | ---: | ---: | ---: | ---: |
| Background only | 1 | 0 | 0 | 0 |
| Inoculum only | 1/2 | 0 | 1/2 | 0 |
| Loci only | 1/3 | 1/3 | 0 | 1/3 |
| Loci and inoculum | 1/4 | 1/4 | 1/4 | 1/4 |

The batch objective is

$$
L=\frac{1}{B}\sum_{i=1}^{B}\left[
 w_{i,\mathrm{CE}}L_{\mathrm{CE},i}
 +w_{i,\mathrm{loci}}L_{\mathrm{Dice},i,1}
 +w_{i,\mathrm{inoculum}}L_{\mathrm{Dice},i,2}
 +w_{i,\mathrm{topology}}L_{\mathrm{clDice},i}\right].
$$

Coefficients are applied literally. Terms with zero weight are skipped, and the composed patch losses are averaged with equal weight across the batch. The same adaptive formula is used for validation loss. Thus, background-only patches train through cross-entropy, and topology loss is evaluated only for patches containing target loci. These weights depend on class presence, not the relative pixel abundance of the classes. Loss calculations are promoted to float32 for numerical stability during mixed-precision training.

### 5.2. Loci soft-clDice and skeletonization depth

Let `p` and `y` denote the loci probability and binary loci target, and `S(·)` the differentiable soft skeleton computed by iterative morphological erosion and opening. Define

$$
T_{\mathrm{prec}}=\frac{\sum_x S(p)(x)y(x)+s}{\sum_x S(p)(x)+s},
\qquad
T_{\mathrm{sens}}=\frac{\sum_x S(y)(x)p(x)+s}{\sum_x S(y)(x)+s},
$$

$$
L_{\mathrm{clDice}}=1-\frac{2T_{\mathrm{prec}}T_{\mathrm{sens}}}{T_{\mathrm{prec}}+T_{\mathrm{sens}}},
\qquad s=1.
$$

The implemented erosion uses horizontal and vertical three-pixel neighborhoods; opening adds a 3 × 3 dilation. Skeletonization depth is computed automatically from the exact effective loci target supplied to the loss. For a target containing both foreground and background, let `d_max` be the maximum taxicab distance from foreground to background within the target. The target erosion bound is `r = max(0, d_max − 1)`, and the number of additional skeletonization iterations is

$$
K=10\left\lceil\frac{r+10}{10}\right\rceil.
$$

Empty and entirely foreground targets use `r = 0` under the implementation's boundary convention. The algorithm performs an initial skeleton calculation followed by `K` erosion/update steps. Counts are recomputed after cropping and again after augmentation or resizing, because these operations can change target thickness and boundary geometry. Validation loss targets use the corresponding calculation. The margin of 10 iterations and rounding to multiples of 10 provide additional depth and permit batching samples with equal counts; this target-based bound does not guarantee convergence of every predicted soft mask.

The YAML value `loss.iterations: 140` remains a fallback when automatic counts are unavailable or disabled. It is not the universal depth used by this cache-enabled protocol. No iteration CSV override is configured.

Sources: [loss composition](src/losses/combined.py), [soft skeletonization](src/metrics/segmentation.py), and [iteration calculation](src/data/soft_cldice_iterations.py).

## 6. Optimization, validation, and checkpoint selection

### 6.1. Optimization

| Setting | Shared value |
| --- | --- |
| Optimizer | AdamW |
| Initial encoder learning rate | 1 × 10⁻⁵ |
| Initial decoder/head learning rate | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁴ |
| AdamW defaults | β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸ |
| Training batch size | 4 |
| Maximum training duration | 40 epochs |
| Gradient clipping | Global gradient L2 norm limited to 1.0 |
| Precision | CUDA automatic mixed precision with gradient scaling; float32 loss components |
| Base random seed | 42 |

All encoder and decoder parameters remain trainable. Encoder parameters form one optimizer group, while all remaining trainable parameters, including the segmentation head, form the decoder group. The lower encoder learning rate gives pretrained parameters smaller updates than the randomly initialized decoder parameters. Training samples are shuffled each epoch. No gradient accumulation is configured.

ReduceLROnPlateau monitors validation loss in minimization mode. Both learning rates are multiplied by 0.5 after the number of consecutive non-improving epochs exceeds patience 5. A loss decrease must exceed the absolute threshold 0.001 to count as an improvement. Minimum learning rates are 10⁻⁷ for the encoder and 10⁻⁶ for the decoder. Scheduler changes made after validation apply to subsequent training.

### 6.2. Full-image validation and validation loss

Every validation image is evaluated from epoch 1, at every epoch, using deterministic overlapping patches with batch size 8. Each patch is inferred once, and its probabilities contribute to the stitched image. Image-level segmentation metrics are calculated after stitching and argmax.

Validation loss uses a strict non-overlapping subset of those patch predictions: Cartesian positions `0, 768, 1536, …` where a complete patch fits. An axis shorter than or equal to 768 uses position zero with padding as needed. Residual edge strips are represented in the stitched metrics, but are not added as overlapping loss patches. Background-only loss patches are included. The aggregate loss weights each selected patch equally, accounting for inference batches that contain different numbers of loss patches.

### 6.3. Selection score and stopping

The selection score is

$$
\mathrm{balanced}=\frac{\overline{\mathrm{Dice}}_{\mathrm{loci}}+
\overline{\mathrm{Dice}}_{\mathrm{inoculum}}+
\overline{\mathrm{clDice}}_{\mathrm{loci}}}{3},
$$

where each bar denotes the arithmetic mean of the metric over complete validation images. Dice uses hard class masks, and validation clDice uses hard loci masks with Zhang skeletonization. Training does not compute hard-clDice metrics; soft-clDice remains active in the loss.

The checkpoint with the highest `balanced` score is saved as `best_balanced.pt`. Any strictly higher score replaces it; equal scores retain the earlier checkpoint. Early stopping separately begins tracking the score at epoch 8, requires an improvement greater than 0.001, and stops after eight consecutive monitored epochs without such improvement. Thus, checkpoint replacement and the stopping counter use different improvement thresholds. Training may also terminate at the 40-epoch limit.

Sources: [optimizer](src/optim/factory.py), [scheduler](src/schedulers/factory.py), and [training/validation loop](src/engine/trainer.py).

## 7. Models and implementation provenance

The comparison uses the following four variants. All accept three RGB channels and predict three raw class logits. Encoders use ImageNet initialization and are fine-tuned; decoder/head parameters are initialized for the segmentation task. Each model is trained with the shared objective above.

| Model | Encoder | Decoder/head | Implementation repository |
| --- | --- | --- | --- |
| U-Net++ | ResNet50 | U-Net++ decoder | [Segmentation Models PyTorch (SMP)](https://github.com/qubvel-org/segmentation_models.pytorch) |
| SegFormer | MiT-B3 | Standard SegFormer decoder | [SMP](https://github.com/qubvel-org/segmentation_models.pytorch) |
| DeepLabV3+ | ResNet50 | DeepLabV3+ decoder | [SMP](https://github.com/qubvel-org/segmentation_models.pytorch) |
| HRNetV2 | W32 | FCN head | [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), integrated through the local adapter |

The following parameters describe the selected implementations, without reproducing their architecture designs. SMP defaults below were checked against installed version 0.5.0; MMSegmentation is version 1.2.2.

| Model | Relevant parameters |
| --- | --- |
| U-Net++ | Encoder depth 5; decoder channel widths `(512, 256, 128, 64, 32)`; instance normalization with learnable affine parameters; no decoder attention; no auxiliary classification head. Instance normalization and widths are inherited from project defaults when only encoder/model identity is replaced. |
| SegFormer | Encoder depth 5; decoder segmentation width 256; final upsampling factor 4; additional project refinement disabled; no auxiliary classification head. |
| DeepLabV3+ | Encoder depth 5; encoder output stride 16; decoder width 256; ASPP atrous rates `(12, 24, 36)`; separable ASPP enabled; ASPP dropout 0.5; final upsampling factor 4; no auxiliary classification head. These are installed SMP defaults used by the project factory. |
| HRNetV2-W32/FCN | Backbone branch widths `(32, 64, 128, 256)`; FCN consumes all four branches with resize-and-concatenate input transformation; head width 480; one 1 × 1 convolution; no concatenation of the head input after that convolution; head dropout disabled; SyncBatchNorm; bilinear final resizing with `align_corners=False`. |

The HRNet backbone is initialized from `open-mmlab://msra/hrnetv2_w32`. The adapter loads the upstream HRNet and FCN modules and returns logits at the input resolution. The project training objective supervises these logits; the MMSegmentation head's internal loss configuration does not replace that objective. HRNet uses the FCN head in this comparison. Output probabilities for all models are obtained with softmax during prediction.

**Batch-handling detail for the eventual DeepLabV3+ run:** the shared base configuration retains a final incomplete training batch (`drop_last: false` by default), while the existing all-model-eval DeepLabV3+ configuration sets `drop_last: true` to avoid a singleton batch in ASPP BatchNorm. If that variant is used, dropping the final incomplete training batch is a model-specific exception to the shared protocol and should be reported. The choice of model family alone does not change this loader setting.

Sources: [model factory](src/models/factory.py), [project defaults](src/utils/config.py), [HRNet adapter](src/models/hrnet.py), and [SMP 0.5.0 decoder implementations](https://github.com/qubvel-org/segmentation_models.pytorch/tree/v0.5.0/segmentation_models_pytorch/decoders).

## 8. Test prediction and evaluation methodology

The selected checkpoint is evaluated on complete test images using the deterministic 768-pixel patches and 384-pixel stride described above. Patches cover image edges, padded pixels are removed from the image reconstruction, and overlapping softmax probabilities are averaged with equal weight. The final prediction is the class with maximum averaged probability. The binary threshold setting of 0.5 has no role in these multiclass decisions.

Evaluation reports per-image Dice, IoU, precision, recall, and F1 for loci and inoculum, foreground-macro versions of these metrics, and loci clDice. For hard masks with counts `TP`, `FP`, and `FN`, Dice/F1 measures `2TP / (2TP + FP + FN)`, IoU measures `TP / (TP + FP + FN)`, precision measures `TP / (TP + FP)`, and recall measures `TP / (TP + FN)`. Implemented Dice and IoU add smoothing 10⁻⁶ to their numerators and denominators; precision, recall, and F1 use explicit empty-mask conventions. Two empty masks score one; precision/recall/F1 score zero when only one mask contains positives and its counterpart is empty.

Foreground-macro scores average over foreground classes present in either prediction or target for that image. A class absent from both is excluded from that image's macro average; if neither foreground class is present in either mask, the macro score is one. Dataset summaries average per-image scores equally, so larger images do not receive additional weight. The validation `balanced` score uses the two individual class Dice means, as defined in Section 6.3, rather than this presence-filtered foreground macro.

Hard loci clDice uses CPU Zhang skeletonization through scikit-image and the topology precision/sensitivity construction in Section 5.2, with smoothing 10⁻⁶ and hard masks. It is distinct from the differentiable, iteration-limited soft-clDice training term.

Available join masks support an additional, separate test evaluation because `join_masks.evaluation_enabled` is true. They are not merged into training labels. For this supplemental calculation, join foreground is merged into a copy of the loci target with inoculum precedence retained, and loci recovery is scored only inside the effective annotated join pixels. Predictions outside these regions do not contribute false positives to the join metric. Missing, mismatched, or empty effective join regions do not contribute to the corresponding mean. Ordinary full-image metrics continue to use the original loci/inoculum targets.

Predicted class masks and separate loci/inoculum probability maps are retained for inspection. These outputs support evaluation and do not define additional training targets.

Sources: [test evaluation](src/inference/test_evaluation.py), [prediction and stitching](src/inference/core.py), and [metric definitions](src/metrics/segmentation.py).

## 9. Leave-one-group-out generalization tests

### 9.1. Separate strain and medium protocols

Two separate experiments assess generalization to an unseen strain and an unseen growth medium. In leave-one-strain-out evaluation, all images of one strain form the outer test set. In leave-one-medium-out evaluation, all images of one medium form the outer test set. Each group is held out once within its respective experiment. This is leave-one-group-out evaluation, with multiple images potentially held out together.

The metadata CSV must provide `filename` and the selected grouping column (`strain` or `medium`). All usable metadata images participate independently of their original training/validation/test labels. For a given outer group, every image from that group is excluded before training patch construction or sampling, and a fresh model is trained on all remaining groups. These two experiments hold out one grouping factor at a time; they do not establish simultaneous exclusion of both strain and medium.

### 9.2. Prespecified training policy

The intended protocol uses `leave_one_out.mode: fast`: one training job per outer group, without inner cross-validation or a validation set. Target construction, patching, augmentation, loss, optimizer family, weight decay, and numerical training settings follow the shared configuration. Model identity follows Section 7 for whichever models are evaluated under this protocol.

The total number of epochs and encoder/decoder learning rates are defined before outer evaluation. Learning rates can remain constant or follow an explicitly predefined epoch schedule; they are not adapted using outer-group performance. A schedule entry's `start_epoch` is the first epoch that uses its rates, and the initial entry matches the configured optimizer rates. Early stopping and validation-driven checkpoint selection are disabled. The final-epoch checkpoint, `final.pt`, is evaluated on the held-out group using the same full-image prediction and metric procedure as the ordinary test workflow.

| Prespecified policy item | Strain holdouts | Medium holdouts |
| --- | --- | --- |
| Number of training epochs | **To be specified** | **To be specified** |
| Encoder learning rate or epoch schedule | **To be specified** | **To be specified** |
| Decoder learning rate or epoch schedule | **To be specified** | **To be specified** |

The values currently present in `leave-one-out.yaml` are not adopted as study decisions here. The final policy must be fixed independently of outer-test results and recorded for each evaluated model. The workflow derives reproducible stage seeds from the base seed and group/stage identity, initializes each model afresh, and stores the policy before final training/evaluation.

### 9.3. Aggregation

Report held-out-group metrics together with an equal-weight mean across groups and a pooled mean across held-out images. The group mean gives each strain or medium equal weight; the pooled image mean gives each image equal weight and therefore gives larger groups more influence. Here, “pooled image mean” is an average of image-level scores, not a single score from pooled pixel counts. The strain and medium protocols have separate summaries.

Sources: [leave-one-group-out workflow](src/leave_one_out.py), [group membership and seeds](src/data/leave_one_out.py), [fixed policies](src/utils/leave_one_out.py), and [aggregation](src/analysis/leave_one_out.py).

## 10. Reproducibility and reporting boundaries

The inspected environment contains PyTorch 2.11.0, SMP 0.5.0, Albumentations 2.0.8, and MMSegmentation 1.2.2. These versions identify the implementation inspected for this report; final paper versions and hardware should match the actual training environment. The configuration chooses the device automatically and enables mixed precision on CUDA. Seed 42 initializes Python, NumPy, and PyTorch; deterministic cuDNN behavior is requested and cuDNN benchmarking is disabled. These settings do not establish identical numerical results across different hardware or software versions.

Training and full-image validation caches are enabled. Data loading uses 16 workers, prefetch factor 4, pinned memory, and no persistent workers. The shared training loader retains incomplete final batches; the DeepLabV3+ exception is explained in Section 7. These settings affect execution and memory use and can be reported briefly alongside batch sizes.

The active pipeline uses fungal data only: auxiliary FIVES training is disabled by default. Scaled-context sampling, qualitative checkpoint comparison, periodic/explicit-epoch checkpoints, and last-checkpoint saving are inactive. Focal and Tversky terms are not active in the selected adaptive loss. The retained `best_balanced.pt` is the ordinary training checkpoint used for test evaluation; leave-one-group-out instead uses its prescribed final checkpoint.

Before adapting this report into the final paper, supply the dataset acquisition and annotation details, actual split membership or counts, final execution environment, and the prespecified leave-one-group-out policies. Check the effective saved configuration of each completed run against this protocol, particularly model defaults and any model-specific batch handling. No dataset counts, training outcomes, or evaluation scores are inferred in this report.

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from src.metrics.segmentation import soft_cldice_scores_from_probabilities


def _flatten_batch(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(tensor.shape[0], -1).float()


def _sigmoid_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits).float()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-6) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.view(probabilities.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probabilities * targets).sum(dim=1)
        denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
        dice_score = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return (self.bce_weight * bce_loss) + (self.dice_weight * dice_loss)


class BCEDiceSoftCLDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.3,
        dice_weight: float = 0.6,
        soft_cldice_weight: float = 0.1,
        iterations: int = 5,
        smooth: float = 1e-6,
        cldice_smooth: float = 1.0,
        *,
        soft_skeleton_checkpointing: dict | None = None,
    ) -> None:
        super().__init__()
        self.soft_skeleton_checkpointing = soft_skeleton_checkpointing
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.soft_cldice_weight = soft_cldice_weight
        self.bce_dice = BCEDiceLoss(
            bce_weight=bce_weight,
            dice_weight=dice_weight,
            smooth=smooth,
        )
        self.soft_cldice = SoftCLDiceLoss(
            iterations=iterations,
            smooth=cldice_smooth,
            soft_skeleton_checkpointing=soft_skeleton_checkpointing,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bce_dice_loss = self.bce_dice(logits, targets)
        soft_cldice_loss = self.soft_cldice(
            logits, targets, soft_cldice_iterations=soft_cldice_iterations,
            soft_cldice_sample_mask=soft_cldice_sample_mask,
        )
        return bce_dice_loss + (self.soft_cldice_weight * soft_cldice_loss)


class TverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-6) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = _sigmoid_logits(logits)
        probabilities = _flatten_batch(probabilities)
        targets = _flatten_batch(targets)

        true_positives = (probabilities * targets).sum(dim=1)
        false_positives = (probabilities * (1.0 - targets)).sum(dim=1)
        false_negatives = ((1.0 - probabilities) * targets).sum(dim=1)

        tversky_index = (true_positives + self.smooth) / (
            true_positives
            + (self.alpha * false_positives)
            + (self.beta * false_negatives)
            + self.smooth
        )
        return 1.0 - tversky_index.mean()


class CLDiceLoss(nn.Module):
    def __init__(
        self, iterations: int = 3, smooth: float = 1.0,
        *, soft_skeleton_checkpointing: dict | None = None,
    ) -> None:
        super().__init__()
        self.soft_skeleton_checkpointing = soft_skeleton_checkpointing
        self.iterations = iterations
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        probabilities = _sigmoid_logits(logits)
        return masked_soft_cldice_loss(
            probabilities, targets,
            self.iterations if soft_cldice_iterations is None else soft_cldice_iterations,
            self.smooth, soft_cldice_sample_mask,
            soft_skeleton_checkpointing=self.soft_skeleton_checkpointing,
        )


class SoftCLDiceLoss(nn.Module):
    def __init__(
        self, iterations: int = 3, smooth: float = 1.0,
        *, soft_skeleton_checkpointing: dict | None = None,
    ) -> None:
        super().__init__()
        self.soft_skeleton_checkpointing = soft_skeleton_checkpointing
        self.iterations = iterations
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        probabilities = _sigmoid_logits(logits)
        return masked_soft_cldice_loss(
            probabilities, targets,
            self.iterations if soft_cldice_iterations is None else soft_cldice_iterations,
            self.smooth, soft_cldice_sample_mask,
            soft_skeleton_checkpointing=self.soft_skeleton_checkpointing,
        )


class TverskySoftCLDiceLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        tversky_weight: float = 0.7,
        soft_cldice_weight: float = 0.3,
        iterations: int = 3,
        smooth: float = 1e-6,
        cldice_smooth: float = 1.0,
        *,
        soft_skeleton_checkpointing: dict | None = None,
    ) -> None:
        super().__init__()
        self.soft_skeleton_checkpointing = soft_skeleton_checkpointing
        self.tversky_weight = tversky_weight
        self.soft_cldice_weight = soft_cldice_weight
        self.tversky = TverskyLoss(alpha=alpha, beta=beta, smooth=smooth)
        self.soft_cldice = SoftCLDiceLoss(
            iterations=iterations, smooth=cldice_smooth,
            soft_skeleton_checkpointing=soft_skeleton_checkpointing,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tversky_loss = self.tversky(logits, targets)
        soft_cldice_loss = self.soft_cldice(
            logits, targets, soft_cldice_iterations=soft_cldice_iterations,
            soft_cldice_sample_mask=soft_cldice_sample_mask,
        )
        return (self.tversky_weight * tversky_loss) + (self.soft_cldice_weight * soft_cldice_loss)


def masked_soft_cldice_loss(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    iterations: int | torch.Tensor,
    smooth: float,
    sample_mask: torch.Tensor | None,
    *, soft_skeleton_checkpointing: dict | None = None,
) -> torch.Tensor:
    if sample_mask is None:
        return 1.0 - soft_cldice_scores_from_probabilities(
            probabilities, targets, iterations=iterations, smooth=smooth,
            soft_skeleton_checkpointing=soft_skeleton_checkpointing,
        ).mean()
    selected = sample_mask.to(device=targets.device, dtype=torch.bool)
    if not bool(selected.any().item()):
        return probabilities.sum() * 0.0
    if isinstance(iterations, torch.Tensor):
        iterations = iterations[selected]
    scores = soft_cldice_scores_from_probabilities(
        probabilities[selected], targets[selected], iterations=iterations, smooth=smooth,
        soft_skeleton_checkpointing=soft_skeleton_checkpointing,
    )
    return (1.0 - scores).sum() / targets.shape[0]


def soft_cldice_from_probabilities(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    iterations: int | torch.Tensor = 3,
    smooth: float = 1.0,
    *, soft_skeleton_checkpointing: dict | None = None,
) -> torch.Tensor:
    """Differentiable clDice loss for probabilities that are already normalized."""
    return 1.0 - soft_cldice_scores_from_probabilities(
        probabilities, targets, iterations=iterations, smooth=smooth,
        soft_skeleton_checkpointing=soft_skeleton_checkpointing,
    ).mean()


class MulticlassCEDiceLociCLDiceLoss(nn.Module):
    def __init__(
        self,
        cross_entropy_weight: float = 0.2,
        dice_weight: float = 0.5,
        loci_cldice_weight: float = 0.3,
        iterations: int = 30,
        smooth: float = 1e-6,
        cldice_smooth: float = 1.0,
        *,
        soft_skeleton_checkpointing: dict | None = None,
    ) -> None:
        super().__init__()
        self.soft_skeleton_checkpointing = soft_skeleton_checkpointing
        self.cross_entropy_weight = cross_entropy_weight
        self.dice_weight = dice_weight
        self.loci_cldice_weight = loci_cldice_weight
        self.iterations = iterations
        self.smooth = smooth
        self.cldice_smooth = cldice_smooth

    def _dice_loss(self, probabilities: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = _flatten_batch(probabilities)
        targets = _flatten_batch(targets)
        intersection = (probabilities * targets).sum(dim=1)
        denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
        return 1.0 - ((2.0 * intersection + self.smooth) / (denominator + self.smooth)).mean()

    def components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Autocast promotes cross-entropy during the training loss, but diagnostics
        # call this method outside autocast. A large FP16 reduction can overflow
        # even for finite logits, so keep all multiclass loss components in FP32.
        logits = logits.float()
        targets = targets.long()
        ce = F.cross_entropy(logits, targets)
        probabilities = torch.softmax(logits, dim=1)
        p_loci = probabilities[:, 1:2]
        p_inoculum = probabilities[:, 2:3]
        y_loci = (targets == 1).float().unsqueeze(1)
        y_inoculum = (targets == 2).float().unsqueeze(1)
        dice = 0.5 * (
            self._dice_loss(p_loci, y_loci)
            + self._dice_loss(p_inoculum, y_inoculum)
        )
        selected = soft_cldice_sample_mask
        if selected is None:
            selected = torch.ones(targets.shape[0], dtype=torch.bool, device=targets.device)
        else:
            selected = selected.to(device=targets.device, dtype=torch.bool)
        if bool(selected.any().item()):
            iterations = self.iterations if soft_cldice_iterations is None else soft_cldice_iterations
            if isinstance(iterations, torch.Tensor):
                iterations = iterations[selected]
            selected_scores = soft_cldice_scores_from_probabilities(
                p_loci[selected], y_loci[selected], iterations=iterations,
                smooth=self.cldice_smooth,
                soft_skeleton_checkpointing=self.soft_skeleton_checkpointing,
            )
            loci_cldice = (1.0 - selected_scores).sum() / targets.shape[0]
        else:
            loci_cldice = logits.sum() * 0.0
        return {"cross_entropy": ce, "dice": dice, "loci_cldice": loci_cldice}

    def forward_with_components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = self.components(
            logits, targets, soft_cldice_iterations, soft_cldice_sample_mask
        )
        total = (
            self.cross_entropy_weight * parts["cross_entropy"]
            + self.dice_weight * parts["dice"]
            + self.loci_cldice_weight * parts["loci_cldice"]
        )
        return total, parts

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_components(logits, targets, soft_cldice_iterations)[0]


class MulticlassAdaptivePatchLoss(nn.Module):
    _PATCH_TYPES = (
        "background_only",
        "inoculum_only",
        "loci_only",
        "loci_and_inoculum",
    )
    _TERMS = (
        "cross_entropy",
        "dice_loci",
        "dice_inoculum",
        "loci_cldice",
        "focal",
        "tversky_loci",
    )

    def __init__(
        self,
        patch_type_weights: Mapping[str, Mapping[str, float]] | None,
        iterations: int = 30,
        smooth: float = 1e-6,
        cldice_smooth: float = 1.0,
        weighting: str = "adaptive",
        fixed_weights: Mapping[str, float] | None = None,
        focal_gamma: float = 2.0,
        focal_alpha: list[float] | None = None,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        tversky_smooth: float = 1e-6,
        tversky_eps: float = 1e-7,
        *,
        soft_skeleton_checkpointing: dict | None = None,
    ) -> None:
        super().__init__()
        self.soft_skeleton_checkpointing = soft_skeleton_checkpointing
        from segmentation_models_pytorch.losses import TverskyLoss as SMPTverskyLoss

        for name, value in (("alpha", tversky_alpha), ("beta", tversky_beta),
                            ("smooth", tversky_smooth), ("eps", tversky_eps)):
            if not math.isfinite(value) or value < 0 or (name == "eps" and value == 0):
                raise ValueError(f"loss.tversky_{name} must be finite and "
                                 + ("positive." if name == "eps" else "non-negative."))
        if tversky_alpha + tversky_beta <= 0:
            raise ValueError("loss.tversky_alpha and loss.tversky_beta cannot both be zero.")
        self.loci_tversky = SMPTverskyLoss(
            mode="multiclass", classes=[1], alpha=tversky_alpha, beta=tversky_beta,
            smooth=tversky_smooth, eps=tversky_eps, gamma=1.0,
        )
        self.focal_gamma = float(focal_gamma)
        if not math.isfinite(self.focal_gamma) or self.focal_gamma < 0:
            raise ValueError("loss.focal_gamma must be finite and non-negative.")
        if focal_alpha is not None:
            if not isinstance(focal_alpha, (list, tuple)) or len(focal_alpha) != 3:
                raise ValueError("loss.focal_alpha must be null or three class weights.")
            if any(not math.isfinite(float(v)) or float(v) < 0 for v in focal_alpha):
                raise ValueError("loss.focal_alpha weights must be finite and non-negative.")
        self.register_buffer(
            "focal_alpha",
            None if focal_alpha is None else torch.tensor(focal_alpha, dtype=torch.float32),
        )
        self.iterations = iterations
        self.smooth = smooth
        self.cldice_smooth = cldice_smooth
        self.patch_type_weights = self._validate_weights(patch_type_weights)
        if weighting not in {"adaptive", "fixed"}:
            raise ValueError("loss.weighting must be 'adaptive' or 'fixed'.")
        self.weighting = weighting
        fixed = fixed_weights if fixed_weights is not None else dict.fromkeys(self._TERMS[:4], 0.25)
        try:
            self.fixed_weights = self._validate_weights(
                {name: fixed for name in self._PATCH_TYPES}, require_unit_sum=True
            )[0]
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid loss.fixed_weights: {error}") from error

    @classmethod
    def _validate_weights(
        cls,
        configured: Mapping[str, Mapping[str, float]] | None,
        require_unit_sum: bool = False,
    ) -> tuple[tuple[float, ...], ...]:
        if not isinstance(configured, Mapping):
            raise ValueError("loss.patch_type_weights must be a mapping.")
        if set(configured) != set(cls._PATCH_TYPES):
            raise ValueError(
                "loss.patch_type_weights must contain exactly: "
                + ", ".join(cls._PATCH_TYPES)
                + "."
            )

        rows: list[tuple[float, ...]] = []
        for patch_type in cls._PATCH_TYPES:
            values = configured[patch_type]
            if (not isinstance(values, Mapping) or not set(cls._TERMS[:4]) <= set(values)
                    or not set(values) <= set(cls._TERMS)):
                raise ValueError(
                    f"loss.patch_type_weights.{patch_type} must contain exactly: "
                    + ", ".join(cls._TERMS[:4])
                    + ", with optional focal and tversky_loci."
                )
            row = tuple(float(values.get(term, 0.0)) for term in cls._TERMS)
            if any(not math.isfinite(value) or value < 0.0 for value in row):
                raise ValueError(
                    f"loss.patch_type_weights.{patch_type} values must be finite "
                    "and non-negative."
                )
            if sum(row) <= 0.0:
                raise ValueError(
                    f"loss.patch_type_weights.{patch_type} must have a positive total weight."
                )
            # Adaptive rows are literal coefficients, including on/off tables.
            if require_unit_sum and not math.isclose(
                sum(row), 1.0, rel_tol=0.0, abs_tol=1.0e-6
            ):
                raise ValueError(
                    f"loss.patch_type_weights.{patch_type} values must sum to 1.0."
                )
            rows.append(row)
        return tuple(rows)

    def _dice_losses(
        self, probabilities: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        probabilities = _flatten_batch(probabilities)
        targets = _flatten_batch(targets)
        intersection = (probabilities * targets).sum(dim=1)
        denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
        return 1.0 - (
            (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        )

    def _focal_losses(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Categorical softmax focal loss, averaged over pixels per sample."""
        log_pt = F.log_softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        # expm1 preserves accuracy near one; clamp keeps fractional-gamma
        # gradients finite for probabilities rounded to exactly one.
        modulation = (-log_pt.expm1()).clamp_min(torch.finfo(log_pt.dtype).tiny).pow(self.focal_gamma)
        losses = -modulation * log_pt
        if self.focal_alpha is not None:
            losses = losses * self.focal_alpha.to(logits.device)[targets]
        return losses.flatten(1).mean(1)

    def _tversky_losses(self, probabilities: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """SMP score with spatial-only reduction, preserving independent patch losses."""
        return 1.0 - self.loci_tversky.compute_score(
            _flatten_batch(probabilities), _flatten_batch(targets),
            smooth=self.loci_tversky.smooth, eps=self.loci_tversky.eps, dims=(1,),
        )

    def components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = logits.float()
        targets = targets.long()
        batch_size = targets.shape[0]
        loci_present = (targets == 1).flatten(1).any(1)
        inoculum_present = (targets == 2).flatten(1).any(1)
        patch_type_indices = inoculum_present.long() + (2 * loci_present.long())
        weights = logits.new_tensor(self.patch_type_weights)[patch_type_indices]
        if self.weighting == "fixed":
            weights = logits.new_tensor(self.fixed_weights).expand(batch_size, -1)

        # A differentiable zero without evaluating any disabled loss or logits.
        zero = logits.flatten(1)[:, :0].sum(1)
        values = [zero for _ in self._TERMS]
        for index in (0, 4):
            selected = weights[:, index] != 0
            if bool(selected.any().item()):
                if index == 0:
                    losses = F.cross_entropy(
                        logits[selected], targets[selected], reduction="none"
                    ).flatten(1).mean(1)
                else:
                    losses = self._focal_losses(logits[selected], targets[selected])
                values[index] = zero.scatter(0, selected.nonzero().flatten(), losses)

        overlap_terms = (1, 2, 3, 5)
        selected_terms = weights[:, overlap_terms] != 0
        selected_terms[:, 3] &= loci_present
        if self.weighting == "adaptive":
            selected_terms = selected_terms & torch.stack(
                (loci_present, inoculum_present, loci_present, loci_present), dim=1
            )
            if soft_cldice_sample_mask is not None:
                selected_terms[:, 2] &= soft_cldice_sample_mask.to(
                    device=targets.device, dtype=torch.bool
                )
        overlap_samples = selected_terms.any(1)
        if bool(overlap_samples.any().item()):
            probabilities = torch.softmax(logits[overlap_samples], dim=1)
            overlap_targets = targets[overlap_samples]
            for column, index in enumerate(overlap_terms):
                selected = selected_terms[:, column]
                if not bool(selected.any().item()):
                    continue
                local_selected = selected[overlap_samples]
                class_id = 2 if index == 2 else 1
                prediction = probabilities[local_selected, class_id:class_id + 1]
                target = (overlap_targets[local_selected] == class_id).float().unsqueeze(1)
                if index == 3:
                    iterations = self.iterations if soft_cldice_iterations is None else soft_cldice_iterations
                    if isinstance(iterations, torch.Tensor):
                        iterations = iterations[selected]
                    losses = 1.0 - soft_cldice_scores_from_probabilities(
                        prediction, target, iterations=iterations, smooth=self.cldice_smooth,
                        soft_skeleton_checkpointing=self.soft_skeleton_checkpointing,
                    )
                elif index == 5:
                    losses = self._tversky_losses(prediction, target)
                else:
                    losses = self._dice_losses(prediction, target)
                values[index] = zero.scatter(0, selected.nonzero().flatten(), losses)

        parts = {"cross_entropy": values[0].mean(), "focal": values[4].mean(),
                 "loci_tversky": values[5].mean()}
        for index, name in enumerate((
            "weighted_cross_entropy", "weighted_loci_dice", "weighted_inoculum_dice",
            "weighted_loci_cldice", "weighted_focal", "weighted_loci_tversky",
        )):
            parts[name] = (weights[:, index] * values[index]).mean()
        for index, patch_type in enumerate(self._PATCH_TYPES):
            parts[f"patch_fraction_{patch_type}"] = (
                patch_type_indices == index
            ).float().mean()
        return parts

    def forward_with_components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = self.components(
            logits, targets, soft_cldice_iterations, soft_cldice_sample_mask
        )
        total = sum(parts[name] for name in (
            "weighted_cross_entropy",
            "weighted_focal",
            "weighted_loci_dice",
            "weighted_inoculum_dice",
            "weighted_loci_cldice",
            "weighted_loci_tversky",
        ))
        return total, parts

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_cldice_iterations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_components(
            logits, targets, soft_cldice_iterations
        )[0]


class MulticlassGeometryCEDiceLociCLDiceLoss(MulticlassCEDiceLociCLDiceLoss):
    def __init__(
        self,
        geometry_aware_ce_weight: float = 0.25,
        dice_weight: float = 0.55,
        soft_cldice_weight: float = 0.20,
        iterations: int = 30,
        smooth: float = 1e-6,
        cldice_smooth: float = 1.0,
        *,
        soft_skeleton_checkpointing: dict | None = None,
    ) -> None:
        super().__init__(
            cross_entropy_weight=0.0,
            dice_weight=dice_weight,
            loci_cldice_weight=soft_cldice_weight,
            iterations=iterations,
            smooth=smooth,
            cldice_smooth=cldice_smooth,
            soft_skeleton_checkpointing=soft_skeleton_checkpointing,
        )
        self.geometry_aware_ce_weight = geometry_aware_ce_weight
        self.soft_cldice_weight = soft_cldice_weight

    def components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        geometry_weights: torch.Tensor | None = None,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if geometry_weights is None:
            raise ValueError("Geometry-aware cross-entropy requires geometry weights.")
        logits = logits.float()
        targets = targets.long()
        geometry_weights = geometry_weights.float()
        if geometry_weights.ndim == 4 and geometry_weights.shape[1] == 1:
            geometry_weights = geometry_weights.squeeze(1)
        if geometry_weights.shape != targets.shape:
            raise ValueError(
                "Geometry weight shape must match target shape: "
                f"weights={tuple(geometry_weights.shape)}, targets={tuple(targets.shape)}."
            )
        if not bool(torch.isfinite(geometry_weights).all().item()):
            raise ValueError("Geometry weights must be finite.")
        if bool((geometry_weights < 1.0).any().item()):
            raise ValueError("Geometry weights must not reduce any pixel below 1.")

        pixel_ce = F.cross_entropy(logits, targets, reduction="none")
        geometry_ce = (geometry_weights * pixel_ce).sum() / geometry_weights.sum().clamp_min(
            1.0e-6
        )
        probabilities = torch.softmax(logits, dim=1)
        p_loci = probabilities[:, 1:2]
        p_inoculum = probabilities[:, 2:3]
        y_loci = (targets == 1).float().unsqueeze(1)
        y_inoculum = (targets == 2).float().unsqueeze(1)
        dice = 0.5 * (
            self._dice_loss(p_loci, y_loci)
            + self._dice_loss(p_inoculum, y_inoculum)
        )
        selected = soft_cldice_sample_mask
        if selected is None:
            selected = torch.ones(targets.shape[0], dtype=torch.bool, device=targets.device)
        else:
            selected = selected.to(device=targets.device, dtype=torch.bool)
        if bool(selected.any().item()):
            iterations = self.iterations if soft_cldice_iterations is None else soft_cldice_iterations
            if isinstance(iterations, torch.Tensor):
                iterations = iterations[selected]
            scores = soft_cldice_scores_from_probabilities(
                p_loci[selected], y_loci[selected], iterations=iterations, smooth=self.cldice_smooth,
                soft_skeleton_checkpointing=self.soft_skeleton_checkpointing,
            )
            loci_cldice = (1.0 - scores).sum() / targets.shape[0]
        else:
            loci_cldice = logits.sum() * 0.0
        return {
            "geometry_aware_ce": geometry_ce,
            "dice": dice,
            "loci_cldice": loci_cldice,
        }

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        geometry_weights: torch.Tensor | None = None,
        soft_cldice_iterations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_components(
            logits, targets, geometry_weights, soft_cldice_iterations
        )[0]

    def forward_with_components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        geometry_weights: torch.Tensor | None = None,
        soft_cldice_iterations: torch.Tensor | None = None,
        soft_cldice_sample_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = self.components(
            logits, targets, geometry_weights, soft_cldice_iterations, soft_cldice_sample_mask
        )
        total = (
            self.geometry_aware_ce_weight * parts["geometry_aware_ce"]
            + self.dice_weight * parts["dice"]
            + self.soft_cldice_weight * parts["loci_cldice"]
        )
        return total, parts

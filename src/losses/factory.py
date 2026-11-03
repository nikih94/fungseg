from __future__ import annotations

from typing import Any

from torch import nn

from src.losses.combined import (
    BCEDiceLoss,
    BCEDiceSoftCLDiceLoss,
    CLDiceLoss,
    MulticlassAdaptivePatchLoss,
    MulticlassCEDiceLociCLDiceLoss,
    MulticlassGeometryCEDiceLociCLDiceLoss,
    SoftCLDiceLoss,
    TverskyLoss,
    TverskySoftCLDiceLoss,
)


def build_loss(config: dict[str, Any]):
    loss_name = config["name"].lower()
    if loss_name == "multiclass_adaptive_patch_ce_dice_loci_cldice":
        return MulticlassAdaptivePatchLoss(
            soft_skeleton_checkpointing=config.get("soft_skeleton_checkpointing"),
            patch_type_weights=config.get("patch_type_weights"),
            weighting=str(config.get("weighting", "adaptive")),
            fixed_weights=config.get("fixed_weights"),
            focal_gamma=float(config.get("focal_gamma", 2.0)),
            focal_alpha=config.get("focal_alpha"),
            tversky_alpha=float(config.get("tversky_alpha", 0.3)),
            tversky_beta=float(config.get("tversky_beta", 0.7)),
            tversky_smooth=float(config.get("tversky_smooth", 1e-6)),
            tversky_eps=float(config.get("tversky_eps", 1e-7)),
            iterations=int(config.get("iterations", 30)),
            smooth=float(config.get("smooth", 1e-6)),
            cldice_smooth=float(config.get("cldice_smooth", 1.0)),
        )
    if loss_name == "multiclass_geometry_ce_dice_loci_cldice":
        return MulticlassGeometryCEDiceLociCLDiceLoss(
            soft_skeleton_checkpointing=config.get("soft_skeleton_checkpointing"),
            geometry_aware_ce_weight=float(config.get("geometry_aware_ce_weight", 0.25)),
            dice_weight=float(config.get("dice_weight", 0.55)),
            soft_cldice_weight=float(config.get("soft_cldice_weight", 0.20)),
            iterations=int(config.get("iterations", 30)),
            smooth=float(config.get("smooth", 1e-6)),
            cldice_smooth=float(config.get("cldice_smooth", 1.0)),
        )
    if loss_name == "multiclass_ce_dice_loci_cldice":
        return MulticlassCEDiceLociCLDiceLoss(
            soft_skeleton_checkpointing=config.get("soft_skeleton_checkpointing"),
            cross_entropy_weight=float(config.get("cross_entropy_weight", 0.2)),
            dice_weight=float(config.get("dice_weight", 0.5)),
            loci_cldice_weight=float(config.get("loci_cldice_weight", 0.3)),
            iterations=int(config.get("iterations", 30)),
            smooth=float(config.get("smooth", 1e-6)),
            cldice_smooth=float(config.get("cldice_smooth", 1.0)),
        )
    if loss_name in {"bce_with_logits", "bce", "binary_cross_entropy_with_logits"}:
        return nn.BCEWithLogitsLoss()
    if loss_name == "bce_dice":
        return BCEDiceLoss(
            bce_weight=float(config.get("bce_weight", 0.5)),
            dice_weight=float(config.get("dice_weight", 0.5)),
            smooth=float(config.get("smooth", 1e-6)),
        )
    if loss_name in {"bce_dice_cldice", "bce_dice_soft_cldice", "bcedicecldice"}:
        return BCEDiceSoftCLDiceLoss(
            soft_skeleton_checkpointing=config.get("soft_skeleton_checkpointing"),
            bce_weight=float(config.get("bce_weight", 0.3)),
            dice_weight=float(config.get("dice_weight", 0.6)),
            soft_cldice_weight=float(config.get("soft_cldice_weight", 0.1)),
            iterations=int(config.get("iterations", 5)),
            smooth=float(config.get("smooth", 1e-6)),
            cldice_smooth=float(config.get("cldice_smooth", 1.0)),
        )
    if loss_name == "tversky":
        return TverskyLoss(
            alpha=float(config.get("alpha", 0.3)),
            beta=float(config.get("beta", 0.7)),
            smooth=float(config.get("smooth", 1e-6)),
        )
    if loss_name == "cldice":
        return CLDiceLoss(
            soft_skeleton_checkpointing=config.get("soft_skeleton_checkpointing"),
            iterations=int(config.get("iterations", 3)),
            smooth=float(config.get("cldice_smooth", config.get("smooth", 1.0))),
        )
    if loss_name in {"soft_cldice", "softcldice"}:
        return SoftCLDiceLoss(
            soft_skeleton_checkpointing=config.get("soft_skeleton_checkpointing"),
            iterations=int(config.get("iterations", 3)),
            smooth=float(config.get("cldice_smooth", config.get("smooth", 1.0))),
        )
    if loss_name in {"tversky_soft_cldice", "tversky_softcldice"}:
        return TverskySoftCLDiceLoss(
            soft_skeleton_checkpointing=config.get("soft_skeleton_checkpointing"),
            alpha=float(config.get("alpha", 0.3)),
            beta=float(config.get("beta", 0.7)),
            tversky_weight=float(config.get("tversky_weight", 0.7)),
            soft_cldice_weight=float(config.get("soft_cldice_weight", 0.3)),
            iterations=int(config.get("iterations", 3)),
            smooth=float(config.get("smooth", 1e-6)),
            cldice_smooth=float(config.get("cldice_smooth", 1.0)),
        )
    raise ValueError(f"Unsupported loss name: {config['name']}")

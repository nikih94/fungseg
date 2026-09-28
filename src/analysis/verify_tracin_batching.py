from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.analysis.tracin import TracinAdaptiveLoss, load_tracin_config
from src.losses.factory import build_loss
from src.utils.checkpoint import make_tracin_checkpoint_load_func


class TinySegmentationModel(nn.Module):
    """Small Conv2d segmentation model used only by this numerical verifier."""

    def __init__(self) -> None:
        super().__init__()
        self.segmentation_head = nn.Conv2d(1, 3, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.segmentation_head(inputs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify adaptive-loss and TracIn equivalence between batch size 1 "
            "and Captum sample-wise batched gradients."
        )
    )
    parser.add_argument("--config", default="tracin-config.yaml")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1.0e-5)
    parser.add_argument("--rtol", type=float, default=1.0e-4)
    return parser.parse_args()


def build_mixed_category_data() -> tuple[torch.Tensor, torch.Tensor]:
    """Return one patch from each adaptive-loss category."""
    generator = torch.Generator().manual_seed(20260911)
    images = torch.randn((4, 1, 8, 8), generator=generator)
    targets = torch.zeros((4, 8, 8), dtype=torch.long)
    targets[1, 1:7, 1:7] = 1
    targets[2, 1:5, 1:7] = 1
    targets[2, 5:7, 2:6] = 2
    targets[3, 2:6, 2:6] = 2
    encoded = torch.zeros((4, 9, 8), dtype=torch.long)
    encoded[:, :-1] = targets
    encoded[:, -1, 0] = torch.tensor([0, 4, 6, 0])
    return images, encoded


def verify_loss_equivalence(
    loss_config: dict, encoded_targets: torch.Tensor, *, atol: float, rtol: float
) -> tuple[float, float, float]:
    generator = torch.Generator().manual_seed(314159)
    logits = torch.randn((4, 3, 8, 8), generator=generator)
    batched_loss = TracinAdaptiveLoss(
        build_loss(loss_config), reduction="mean"
    )(logits, encoded_targets)
    individual_losses = torch.stack([
        TracinAdaptiveLoss(build_loss(loss_config), reduction="mean")(
            logits[index:index + 1], encoded_targets[index:index + 1]
        )
        for index in range(logits.shape[0])
    ])
    individual_mean = individual_losses.mean()
    torch.testing.assert_close(batched_loss, individual_mean, atol=atol, rtol=rtol)
    return (
        float(batched_loss),
        float(individual_mean),
        float((batched_loss - individual_mean).abs()),
    )


def _save_checkpoint(path: Path, model: nn.Module, learning_rate: float) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "learning_rate_metadata": {
                "tracin_learning_rates": {
                    "timing": "used_during_epoch",
                    "values_by_group": {"decoder": learning_rate},
                    "default_group_name": "decoder",
                    "default_value": learning_rate,
                }
            },
        },
        path,
    )


def verify_tracin_equivalence(
    loss_config: dict,
    images: torch.Tensor,
    encoded_targets: torch.Tensor,
    *,
    batch_size: int,
    atol: float,
    rtol: float,
) -> tuple[float, float]:
    if batch_size <= 1:
        raise ValueError("--batch-size must be greater than 1 for this comparison.")
    from captum.influence import TracInCP

    dataset = TensorDataset(images, encoded_targets)
    with tempfile.TemporaryDirectory() as temporary_directory:
        checkpoint_dir = Path(temporary_directory)
        checkpoint_model = TinySegmentationModel()
        generator = torch.Generator().manual_seed(271828)
        checkpoints = []
        for index, learning_rate in enumerate((0.05, 0.0125), start=1):
            with torch.no_grad():
                checkpoint_model.segmentation_head.weight.copy_(
                    torch.randn(
                        checkpoint_model.segmentation_head.weight.shape,
                        generator=generator,
                    )
                )
                checkpoint_model.segmentation_head.bias.copy_(
                    torch.randn(
                        checkpoint_model.segmentation_head.bias.shape,
                        generator=generator,
                    )
                )
            checkpoint = checkpoint_dir / f"epoch_{index:03d}.pt"
            _save_checkpoint(checkpoint, checkpoint_model, learning_rate)
            checkpoints.append(str(checkpoint))

        def build_analysis(*, batched: bool) -> tuple[TracInCP, DataLoader]:
            model = TinySegmentationModel().eval()
            effective_batch_size = min(batch_size, len(dataset)) if batched else 1
            loader = DataLoader(
                dataset, batch_size=effective_batch_size, shuffle=False
            )
            analysis = TracInCP(
                model=model,
                train_dataset=loader,
                checkpoints=checkpoints,
                checkpoints_load_func=make_tracin_checkpoint_load_func("decoder"),
                layers=["segmentation_head"],
                loss_fn=TracinAdaptiveLoss(
                    build_loss(loss_config),
                    reduction="mean" if batched else "none",
                ),
                batch_size=effective_batch_size,
                sample_wise_grads_per_batch=batched,
            )
            return analysis, loader

        reference_analysis, reference_loader = build_analysis(batched=False)
        batched_analysis, batched_loader = build_analysis(batched=True)
        with torch.enable_grad():
            reference = reference_analysis.influence(reference_loader, k=None)
            batched = batched_analysis.influence(batched_loader, k=None)
        torch.testing.assert_close(batched, reference, atol=atol, rtol=rtol)
        difference = (batched - reference).abs()
        return float(difference.max()), float(reference.abs().max())


def run_verification(
    config_path: str | Path,
    *,
    batch_size: int = 4,
    atol: float = 1.0e-5,
    rtol: float = 1.0e-4,
) -> dict[str, float]:
    config = load_tracin_config(config_path)
    images, encoded_targets = build_mixed_category_data()
    batched_loss, individual_mean, loss_difference = verify_loss_equivalence(
        config["loss"], encoded_targets, atol=atol, rtol=rtol
    )
    influence_difference, influence_scale = verify_tracin_equivalence(
        config["loss"], images, encoded_targets,
        batch_size=batch_size, atol=atol, rtol=rtol,
    )
    return {
        "batched_loss": batched_loss,
        "mean_individual_loss": individual_mean,
        "loss_max_abs_difference": loss_difference,
        "influence_max_abs_difference": influence_difference,
        "influence_max_abs_value": influence_scale,
    }


def main() -> None:
    args = parse_args()
    result = run_verification(
        args.config,
        batch_size=args.batch_size,
        atol=args.atol,
        rtol=args.rtol,
    )
    print("Adaptive loss equivalence: PASS")
    print(f"  batched loss:                 {result['batched_loss']:.10g}")
    print(f"  mean of batch-size-1 losses: {result['mean_individual_loss']:.10g}")
    print(f"  max absolute difference:     {result['loss_max_abs_difference']:.10g}")
    print("TracIn influence equivalence: PASS")
    print(f"  max absolute difference:     {result['influence_max_abs_difference']:.10g}")
    print(f"  max absolute influence:      {result['influence_max_abs_value']:.10g}")


if __name__ == "__main__":
    main()

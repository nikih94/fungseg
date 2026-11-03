"""Config-defined full-image composite scores shared by validation and evaluation."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def composite_definitions(config: dict) -> dict:
    """Use only configured definitions; never invent a balanced recipe."""
    return config.get("validation", {}).get("full_image", {}).get("composite_metrics", {})


def composite_score(name: str, definition: Mapping, metrics: Mapping) -> float:
    weights = definition["weights"]
    if not weights:
        raise ValueError(f"Composite metric {name!r} requires weights.")
    terms = []
    for metric, weight in weights.items():
        try:
            value, weight = float(metrics[metric]), float(weight)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Composite metric {name!r} requires unavailable metric {metric!r}.") from exc
        if not math.isfinite(value) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Composite metric {name!r} has non-finite values or invalid weight for {metric!r}.")
        terms.append(weight * value)
    if not math.isclose(sum(float(w) for w in weights.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"Composite metric {name!r} weights must sum to 1.0.")
    return sum(terms)


def evaluation_composites(metrics: Mapping[str, Any], config: dict) -> dict[str, float]:
    """Translate saved hard-mask metrics to validation's full-image vocabulary."""
    definitions = composite_definitions(config)
    if not definitions:
        return {}
    multiclass = config.get("segmentation", {}).get("mode", "binary") == "multiclass"
    base = {f"{key}_per_image": value for key, value in metrics.items()}
    if multiclass:
        # Validation's dice_per_image is the arithmetic mean of BOTH classes,
        # whereas dice_macro_foreground may exclude an absent class.
        try:
            base["dice_per_image"] = (float(metrics["dice_loci"]) + float(metrics["dice_inoculum"])) / 2
        except (KeyError, TypeError, ValueError):
            base.pop("dice_per_image", None)
        base["iou_per_image"] = metrics.get("iou_macro_foreground")
        base["cldice_per_image"] = metrics.get("cldice_loci")
    elif config.get("segmentation", {}).get("target") == "loci":
        base["cldice_loci_per_image"] = metrics.get("cldice")
    return {name: composite_score(name, definition, base) for name, definition in definitions.items()}

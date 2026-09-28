"""Layer selection and shared batched gradients for TracIn analysis."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader


def normalize_layers(value: Any) -> dict[str, Any]:
    if value == "auto":
        return {"mode": "last_n", "scope": "head", "count": 1}
    if isinstance(value, list):
        value = {"mode": "names", "names": value}
    if not isinstance(value, dict):
        raise ValueError("layers must be auto, a name list, or a selection mapping.")
    if value.get("mode") == "names":
        names = value.get("names")
        if (not isinstance(names, list) or not names
                or any(not isinstance(n, str) or not n.strip() for n in names)
                or len(set(names)) != len(names) or set(value) - {"mode", "names"}):
            raise ValueError("layers.names must contain unique non-empty module names only.")
        return {"mode": "names", "names": names}
    if value.get("mode") == "last_n":
        count, scope = value.get("count"), value.get("scope", "all")
        if (type(count) is not int or count <= 0 or not isinstance(scope, str) or scope not in {"all", "encoder", "decoder", "head"}
                or set(value) - {"mode", "scope", "count"}):
            raise ValueError("last_n requires a positive integer count and scope all/encoder/decoder/head.")
        return {"mode": "last_n", "scope": scope, "count": count}
    raise ValueError("layers.mode must be names or last_n.")


def unsupported_reason(module: nn.Module) -> str:
    if type(module) not in (nn.Conv2d, nn.Linear):
        return "Captum supports ordinary Conv2d and Linear only"
    if isinstance(module, nn.Conv2d):
        if module.groups != 1:
            return "grouped/depthwise convolution is unsupported by Captum"
        if isinstance(module.padding, str) or module.padding_mode != "zeros":
            return "string or nonzero padding mode is unsupported by Captum"
    if not all(p.requires_grad for p in module.parameters(recurse=False)):
        return "frozen parameters"
    return ""


def layer_catalog(model: nn.Module, optimizer_config: dict[str, Any]) -> list[dict[str, Any]]:
    encoder_ids = {id(p) for p in model.encoder.parameters()} if hasattr(model, "encoder") else set()
    head = getattr(model, "segmentation_head", None)
    head_ids = {id(module) for module in head.modules()} if isinstance(head, nn.Module) else set()
    split_groups = "encoder_lr" in optimizer_config
    rows, order = [], 0
    for name, module in model.named_modules():
        params = list(module.parameters(recurse=False))
        if not params:
            continue
        in_encoder = [id(p) in encoder_ids for p in params]
        scope = "encoder" if all(in_encoder) else "head" if id(module) in head_ids else "decoder"
        reason = unsupported_reason(module)
        if any(in_encoder) and not all(in_encoder):
            reason = "parameters span optimizer groups"
        if not reason:
            order += 1
        rows.append({"name": name, "type": type(module).__name__, "scope": scope,
                     "eligible_order": order if not reason else None,
                     "parameter_count": sum(p.numel() for p in params),
                     "optimizer_group": ("encoder" if all(in_encoder) else "decoder") if split_groups else "default",
                     "unsupported_reason": reason})
    return rows


def resolve_layers(model: nn.Module, configured: Any = "auto") -> list[str]:
    selection = normalize_layers(configured)
    catalog = layer_catalog(model, {})
    by_name = {row["name"]: row for row in catalog}
    if selection["mode"] == "names":
        names = selection["names"]
    else:
        candidates = [r["name"] for r in catalog if not r["unsupported_reason"]
                      and (selection["scope"] == "all" or r["scope"] == selection["scope"])]
        if selection["count"] > len(candidates):
            raise ValueError(f"Requested {selection['count']} layers but only {len(candidates)} eligible in {selection['scope']}.")
        names = candidates[-selection["count"]:]
    seen = set()
    modules = dict(model.named_modules())
    for name in names:
        if name not in by_name or by_name[name]["unsupported_reason"]:
            reason = by_name.get(name, {}).get("unsupported_reason", "unknown or non-parameter module")
            raise ValueError(f"Unsupported TracIn layer {name!r}: {reason}")
        for p in modules[name].parameters(recurse=False):
            if id(p) in seen:
                raise ValueError("Selected layers share parameters; select each parameter only once.")
            seen.add(id(p))
    return list(names)


def checkpoint_rates(payload: dict[str, Any], groups: Sequence[str]) -> dict[str, float]:
    metadata = payload.get("learning_rate_metadata", {}).get("tracin_learning_rates", {})
    if metadata.get("timing") != "used_during_epoch":
        raise ValueError("Checkpoint must record learning rates used_during_epoch.")
    values = metadata.get("values_by_group", {})
    result = {}
    for group in groups:
        if group not in values:
            raise ValueError(f"Checkpoint has no saved learning rate for {group!r}.")
        rate = float(values[group])
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(f"Invalid saved learning rate for {group!r}.")
        result[group] = rate
    return result


def batch_layer_gradients(model: nn.Module, layers: Sequence[str], inputs: torch.Tensor,
                          targets: torch.Tensor, loss: nn.Module) -> dict[str, tuple[torch.Tensor, ...]]:
    # Isolate the dependency on Captum internals here; numerical tests compare with autograd.
    from captum._utils.sample_gradient import SampleGradientWrapper
    modules = dict(model.named_modules())
    selected = [modules[name] for name in layers]
    for module in selected:
        for parameter in module.parameters(recurse=False):
            if hasattr(parameter, "sample_grad"):
                del parameter.sample_grad
    wrapper = SampleGradientWrapper(model, selected)
    try:
        wrapper.add_hooks()
        with torch.enable_grad():
            # Captum registers hooks on both layer inputs and outputs.
            differentiable_inputs = inputs.detach().clone().requires_grad_(True)
            value = loss(model(differentiable_inputs), targets)
            wrapper.compute_param_sample_gradients(value, loss_mode="mean")
        result = {}
        for name, module in zip(layers, selected):
            grads = []
            for p in module.parameters(recurse=False):
                if not hasattr(p, "sample_grad"):
                    raise ValueError(f"Selected layer {name!r} did not contribute to the loss.")
                grads.append(p.sample_grad.detach().flatten(1).cpu())
            result[name] = tuple(grads)
        return result
    finally:
        wrapper.remove_hooks()
        model.zero_grad(set_to_none=True)
        for module in selected:
            for p in module.parameters(recurse=False):
                if hasattr(p, "sample_grad"):
                    del p.sample_grad


def compute_layer_influence(model: nn.Module, layers: Sequence[str], layer_groups: dict[str, str],
                            checkpoints: Sequence[tuple[int, Path]], train_loader: DataLoader,
                            val_loader: DataLoader, loss: nn.Module, *, write_layer_scores: bool = True,
                            show_progress: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One backward per batch/checkpoint; CPU validation gradients and score blocks."""
    shape = (len(val_loader.dataset), len(train_loader.dataset))
    combined = torch.zeros(shape, dtype=torch.float64)
    per_layer = {name: torch.zeros_like(combined) for name in layers} if write_layer_scores else {}
    model.eval()
    parameters = list(model.parameters())
    original_flags = [p.requires_grad for p in parameters]
    modules = dict(model.named_modules())
    selected_ids = {id(p) for name in layers for p in modules[name].parameters(recurse=False)}
    try:
        for p in parameters:
            p.requires_grad_(id(p) in selected_ids)
        for epoch, path in checkpoints:
            payload = torch.load(path, map_location="cpu")
            rates = checkpoint_rates(payload, list(layer_groups.values()))
            model.load_state_dict(payload["model_state_dict"])
            del payload
            model.eval()
            if show_progress:
                print(f"TracIn epoch {epoch}: gradients for {len(layers)} layers, {len(val_loader)} validation / {len(train_loader)} training batches", flush=True)
            validation_grads = [batch_layer_gradients(model, layers, x, y, loss) for x, y in val_loader]
            train_start = 0
            for batch_index, (x, y) in enumerate(train_loader):
                train_grads = batch_layer_gradients(model, layers, x, y, loss)
                val_start = 0
                for val_grads in validation_grads:
                    val_count = val_grads[layers[0]][0].shape[0]
                    block = (slice(val_start, val_start + val_count), slice(train_start, train_start + len(x)))
                    for name in layers:
                        contribution = sum(v @ t.T for v, t in zip(val_grads[name], train_grads[name]))
                        contribution = contribution.to(torch.float64) * rates[layer_groups[name]]
                        combined[block] += contribution
                        if write_layer_scores:
                            per_layer[name][block] += contribution
                    val_start += val_count
                train_start += len(x)
                if show_progress:
                    print(f"TracIn epoch {epoch}: training batch {batch_index + 1}/{len(train_loader)}", flush=True)
                del train_grads
            del validation_grads, val_grads
        if write_layer_scores:
            # Use the very same accumulated diagnostics to define the primary score.
            combined.zero_()
            for scores in per_layer.values():
                combined.add_(scores)
        return combined, per_layer
    finally:
        for p, flag in zip(parameters, original_flags):
            p.requires_grad_(flag)

from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import math
import random
from typing import Any

import torch
from torch.utils.data import Sampler, WeightedRandomSampler

from src.patching import PatchRecord


def patch_distribution(records: list[PatchRecord]) -> dict[str, Any]:
    by_source = Counter(record.source_id for record in records)
    background_only_count = sum(record.is_background_only for record in records)
    by_scale_label = Counter(record.scale_label for record in records)
    by_resolution_bucket = Counter(record.resolution_bucket for record in records)
    by_bucket_source = Counter(
        f"{record.resolution_bucket}::{record.source_id}" for record in records
    )
    return {
        "total_patches": len(records),
        "background_only_patches": background_only_count,
        "by_source": dict(sorted(by_source.items())),
        "by_scale_label": dict(sorted(by_scale_label.items())),
        "by_resolution_bucket": dict(sorted(by_resolution_bucket.items())),
        "by_resolution_bucket_source": dict(sorted(by_bucket_source.items())),
    }


def _resolve_samples_per_epoch(value: Any, records: list[PatchRecord]) -> int:
    if value is None or str(value).strip().lower() == "native_patch_count":
        native_count = sum(1 for record in records if record.scale_label in {"native", "normal"})
        return native_count or len(records)
    return int(value)


def build_balanced_resolution_source_sampler(
    records: list[PatchRecord],
    sampling_config: dict[str, Any],
    generator: torch.Generator | None = None,
) -> tuple[WeightedRandomSampler | None, dict[str, Any]]:
    strategy = str(sampling_config.get("strategy", "none")).strip().lower()
    if strategy in {"none", "natural", "shuffle"}:
        return None, {"enabled": False, "strategy": strategy}
    if strategy != "balanced_resolution_source":
        raise ValueError(f"Unsupported sampling strategy: {sampling_config.get('strategy')}")
    if not records:
        return None, {"enabled": False, "strategy": strategy, "reason": "empty_records"}

    bucket_source_counts = Counter(
        (record.resolution_bucket, record.source_id) for record in records
    )
    bucket_sources: dict[str, set[str]] = defaultdict(set)
    for bucket, source_id in bucket_source_counts:
        bucket_sources[bucket].add(source_id)

    weights = []
    for record in records:
        source_patch_count = bucket_source_counts[(record.resolution_bucket, record.source_id)]
        source_count = len(bucket_sources[record.resolution_bucket])
        weights.append(1.0 / max(source_patch_count * source_count, 1))

    samples_per_epoch = _resolve_samples_per_epoch(
        sampling_config.get("samples_per_epoch", "native_patch_count"),
        records,
    )
    replacement = bool(sampling_config.get("replacement", True))
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=samples_per_epoch,
        replacement=replacement,
        generator=generator,
    )

    total_weight = float(sum(weights))
    bucket_weight = defaultdict(float)
    source_weight = defaultdict(float)
    for record, weight in zip(records, weights):
        bucket_weight[record.resolution_bucket] += weight
        source_weight[f"{record.resolution_bucket}::{record.source_id}"] += weight

    effective_samples_by_bucket = {
        bucket: samples_per_epoch * (weight / total_weight)
        for bucket, weight in sorted(bucket_weight.items())
    }
    diagnostics = {
        "enabled": True,
        "strategy": strategy,
        "samples_per_epoch": samples_per_epoch,
        "replacement": replacement,
        "total_weight": total_weight,
        "weight_by_resolution_bucket": dict(sorted(bucket_weight.items())),
        "weight_by_resolution_bucket_source": dict(sorted(source_weight.items())),
        "effective_samples_per_bucket": effective_samples_by_bucket,
    }
    return sampler, diagnostics


class InoculumBatchSampler(Sampler[list[int]]):
    """Spread inoculum deterministically, optionally omitting one incomplete batch."""

    def __init__(self, has_inoculum: list[bool], batch_size: int,
                 allow_repetition: bool, *, seed: int, fold_index: int, epoch: int,
                 drop_last: bool = False) -> None:
        if batch_size < 1:
            raise ValueError("spread_inoculum requires a positive batch size.")
        digest = hashlib.sha256(f"{seed}:{fold_index}:{epoch}:inoculum".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        positive = [i for i, present in enumerate(has_inoculum) if present]
        other = [i for i, present in enumerate(has_inoculum) if not present]
        rng.shuffle(positive)
        rng.shuffle(other)
        n_positive = len(positive)
        count = math.ceil(len(has_inoculum) / batch_size)
        if allow_repetition and positive and other and batch_size == 1:
            raise ValueError("spread_inoculum with repetition cannot cover mixed patches at batch_size=1.")
        if allow_repetition and positive and batch_size > 1:
            count = max(count, math.ceil(len(other) / (batch_size - 1)))
            while len(positive) < count:
                cycle = positive[:n_positive]
                rng.shuffle(cycle)
                positive.extend(cycle[:count - len(positive)])
        batches: list[list[int]] = [[] for _ in range(count)]
        capacities = [batch_size] * count
        if drop_last and count:
            # Pack all but the last batch before dropping the remainder. Dropping
            # every undersized evenly spread batch would discard too many crops.
            capacities[-1] = len(positive) + len(other) - (count - 1) * batch_size
        available = deque(range(count))
        for index in positive:
            slot = available.popleft()
            batches[slot].append(index)
            if len(batches[slot]) < capacities[slot]:
                available.append(slot)
        available = deque(i for i, batch in enumerate(batches) if len(batch) < capacities[i])
        for index in other:
            slot = available.popleft()
            batches[slot].append(index)
            if len(batches[slot]) < capacities[slot]:
                available.append(slot)
        dropped = 0
        if drop_last and batches and len(batches[-1]) < batch_size:
            dropped = len(batches.pop())
        for batch in batches:
            rng.shuffle(batch)
        rng.shuffle(batches)
        self.batches = batches
        emitted = Counter(index for batch in batches for index in batch)
        self.diagnostics = {
            "unique_inoculum_patches": n_positive, "other_patches": len(other),
            "repetitions": sum(emitted.values()) - len(emitted), "batches": len(batches),
            "covered_batches": sum(any(has_inoculum[index] for index in batch) for batch in batches),
            "dropped_patches": dropped,
        }

    def __iter__(self):
        return (list(batch) for batch in self.batches)

    def __len__(self) -> int:
        return len(self.batches)

from __future__ import annotations

from typing import Iterable

import numpy as np


def pool_normalized_holdout_score(value: float, pool_values: Iterable[float], *, higher_is_better: bool = True, epsilon: float = 0.01) -> float | None:
    values = np.asarray(list(pool_values), dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    best = float(np.max(values) if higher_is_better else np.min(values))
    worst = float(np.min(values) if higher_is_better else np.max(values))
    delta = abs(best - worst)
    if delta < float(epsilon):
        return None
    signed = float(value - worst) if higher_is_better else float(worst - value)
    return float(np.clip(signed / delta, 0.0, 1.0))


def within_pool_oracle_gap(value: float, pool_values: Iterable[float], *, higher_is_better: bool = True) -> float:
    values = np.asarray(list(pool_values), dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    best = float(np.max(values) if higher_is_better else np.min(values))
    return float(max(best - value, 0.0) if higher_is_better else max(value - best, 0.0))


def mean_rank(rows: Iterable[tuple[str, float]], *, higher_is_better: bool = True) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    ordered = sorted(rows, key=lambda item: item[1], reverse=higher_is_better)
    for rank, (name, _) in enumerate(ordered, start=1):
        grouped.setdefault(str(name), []).append(float(rank))
    return {name: float(np.mean(ranks)) for name, ranks in grouped.items()}

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .types import ArchiveRecord


PROFILE_FIELDS = (
    "n_samples",
    "n_channels",
    "series_length",
    "n_classes",
    "missing_ratio",
    "trend_strength",
    "seasonality_strength",
    "autocorr_strength",
    "spectral_entropy",
    "volatility",
    "sparsity",
    "class_imbalance",
    "anomaly_ratio",
    "forecast_horizon",
)


def _safe_float(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        number = float(value)
    except Exception:
        return 0.0
    return number if np.isfinite(number) else 0.0


def _archive_scaler(records: list[ArchiveRecord]) -> tuple[dict[str, float], dict[str, float]]:
    medians: dict[str, float] = {}
    iqrs: dict[str, float] = {}
    for field in PROFILE_FIELDS:
        values = np.asarray([_safe_float(record.profile.get(field, 0.0)) for record in records], dtype=np.float64)
        if values.size == 0:
            medians[field] = 0.0
            iqrs[field] = 1.0
            continue
        q25, q75 = np.percentile(values, [25.0, 75.0])
        medians[field] = float(np.median(values))
        iqrs[field] = max(float(q75 - q25), 1e-6)
    return medians, iqrs


def _scaled(profile: dict[str, Any], field: str, medians: dict[str, float], iqrs: dict[str, float]) -> float:
    value = _safe_float(profile.get(field, 0.0))
    return float(np.clip((value - medians[field]) / (iqrs[field] + 1e-12), -3.0, 3.0))


def profile_distance(
    target_profile: dict[str, Any],
    archive_profile: dict[str, Any],
    archive_records: Iterable[ArchiveRecord | dict[str, Any]],
) -> float:
    records = [item if isinstance(item, ArchiveRecord) else ArchiveRecord.from_mapping(item) for item in archive_records]
    if not records:
        return 1.0
    medians, iqrs = _archive_scaler(records)
    values = [
        abs(_scaled(target_profile, field, medians, iqrs) - _scaled(archive_profile, field, medians, iqrs))
        for field in PROFILE_FIELDS
    ]
    return float(np.mean(values)) if values else 1.0


def compatibility_weight(
    target_profile: dict[str, Any],
    record: ArchiveRecord,
    *,
    task_type: str,
    forecast_horizon: int | None = None,
) -> float:
    if str(record.task_type) != str(task_type):
        return 0.0
    weight = 1.0
    if task_type == "forecasting":
        target_horizon = forecast_horizon or target_profile.get("forecast_horizon")
        record_horizon = record.forecast_horizon or record.profile.get("forecast_horizon")
        if target_horizon is not None and record_horizon is not None:
            weight *= float(np.exp(-abs(np.log1p(float(target_horizon)) - np.log1p(float(record_horizon)))))
    target_channels = int(target_profile.get("n_channels", 1) or 1)
    record_channels = int(record.profile.get("n_channels", 1) or 1)
    if (target_channels > 1) != (record_channels > 1):
        weight *= 0.25
    return float(np.clip(weight, 0.0, 1.0))


def _candidate_class(row: dict[str, Any]) -> str:
    from .prior import canonical_model_class

    return canonical_model_class(str(row.get("model_class", row.get("family", "hybrid"))))


def _candidate_utility(row: dict[str, Any]) -> float:
    value = row.get("utility", row.get("validation_utility", row.get("performance", row.get("search_performance", 0.0))))
    try:
        score = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(score):
        return 0.0
    if score < 0.0:
        return float(1.0 / (1.0 + abs(score)))
    return float(np.clip(score, 0.0, 1.0))


def _candidate_rank(row: dict[str, Any], default: int) -> int:
    try:
        return max(1, int(row.get("rank", row.get("search_rank", default)) or default))
    except Exception:
        return default


def archive_support(
    target_profile: dict[str, Any],
    archive_records: Iterable[ArchiveRecord | dict[str, Any]],
    model_class: str,
    *,
    task_type: str,
    k: int = 8,
    sigma: float = 1.0,
) -> float:
    from .prior import canonical_model_class

    records = [item if isinstance(item, ArchiveRecord) else ArchiveRecord.from_mapping(item) for item in archive_records]
    if not records:
        return 0.0
    target_class = canonical_model_class(model_class)
    neighbors = []
    for record in records:
        mask = compatibility_weight(target_profile, record, task_type=task_type)
        if mask <= 0.0:
            continue
        distance = profile_distance(target_profile, record.profile, records)
        weight = float(np.exp(-distance / max(float(sigma), 1e-6)) * mask)
        if weight <= 0.0:
            continue
        class_score = 0.0
        for index, candidate in enumerate(record.candidates, start=1):
            row = dict(candidate)
            if _candidate_class(row) != target_class:
                continue
            rank = _candidate_rank(row, index)
            class_score += _candidate_utility(row) / max(float(rank), 1.0)
        if class_score > 0.0:
            neighbors.append((distance, weight, class_score))
    if not neighbors:
        return 0.0
    neighbors.sort(key=lambda item: item[0])
    chosen = neighbors[: max(int(k), 1)]
    numerator = sum(weight * score for _, weight, score in chosen)
    denominator = sum(weight for _, weight, _ in chosen)
    if denominator <= 0.0:
        return 0.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))

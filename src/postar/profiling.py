from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def ensure_3d(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr[None, None, :]
    if arr.ndim == 2:
        return arr[:, None, :]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"unsupported time-series shape: {arr.shape}")


def canonicalize_timeseries(x: Any, task_type: str = "classification") -> np.ndarray:
    arr = ensure_3d(x)
    normalized = "anomaly_detection" if task_type == "anomaly" else task_type
    if normalized in {"forecasting", "regression", "anomaly_detection"} and arr.shape[1] >= arr.shape[2]:
        return np.transpose(arr, (0, 2, 1)).astype(np.float64, copy=False)
    return arr.astype(np.float64, copy=False)


def _autocorr(flat: np.ndarray, lag: int = 1) -> float:
    if flat.size <= lag + 1:
        return 0.0
    left = flat[:-lag]
    right = flat[lag:]
    denom = float(np.std(left) * np.std(right))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.corrcoef(left, right)[0, 1], -1.0, 1.0))


def _trend_strength(x: np.ndarray) -> float:
    mean_series = np.nanmean(x, axis=(0, 1))
    if mean_series.size < 3:
        return 0.0
    t = np.arange(mean_series.size, dtype=np.float64)
    t = (t - t.mean()) / max(float(t.std()), 1e-12)
    y = mean_series - float(np.nanmean(mean_series))
    denom = float(np.sqrt(np.sum(t * t) * np.sum(y * y)))
    if denom < 1e-12:
        return 0.0
    return _clip01(abs(float(np.dot(t, y) / denom)))


def _seasonality_strength(x: np.ndarray) -> float:
    mean_series = np.nanmean(x, axis=(0, 1))
    if mean_series.size < 8:
        return 0.0
    centered = mean_series - float(np.nanmean(mean_series))
    power = np.abs(np.fft.rfft(np.nan_to_num(centered)))[1:]
    if power.size == 0:
        return 0.0
    return _clip01(float(np.max(power) / max(float(np.sum(power)), 1e-12)))


def _spectral_entropy(x: np.ndarray) -> float:
    mean_series = np.nanmean(x, axis=(0, 1))
    if mean_series.size < 8:
        return 0.0
    centered = mean_series - float(np.nanmean(mean_series))
    power = np.abs(np.fft.rfft(np.nan_to_num(centered))) ** 2
    total = max(float(np.sum(power)), 1e-12)
    p = power / total
    entropy = -float(np.sum(p * np.log(np.clip(p, 1e-12, None))))
    return _clip01(entropy / np.log(max(int(p.size), 2)))


def _change_point_strength(x: np.ndarray) -> float:
    mean_series = np.nanmean(x, axis=(0, 1))
    if mean_series.size < 8:
        return 0.0
    window = max(2, int(mean_series.size // 8))
    scale = max(float(np.nanstd(mean_series)), 1e-12)
    best = 0.0
    for split in range(window, mean_series.size - window):
        left = mean_series[max(0, split - window):split]
        right = mean_series[split:min(mean_series.size, split + window)]
        if left.size and right.size:
            best = max(best, abs(float(np.nanmean(right) - np.nanmean(left))) / scale)
    return _clip01(best)


def _channel_correlation(x: np.ndarray) -> float:
    if x.shape[1] <= 1:
        return 0.0
    flattened = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    if flattened.shape[1] < 4:
        return 0.0
    corr = np.corrcoef(np.nan_to_num(flattened))
    if corr.ndim != 2:
        return 0.0
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    values = np.abs(corr[mask])
    values = values[np.isfinite(values)]
    return _clip01(float(np.mean(values))) if values.size else 0.0


def _outlier_ratio(finite: np.ndarray) -> float:
    if finite.size == 0:
        return 0.0
    scale = max(float(np.std(finite)), 1e-12)
    z = np.abs((finite - float(np.mean(finite))) / scale)
    return float(np.mean(z > 3.0))


def _class_imbalance(y: Sequence[Any] | None, task_type: str) -> tuple[int | None, float]:
    if y is None or task_type != "classification":
        return None, 1.0
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    if counts.size == 0:
        return int(labels.size), 1.0
    return int(labels.size), float(np.max(counts) / max(float(np.min(counts)), 1.0))


def profile_timeseries(
    x_train: Any,
    y_train: Sequence[Any] | None = None,
    *,
    task_type: str = "classification",
    dataset_name: str | None = None,
    forecast_horizon: int | None = None,
) -> dict[str, Any]:
    x = canonicalize_timeseries(x_train, task_type=task_type)
    flat = x.reshape(-1)
    missing_ratio = float(np.mean(~np.isfinite(flat))) if flat.size else 0.0
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        finite = np.asarray([0.0], dtype=np.float64)
    n_classes, class_imbalance = _class_imbalance(y_train, task_type)
    anomaly_ratio = 0.0
    if task_type in {"anomaly_detection", "anomaly"} and y_train is not None:
        labels = np.asarray(y_train).reshape(-1)
        anomaly_ratio = float(np.mean(labels > 0)) if labels.size else 0.0
    trend = _trend_strength(x)
    seasonality = _seasonality_strength(x)
    autocorr = abs(_autocorr(finite[: min(finite.size, 20000)]))
    entropy = _spectral_entropy(x)
    change_point = _change_point_strength(x)
    noise_to_signal = float(np.clip(np.std(np.diff(finite[: min(finite.size, 20000)])) / max(np.std(finite), 1e-12), 0.0, 10.0)) if finite.size > 2 else 0.0
    noise_level = _clip01(noise_to_signal / 2.0)
    local_pattern_stability = _clip01(0.5 * (1.0 - noise_level) + 0.5 * (1.0 - change_point))
    multi_scale = _clip01(0.5 * trend + 0.5 * seasonality)
    profile = {
        "dataset_name": dataset_name or "",
        "task_type": "anomaly_detection" if task_type == "anomaly" else task_type,
        "n_samples": int(x.shape[0]),
        "n_channels": int(x.shape[1]),
        "series_length": int(x.shape[2]),
        "n_classes": n_classes,
        "is_multivariate": bool(x.shape[1] > 1),
        "missing_ratio": missing_ratio,
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "amplitude_range": float(np.max(finite) - np.min(finite)),
        "class_imbalance": class_imbalance,
        "anomaly_ratio": anomaly_ratio,
        "forecast_horizon": forecast_horizon,
        "trend_strength": trend,
        "seasonality_strength": seasonality,
        "autocorr_strength": autocorr,
        "spectral_entropy": entropy,
        "volatility": float(np.std(np.diff(finite[: min(finite.size, 20000)]))) if finite.size > 2 else 0.0,
        "sparsity": float(np.mean(np.isclose(finite, 0.0, atol=1e-8))),
        "cross_channel_correlation": _channel_correlation(x),
        "channel_correlation": _channel_correlation(x),
        "nonstationarity": _clip01(0.5 * trend + 0.5 * change_point),
        "noise_level": noise_level,
        "noise_to_signal_ratio": noise_to_signal,
        "change_point_strength": change_point,
        "outlier_ratio": _outlier_ratio(finite),
        "local_pattern_stability": local_pattern_stability,
        "multi_scale_evidence": multi_scale,
    }
    profile["recommended_focus"] = recommended_focus(profile)
    return profile


def evidence_vector(profile: dict[str, Any]) -> dict[str, float]:
    return {
        "trend_strength": _clip01(float(profile.get("trend_strength", 0.0) or 0.0)),
        "seasonality_strength": _clip01(float(profile.get("seasonality_strength", 0.0) or 0.0)),
        "autocorrelation": _clip01(float(profile.get("autocorr_strength", 0.0) or 0.0)),
        "spectral_entropy": _clip01(float(profile.get("spectral_entropy", 0.0) or 0.0)),
        "local_pattern_stability": _clip01(float(profile.get("local_pattern_stability", 0.0) or 0.0)),
        "cross_channel_correlation": _clip01(float(profile.get("cross_channel_correlation", profile.get("channel_correlation", 0.0)) or 0.0)),
        "nonstationarity": _clip01(float(profile.get("nonstationarity", 0.0) or 0.0)),
        "noise_level": _clip01(float(profile.get("noise_level", 0.0) or 0.0)),
        "change_point_strength": _clip01(float(profile.get("change_point_strength", 0.0) or 0.0)),
        "multi_scale_evidence": _clip01(float(profile.get("multi_scale_evidence", 0.0) or 0.0)),
    }


def preprocessing_hints(profile: dict[str, Any], task_type: str) -> list[str]:
    hints = ["identity"]
    if float(profile.get("std", 0.0) or 0.0) > 0.5 or float(profile.get("amplitude_range", 0.0) or 0.0) > 2.0:
        hints.append("standardize")
    if float(profile.get("trend_strength", 0.0) or 0.0) > 0.2:
        hints.extend(["difference", "detrend"])
    if float(profile.get("missing_ratio", 0.0) or 0.0) > 0.0 or float(profile.get("noise_level", 0.0) or 0.0) > 0.4:
        hints.append("robust_scale")
    if task_type in {"anomaly_detection", "anomaly"}:
        hints.append("robust_scale")
    return list(dict.fromkeys(hints))


def recommended_focus(profile: dict[str, Any]) -> list[str]:
    focus = []
    if bool(profile.get("is_multivariate", False)):
        focus.append("multivariate_structure")
    if float(profile.get("cross_channel_correlation", 0.0) or 0.0) > 0.35:
        focus.append("cross_channel_dependency")
    if float(profile.get("seasonality_strength", 0.0) or 0.0) > 0.2:
        focus.append("seasonal_patterns")
    if float(profile.get("trend_strength", 0.0) or 0.0) > 0.25:
        focus.append("trend_management")
    if float(profile.get("change_point_strength", 0.0) or 0.0) > 0.25:
        focus.append("change_point_awareness")
    if float(profile.get("missing_ratio", 0.0) or 0.0) > 0.0:
        focus.append("missing_value_handling")
    if float(profile.get("outlier_ratio", 0.0) or 0.0) > 0.02:
        focus.append("outlier_robustness")
    if float(profile.get("noise_level", 0.0) or 0.0) > 0.5:
        focus.append("noise_control")
    if float(profile.get("class_imbalance", 1.0) or 1.0) > 1.5:
        focus.append("imbalance_awareness")
    if int(profile.get("series_length", 0) or 0) >= 512:
        focus.append("long_context")
    return focus or ["general_purpose"]

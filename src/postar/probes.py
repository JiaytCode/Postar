from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .frontier import validation_utility
from .prior import canonical_model_class
from .types import CandidateConfig, EmbeddedAuditRepresentation, ProbeThresholds


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return float(default)
    return number if np.isfinite(number) else float(default)


def default_thresholds(task_type: str, *, anomaly_reference: float | None = None) -> ProbeThresholds:
    task = "anomaly_detection" if task_type == "anomaly" else task_type
    if task == "forecasting":
        return ProbeThresholds(0.47, 0.18, 0.22, 0.22)
    if task == "anomaly_detection":
        if anomaly_reference is None:
            tau_acc = 0.05
        else:
            ref = _clip01(float(anomaly_reference))
            tau_acc = float(np.clip(ref + max(0.03, 0.10 * ref), 0.05, 0.30))
        return ProbeThresholds(tau_acc, 0.18, 0.20, 0.20)
    return ProbeThresholds(0.45, 0.35, 0.30, 0.30)


def _lag_autocorr(series: np.ndarray, lag: int = 1) -> float:
    if series.size <= lag + 1:
        return 0.0
    left = series[:-lag]
    right = series[lag:]
    denom = float(np.std(left) * np.std(right))
    if denom < 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _residual_whiteness(residuals: Sequence[float] | None) -> tuple[float, float, float]:
    if residuals is None:
        return 0.5, 0.0, 0.0
    arr = np.asarray(residuals, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size <= 3:
        return 0.5, 0.0, 0.0
    lag1 = abs(_lag_autocorr(arr, 1))
    lag_values = [abs(_lag_autocorr(arr, lag)) for lag in range(1, min(6, max(arr.size // 4, 2)))]
    lag_mean = float(np.mean(lag_values)) if lag_values else lag1
    score = _clip01(1.0 - (0.6 * lag1 + 0.4 * lag_mean))
    return score, float(lag1), float(lag_mean)


def _anomaly_ratio_alignment(pred_ratio: float, true_ratio: float) -> tuple[float, float]:
    pred = _clip01(pred_ratio)
    true = _clip01(true_ratio)
    denom = max(true, 0.02)
    gap = min(abs(pred - true) / denom, 2.0)
    alignment = _clip01(1.0 - 0.5 * gap)
    activation = _clip01(pred / max(0.25 * true, 0.01))
    return alignment, activation


def _forecast_reference_score(candidate: CandidateConfig) -> float:
    metrics = candidate.validation_metrics
    if "baseline_rmse" in metrics:
        ref_rmse = max(_safe_float(metrics["baseline_rmse"], 0.0), 1e-12)
    elif "last_value_rmse" in metrics:
        ref_rmse = max(_safe_float(metrics["last_value_rmse"], 0.0), 1e-12)
    else:
        ref_rmse = 1.0
    if "rmse" in metrics:
        rmse = max(_safe_float(metrics["rmse"], ref_rmse), 0.0)
    elif "mse" in metrics:
        rmse = float(np.sqrt(max(_safe_float(metrics["mse"], ref_rmse ** 2), 0.0)))
    else:
        utility = validation_utility("forecasting", candidate)
        rmse = max((1.0 / max(utility, 1e-12)) - 1.0, 0.0)
    return _clip01(ref_rmse / (ref_rmse + rmse))


def task_adequacy(candidate: CandidateConfig, task_type: str) -> float:
    metrics = candidate.validation_metrics
    task = "anomaly_detection" if task_type == "anomaly" else task_type
    if "task_adequacy" in metrics:
        return _clip01(_safe_float(metrics["task_adequacy"]))
    if task == "forecasting":
        return _forecast_reference_score(candidate)
    return validation_utility(task, candidate)


def residual_sufficiency(candidate: CandidateConfig, task_type: str) -> float:
    metrics = candidate.validation_metrics
    task = "anomaly_detection" if task_type == "anomaly" else task_type
    for key in ("residual_sufficiency", "sufficiency_score"):
        if key in metrics:
            return _clip01(_safe_float(metrics[key]))
    if task == "anomaly_detection":
        recall = _clip01(_safe_float(metrics.get("recall", 0.0)))
        pred = _clip01(_safe_float(metrics.get("anomaly_ratio_pred", metrics.get("predicted_anomaly_ratio", 0.0))))
        true = _clip01(_safe_float(metrics.get("anomaly_ratio_true", metrics.get("anomaly_ratio", pred))))
        alignment, activation = _anomaly_ratio_alignment(pred, true)
        return _clip01(0.55 * recall + 0.30 * alignment + 0.15 * activation)
    score, _, _ = _residual_whiteness(candidate.residuals)
    if task == "forecasting" and candidate.baseline_residuals is not None and candidate.residuals is not None:
        residual = np.asarray(candidate.residuals, dtype=np.float64).reshape(-1)
        baseline = np.asarray(candidate.baseline_residuals, dtype=np.float64).reshape(-1)
        residual = residual[np.isfinite(residual)]
        baseline = baseline[np.isfinite(baseline)]
        if residual.size and baseline.size:
            residual_scale = float(np.std(residual))
            baseline_scale = max(float(np.std(baseline)), 1e-12)
            scale_reduction = _clip01(1.0 - residual_scale / baseline_scale)
            return _clip01(0.70 * score + 0.30 * scale_reduction)
    return score


def perturbation_robustness(candidate: CandidateConfig, task_type: str) -> float:
    metrics = candidate.validation_metrics
    for key in ("perturbation_robustness", "robustness_score"):
        if key in metrics:
            return _clip01(_safe_float(metrics[key]))
    if candidate.perturbation_utility is None:
        return 0.5
    base = validation_utility(task_type, candidate)
    perturbed = _safe_float(candidate.perturbation_utility)
    if task_type == "forecasting" and perturbed < 0.0:
        perturbed = 1.0 / (1.0 + abs(perturbed))
    drop = max(0.0, base - perturbed)
    return _clip01(1.0 - drop / (abs(base) + 0.10))


def _targeted_sensitivity_score(observed_drop: float, expected_drop: float, max_drop: float) -> float:
    observed = max(float(observed_drop), 0.0)
    expected = max(float(expected_drop), 1e-12)
    upper = max(float(max_drop), expected + 1e-12)
    if observed <= 0.0:
        return 0.0
    if observed < expected:
        return _clip01(observed / expected * 0.85)
    if observed >= upper:
        return 1.0
    return _clip01(0.85 + 0.15 * (observed - expected) / max(upper - expected, 1e-12))


def model_class_stress_consistency(candidate: CandidateConfig, task_type: str) -> float:
    metrics = candidate.validation_metrics
    for key in ("model_class_stress", "model_class_stress_score", "prior_score"):
        if key in metrics:
            return _clip01(_safe_float(metrics[key]))
    if candidate.stress_utility is None:
        return 0.5
    model_class = canonical_model_class(candidate.model_class)
    expected = {
        "graph": 0.12,
        "attention": 0.10,
        "convolutional": 0.08,
        "recurrent": 0.07,
        "linear_decomposition": 0.06,
        "state_space": 0.08,
        "shapelet_interval": 0.08,
        "hybrid": 0.06,
    }.get(model_class, 0.06)
    maximum = {
        "graph": 0.42,
        "attention": 0.38,
        "convolutional": 0.32,
        "recurrent": 0.30,
        "linear_decomposition": 0.26,
        "state_space": 0.34,
        "shapelet_interval": 0.30,
        "hybrid": 0.28,
    }.get(model_class, 0.28)
    base = validation_utility(task_type, candidate)
    stress = _safe_float(candidate.stress_utility)
    if task_type == "forecasting" and stress < 0.0:
        stress = 1.0 / (1.0 + abs(stress))
    stress = _clip01(stress)
    if stress < 0.20:
        return stress
    drop = max(0.0, base - stress) / max(abs(base) + 0.10, 1e-12)
    sensitivity = _targeted_sensitivity_score(drop, expected, maximum)
    return _clip01(max(sensitivity, stress))


def evaluate_candidate_ear(candidate: CandidateConfig, task_type: str) -> EmbeddedAuditRepresentation:
    return EmbeddedAuditRepresentation(
        task_adequacy=task_adequacy(candidate, task_type),
        residual_sufficiency=residual_sufficiency(candidate, task_type),
        perturbation_robustness=perturbation_robustness(candidate, task_type),
        model_class_stress=model_class_stress_consistency(candidate, task_type),
    )

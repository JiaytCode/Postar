from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .prior import allowed_preprocessors, canonical_model_class, top_model_classes
from .profiling import preprocessing_hints
from .types import CandidateConfig


def validation_utility(task_type: str, candidate: CandidateConfig) -> float:
    metrics = candidate.validation_metrics
    task = "anomaly_detection" if task_type == "anomaly" else task_type
    if task == "classification":
        for key in ("macro_f1", "accuracy", "f1"):
            if key in metrics:
                return float(np.clip(float(metrics[key]), 0.0, 1.0))
    if task == "forecasting":
        if "rmse" in metrics:
            rmse = max(float(metrics["rmse"]), 0.0)
            return float(1.0 / (1.0 + rmse))
        if "mse" in metrics:
            rmse = float(np.sqrt(max(float(metrics["mse"]), 0.0)))
            return float(1.0 / (1.0 + rmse))
    if task == "anomaly_detection":
        for key in ("f1", "auroc", "auc", "average_precision"):
            if key in metrics:
                return float(np.clip(float(metrics[key]), 0.0, 1.0))
    score = float(candidate.validation_utility)
    if task == "forecasting" and score < 0.0:
        return float(1.0 / (1.0 + abs(score)))
    return float(np.clip(score, 0.0, 1.0))


def preprocessor_score(preprocessor: str, hints: Iterable[str]) -> float:
    ordered = list(dict.fromkeys(str(item) for item in hints))
    if not ordered:
        return 0.0
    if str(preprocessor) not in ordered:
        return 0.0
    rank = ordered.index(str(preprocessor))
    return float(max(0.0, 1.0 - 0.15 * rank))


def normalized_cost(candidate: CandidateConfig, *, validation_budget: int = 50, time_budget: float | None = None) -> float:
    fit_count = max(int(candidate.validation_fits), 0) / max(float(validation_budget), 1.0)
    if time_budget is None or time_budget <= 0.0:
        return float(fit_count)
    return float(fit_count + max(float(candidate.fit_time), 0.0) / float(time_budget))


def candidate_conditioned_score(
    candidate: CandidateConfig,
    *,
    task_type: str,
    priors: dict[str, float],
    hints: Iterable[str],
    validation_budget: int = 50,
    time_budget: float | None = None,
    beta: float = 0.12,
    gamma: float = 0.04,
    kappa: float = 0.06,
) -> float:
    model_class = canonical_model_class(candidate.model_class)
    return float(
        validation_utility(task_type, candidate)
        + float(beta) * float(priors.get(model_class, 0.0))
        + float(gamma) * preprocessor_score(candidate.preprocessor, hints)
        - float(kappa) * normalized_cost(candidate, validation_budget=validation_budget, time_budget=time_budget)
    )


def rank_candidates(
    candidates: Iterable[CandidateConfig | dict[str, Any]],
    *,
    profile: dict[str, Any],
    task_type: str,
    priors: dict[str, float],
    validation_budget: int = 50,
    time_budget: float | None = None,
) -> list[dict[str, Any]]:
    parsed = [item if isinstance(item, CandidateConfig) else CandidateConfig.from_mapping(item) for item in candidates]
    hints = preprocessing_hints(profile, task_type)
    ranked = []
    for candidate in parsed:
        model_class = canonical_model_class(candidate.model_class)
        score = candidate_conditioned_score(
            candidate,
            task_type=task_type,
            priors=priors,
            hints=hints,
            validation_budget=validation_budget,
            time_budget=time_budget,
        )
        ranked.append(
            {
                "candidate": candidate,
                "model_class": model_class,
                "conditioned_score": score,
                "validation_utility": validation_utility(task_type, candidate),
                "model_class_prior": float(priors.get(model_class, 0.0)),
                "preprocessor_score": preprocessor_score(candidate.preprocessor, hints),
                "cost": normalized_cost(candidate, validation_budget=validation_budget, time_budget=time_budget),
            }
        )
    ranked.sort(
        key=lambda item: (
            -float(item["conditioned_score"]),
            -float(item["validation_utility"]),
            str(item["candidate"].config_id),
        )
    )
    return ranked


def build_frontier(
    candidates: Iterable[CandidateConfig | dict[str, Any]],
    *,
    profile: dict[str, Any],
    task_type: str,
    priors: dict[str, float],
    frontier_size: int = 8,
    min_classes: int = 3,
    max_classes: int = 5,
    validation_budget: int = 50,
    time_budget: float | None = None,
) -> list[dict[str, Any]]:
    parsed = [item if isinstance(item, CandidateConfig) else CandidateConfig.from_mapping(item) for item in candidates]
    hints = preprocessing_hints(profile, task_type)
    preferred = set(top_model_classes(priors, min_classes=min_classes, max_classes=max_classes))
    filtered = []
    for candidate in parsed:
        model_class = canonical_model_class(candidate.model_class)
        if preferred and model_class not in preferred:
            continue
        if candidate.preprocessor not in allowed_preprocessors(model_class, hints):
            continue
        filtered.append(candidate)
    if not filtered:
        filtered = parsed
    ranked = rank_candidates(
        filtered,
        profile=profile,
        task_type=task_type,
        priors=priors,
        validation_budget=validation_budget,
        time_budget=time_budget,
    )
    chosen = []
    seen_classes = set()
    for model_class in sorted(preferred, key=lambda key: -float(priors.get(key, 0.0))):
        row = next((item for item in ranked if item["model_class"] == model_class), None)
        if row is not None:
            chosen.append(row)
            seen_classes.add(model_class)
    for row in ranked:
        if row in chosen:
            continue
        chosen.append(row)
        seen_classes.add(str(row["model_class"]))
        if len(chosen) >= max(int(frontier_size), 1):
            break
    chosen.sort(
        key=lambda item: (
            -float(item["conditioned_score"]),
            -float(item["validation_utility"]),
            str(item["candidate"].config_id),
        )
    )
    return chosen[: max(int(frontier_size), 1)]

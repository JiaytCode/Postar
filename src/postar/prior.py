from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .archive import archive_support
from .profiling import evidence_vector
from .types import ArchiveRecord, CandidateConfig, MODEL_CLASSES


CLASS_ALIASES = {
    "torch_recurrent": "recurrent",
    "forecast_recurrent": "recurrent",
    "anomaly_recurrent_recon": "recurrent",
    "forecast_state_space": "state_space",
    "state_space": "state_space",
    "torch_conv": "convolutional",
    "convolution_based": "convolutional",
    "forecast_temporal_conv": "convolutional",
    "anomaly_conv_recon": "convolutional",
    "anomaly_tcn_recon": "convolutional",
    "torch_attention": "attention",
    "forecast_patch_attention": "attention",
    "forecast_channel_attention": "attention",
    "forecast_decomposition_attention": "attention",
    "anomaly_attention_recon": "attention",
    "shapelet_based": "shapelet_interval",
    "interval_based": "shapelet_interval",
    "dictionary_based": "shapelet_interval",
    "distance_based": "shapelet_interval",
    "forecast_linear": "linear_decomposition",
    "linear_decomposition": "linear_decomposition",
    "forecast_graph": "graph",
    "anomaly_graph_recon": "graph",
    "torch_graph": "graph",
    "hybrid": "hybrid",
    "torch_mixer": "hybrid",
    "torch_dense": "hybrid",
    "forecast_mlp_mixer": "hybrid",
    "anomaly_mlp_recon": "hybrid",
}

CLASS_PREPROCESSORS = {
    "recurrent": ("identity", "standardize", "robust_scale", "difference", "detrend"),
    "state_space": ("identity", "standardize", "detrend"),
    "convolutional": ("identity", "standardize", "robust_scale"),
    "attention": ("identity", "standardize", "robust_scale", "detrend"),
    "shapelet_interval": ("identity", "standardize", "robust_scale"),
    "linear_decomposition": ("difference", "detrend", "standardize", "identity"),
    "graph": ("identity", "standardize", "robust_scale"),
    "hybrid": ("identity", "standardize", "robust_scale", "detrend", "difference"),
}


def canonical_model_class(name: str) -> str:
    key = str(name).strip()
    if key in MODEL_CLASSES:
        return key
    return CLASS_ALIASES.get(key, "hybrid")


def allowed_preprocessors(model_class: str, hints: Iterable[str] = ()) -> list[str]:
    canonical = canonical_model_class(model_class)
    ordered = list(CLASS_PREPROCESSORS.get(canonical, ("identity",)))
    for item in hints:
        if item not in ordered:
            ordered.append(str(item))
    if "identity" not in ordered:
        ordered.append("identity")
    return ordered


def available_model_classes(candidates: Iterable[CandidateConfig]) -> list[str]:
    values = sorted({canonical_model_class(candidate.model_class) for candidate in candidates})
    return values or list(MODEL_CLASSES)


def estimate_model_class_priors(
    profile: dict[str, Any],
    archive_records: Iterable[ArchiveRecord | dict[str, Any]] = (),
    *,
    task_type: str = "classification",
    model_classes: Iterable[str] | None = None,
    eta: float = 0.35,
) -> dict[str, float]:
    evidence = evidence_vector(profile)
    classes = list(model_classes or MODEL_CLASSES)
    archives = [item if isinstance(item, ArchiveRecord) else ArchiveRecord.from_mapping(item) for item in archive_records]
    length_score = float(np.clip(int(profile.get("series_length", 0) or 0) / 512.0, 0.0, 1.0))
    long_dependency = float(np.clip(0.55 * evidence["autocorrelation"] + 0.45 * length_score, 0.0, 1.0))
    global_context = float(np.clip(0.60 * length_score + 0.40 * evidence["autocorrelation"], 0.0, 1.0))
    cross_channel = evidence["cross_channel_correlation"]
    noise = evidence["noise_level"]
    nonstationarity = evidence["nonstationarity"]
    local = evidence["local_pattern_stability"]
    multi_scale = evidence["multi_scale_evidence"]
    trend_season = float(np.clip(0.5 * evidence["trend_strength"] + 0.5 * evidence["seasonality_strength"], 0.0, 1.0))
    raw: dict[str, float] = {}
    for model_class in classes:
        g = canonical_model_class(model_class)
        if g == "recurrent":
            structural = 0.46 * long_dependency + 0.22 * (1.0 - noise) + 0.12 * global_context
            risk = 0.20 * noise
        elif g == "state_space":
            structural = 0.42 * long_dependency + 0.20 * nonstationarity + 0.16 * (1.0 - noise)
            risk = 0.10 * noise
        elif g == "convolutional":
            structural = 0.52 * local + 0.18 * multi_scale + 0.10 * (1.0 - noise)
            risk = 0.08 * nonstationarity
        elif g == "attention":
            structural = 0.40 * global_context + 0.20 * cross_channel + 0.12 * long_dependency
            risk = 0.22 * noise
        elif g == "shapelet_interval":
            structural = 0.48 * local + 0.22 * (1.0 - noise)
            risk = 0.16 * nonstationarity
        elif g == "linear_decomposition":
            structural = 0.44 * trend_season + 0.22 * multi_scale + 0.08 * (1.0 - noise)
            risk = 0.18 * (1.0 - trend_season)
        elif g == "graph":
            structural = 0.60 * cross_channel + 0.10 * global_context
            risk = 0.24 * (1.0 - cross_channel)
        else:
            structural = 0.22 * local + 0.20 * global_context + 0.16 * multi_scale + 0.10 * (1.0 - noise)
            risk = 0.05 * noise
        support = archive_support(profile, archives, g, task_type=task_type)
        raw[g] = float(np.clip(structural - risk + float(eta) * support, 0.0, 1.0))
    return {key: raw[key] for key in sorted(raw, key=lambda item: (-raw[item], item))}


def top_model_classes(
    priors: dict[str, float],
    *,
    min_classes: int = 3,
    max_classes: int = 5,
    score_gap: float = 0.12,
) -> list[str]:
    ranked = sorted(priors, key=lambda item: (-float(priors[item]), item))
    if not ranked:
        return []
    best = float(priors[ranked[0]])
    selected = []
    for model_class in ranked:
        score = float(priors[model_class])
        if len(selected) < max(int(min_classes), 1) or score >= best - float(score_gap):
            selected.append(model_class)
        if len(selected) >= max(int(max_classes), 1):
            break
    return selected

from __future__ import annotations

import numpy as np

from postar import CandidateConfig, POSTARSelector, profile_timeseries


def test_profile_timeseries_exports_postar_evidence():
    x = np.sin(np.linspace(0, 6.28, 48))[None, None, :] + 0.05 * np.random.default_rng(7).normal(size=(12, 1, 48))
    y = np.array([0, 1] * 6)
    profile = profile_timeseries(x, y, task_type="classification")
    assert profile["n_samples"] == 12
    assert "local_pattern_stability" in profile
    assert "multi_scale_evidence" in profile


def test_postar_rejects_validation_only_winner_when_ear_fails():
    profile = {
        "task_type": "classification",
        "n_samples": 128,
        "n_channels": 1,
        "series_length": 96,
        "n_classes": 2,
        "missing_ratio": 0.0,
        "trend_strength": 0.12,
        "seasonality_strength": 0.10,
        "autocorr_strength": 0.32,
        "spectral_entropy": 0.55,
        "volatility": 0.5,
        "sparsity": 0.0,
        "class_imbalance": 1.0,
        "local_pattern_stability": 0.82,
        "cross_channel_correlation": 0.0,
        "noise_level": 0.22,
        "nonstationarity": 0.12,
        "change_point_strength": 0.10,
        "multi_scale_evidence": 0.11,
    }
    rows = [
        {
            "config_id": "attention_large",
            "model_class": "attention",
            "model_name": "Transformer",
            "preprocessor": "identity",
            "budget": "large",
            "validation_utility": 0.91,
            "validation_metrics": {"accuracy": 0.91},
            "residuals": [0, 1, 1, 0, 1, 1, 0, 1],
            "perturbation_utility": 0.10,
            "stress_utility": 0.12,
        },
        {
            "config_id": "conv_small",
            "model_class": "convolutional",
            "model_name": "InceptionTime",
            "preprocessor": "standardize",
            "budget": "small",
            "validation_utility": 0.87,
            "validation_metrics": {"accuracy": 0.87},
            "residuals": [0, 0, 1, 0, 0, 0, 1, 0],
            "perturbation_utility": 0.84,
            "stress_utility": 0.80,
        },
    ]
    result = POSTARSelector(frontier_size=4, max_rounds=3).recommend(
        task_type="classification",
        profile=profile,
        candidates=[CandidateConfig.from_mapping(row) for row in rows],
        archive_records=[],
    )
    assert result.selected.config_id == "conv_small"
    assert result.probe_satisfied is True


def test_prequential_archive_prior_supports_matching_class():
    profile = {
        "task_type": "classification",
        "n_samples": 120,
        "n_channels": 1,
        "series_length": 96,
        "n_classes": 3,
        "missing_ratio": 0.0,
        "trend_strength": 0.15,
        "seasonality_strength": 0.10,
        "autocorr_strength": 0.31,
        "spectral_entropy": 0.50,
        "volatility": 0.4,
        "sparsity": 0.0,
        "class_imbalance": 1.0,
        "local_pattern_stability": 0.80,
        "cross_channel_correlation": 0.0,
        "noise_level": 0.20,
        "nonstationarity": 0.10,
        "change_point_strength": 0.08,
        "multi_scale_evidence": 0.12,
    }
    candidates = [
        CandidateConfig.from_mapping(
            {
                "config_id": "conv",
                "model_class": "convolutional",
                "model_name": "InceptionTime",
                "validation_utility": 0.84,
                "validation_metrics": {"accuracy": 0.84, "residual_sufficiency": 0.8, "robustness_score": 0.8, "model_class_stress": 0.8},
            }
        ),
        CandidateConfig.from_mapping(
            {
                "config_id": "recurrent",
                "model_class": "recurrent",
                "model_name": "GRU",
                "validation_utility": 0.84,
                "validation_metrics": {"accuracy": 0.84, "residual_sufficiency": 0.8, "robustness_score": 0.8, "model_class_stress": 0.8},
            }
        ),
    ]
    archive = [
        {
            "dataset": "ArchiveA",
            "task_type": "classification",
            "profile": profile,
            "candidates": [{"model_class": "convolutional", "utility": 0.9, "rank": 1}],
        }
    ]
    result = POSTARSelector(frontier_size=4, max_rounds=2).recommend(
        task_type="classification",
        profile=profile,
        candidates=candidates,
        archive_records=archive,
    )
    assert result.model_class_priors["convolutional"] >= result.model_class_priors["recurrent"]

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence


BUDGET_ORDER = {"tiny": 0, "small": 1, "medium": 2, "large": 3}
MODEL_CLASSES = (
    "recurrent",
    "state_space",
    "convolutional",
    "attention",
    "shapelet_interval",
    "linear_decomposition",
    "graph",
    "hybrid",
)


def budget_rank(name: str) -> int:
    return int(BUDGET_ORDER.get(str(name), 99))


def _mapping_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


@dataclass(frozen=True)
class CandidateConfig:
    config_id: str
    model_class: str
    model_name: str
    preprocessor: str = "identity"
    budget: str = "small"
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    validation_utility: float = 0.0
    validation_fits: int = 1
    fit_time: float = 0.0
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    residuals: Sequence[float] | None = None
    baseline_residuals: Sequence[float] | None = None
    perturbation_utility: float | None = None
    stress_utility: float | None = None
    stress_test_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "CandidateConfig":
        model_class = row.get("model_class", row.get("family", "hybrid"))
        config_id = row.get("config_id", row.get("config_key", row.get("search_signature", "")))
        return cls(
            config_id=str(config_id),
            model_class=str(model_class),
            model_name=str(row.get("model_name", row.get("model", config_id))),
            preprocessor=str(row.get("preprocessor", "identity")),
            budget=str(row.get("budget", row.get("budget_name", "small"))),
            hyperparameters=_mapping_dict(row.get("hyperparameters", row.get("params", {}))),
            validation_utility=float(row.get("validation_utility", row.get("performance", row.get("search_performance", 0.0))) or 0.0),
            validation_fits=int(row.get("validation_fits", row.get("selection_eval_count", 1)) or 1),
            fit_time=float(row.get("fit_time", row.get("validation_time", 0.0)) or 0.0),
            validation_metrics=_mapping_dict(row.get("validation_metrics", row.get("metrics", row.get("search_metrics", {})))),
            residuals=row.get("residuals"),
            baseline_residuals=row.get("baseline_residuals"),
            perturbation_utility=row.get("perturbation_utility", row.get("robust_primary")),
            stress_utility=row.get("stress_utility", row.get("prior_primary")),
            stress_test_id=row.get("stress_test_id", row.get("prior_test_id")),
            metadata=_mapping_dict(row.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchiveRecord:
    dataset: str
    task_type: str
    profile: dict[str, Any]
    candidates: list[dict[str, Any]] = field(default_factory=list)
    forecast_horizon: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "ArchiveRecord":
        candidates = list(row.get("candidates", row.get("ranked_candidates", row.get("top_candidates", []))) or [])
        return cls(
            dataset=str(row.get("dataset", row.get("dataset_name", ""))),
            task_type=str(row.get("task_type", "classification")),
            profile=_mapping_dict(row.get("profile", {})),
            candidates=[dict(item) for item in candidates],
            forecast_horizon=row.get("forecast_horizon", row.get("horizon")),
            metadata=_mapping_dict(row.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProbeThresholds:
    task_adequacy: float
    residual_sufficiency: float
    perturbation_robustness: float
    model_class_stress: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class EmbeddedAuditRepresentation:
    task_adequacy: float
    residual_sufficiency: float
    perturbation_robustness: float
    model_class_stress: float

    def score(self, weights: Sequence[float] = (0.40, 0.20, 0.20, 0.20)) -> float:
        values = (
            self.task_adequacy,
            self.residual_sufficiency,
            self.perturbation_robustness,
            self.model_class_stress,
        )
        total = sum(float(w) for w in weights)
        if total <= 0.0:
            return 0.0
        return float(sum(float(w) * float(v) for w, v in zip(weights, values)) / total)

    def passed(self, thresholds: ProbeThresholds) -> bool:
        return (
            self.task_adequacy >= thresholds.task_adequacy
            and self.residual_sufficiency >= thresholds.residual_sufficiency
            and self.perturbation_robustness >= thresholds.perturbation_robustness
            and self.model_class_stress >= thresholds.model_class_stress
        )

    def first_failure(self, thresholds: ProbeThresholds) -> str:
        checks = (
            ("task_adequacy", self.task_adequacy, thresholds.task_adequacy),
            ("residual_sufficiency", self.residual_sufficiency, thresholds.residual_sufficiency),
            ("perturbation_robustness", self.perturbation_robustness, thresholds.perturbation_robustness),
            ("model_class_stress", self.model_class_stress, thresholds.model_class_stress),
        )
        for name, value, threshold in checks:
            if value < threshold:
                return name
        return "none"

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class SelectionRound:
    round_index: int
    candidate: CandidateConfig
    ear: EmbeddedAuditRepresentation
    ear_score: float
    decision_score: float
    probe_satisfied: bool
    failure_stage: str
    action: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["candidate"] = self.candidate.to_dict()
        data["ear"] = self.ear.to_dict()
        return data


@dataclass(frozen=True)
class RecommendationResult:
    selected: CandidateConfig
    ear: EmbeddedAuditRepresentation
    ear_score: float
    decision_score: float
    probe_satisfied: bool
    status: str
    frontier: list[dict[str, Any]]
    model_class_priors: dict[str, float]
    preprocessing_hints: list[str]
    thresholds: ProbeThresholds
    selection_eval_count: int
    trace: list[SelectionRound]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected.to_dict(),
            "ear": self.ear.to_dict(),
            "ear_score": self.ear_score,
            "decision_score": self.decision_score,
            "probe_satisfied": self.probe_satisfied,
            "status": self.status,
            "frontier": list(self.frontier),
            "model_class_priors": dict(self.model_class_priors),
            "preprocessing_hints": list(self.preprocessing_hints),
            "thresholds": self.thresholds.to_dict(),
            "selection_eval_count": int(self.selection_eval_count),
            "trace": [item.to_dict() for item in self.trace],
        }

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .frontier import build_frontier, normalized_cost, validation_utility
from .prior import available_model_classes, canonical_model_class, estimate_model_class_priors
from .probes import default_thresholds, evaluate_candidate_ear
from .profiling import preprocessing_hints
from .types import (
    ArchiveRecord,
    CandidateConfig,
    EmbeddedAuditRepresentation,
    ProbeThresholds,
    RecommendationResult,
    SelectionRound,
    budget_rank,
)


@dataclass(frozen=True)
class POSTARSelector:
    frontier_size: int = 8
    min_classes: int = 3
    max_classes: int = 5
    max_rounds: int = 3
    validation_budget: int = 50
    time_budget: float | None = None
    ear_weights: tuple[float, float, float, float] = (0.40, 0.20, 0.20, 0.20)
    lambda_ear: float = 0.08
    mu_probe: float = 0.04
    nu_cost: float = 0.04

    def recommend(
        self,
        *,
        task_type: str,
        profile: dict[str, Any],
        candidates: Iterable[CandidateConfig | dict[str, Any]],
        archive_records: Iterable[ArchiveRecord | dict[str, Any]] = (),
        thresholds: ProbeThresholds | None = None,
    ) -> RecommendationResult:
        parsed = [item if isinstance(item, CandidateConfig) else CandidateConfig.from_mapping(item) for item in candidates]
        if not parsed:
            raise ValueError("candidates must not be empty")
        archives = [item if isinstance(item, ArchiveRecord) else ArchiveRecord.from_mapping(item) for item in archive_records]
        classes = available_model_classes(parsed)
        priors = estimate_model_class_priors(
            profile,
            archives,
            task_type=task_type,
            model_classes=classes,
        )
        hints = preprocessing_hints(profile, task_type)
        frontier = build_frontier(
            parsed,
            profile=profile,
            task_type=task_type,
            priors=priors,
            frontier_size=self.frontier_size,
            min_classes=self.min_classes,
            max_classes=self.max_classes,
            validation_budget=self.validation_budget,
            time_budget=self.time_budget,
        )
        anomaly_ref = None
        if task_type in {"anomaly_detection", "anomaly"}:
            anomaly_ref = _anomaly_reference(parsed)
        limits = thresholds or default_thresholds(task_type, anomaly_reference=anomaly_ref)
        scored = [self._score_frontier_row(row, task_type, limits) for row in frontier]
        scored.sort(key=lambda item: (-item["decision_score"], -item["validation_utility"], item["candidate"].config_id))
        trace: list[SelectionRound] = []
        attempted: set[str] = set()
        current = scored[0]
        selected = current
        status = "best_feasible_fallback"
        for round_index in range(max(int(self.max_rounds), 1)):
            selected = current
            candidate = current["candidate"]
            attempted.add(candidate.config_id)
            ear = current["ear"]
            satisfied = bool(ear.passed(limits))
            failure = ear.first_failure(limits)
            if satisfied:
                trace.append(
                    self._trace_round(
                        round_index,
                        current,
                        True,
                        failure,
                        "accept",
                        "all EAR probe conditions passed",
                    )
                )
                status = "accepted"
                break
            action, reason = self._corrective_action(failure)
            trace.append(self._trace_round(round_index, current, False, failure, action, reason))
            next_row = self._next_candidate(
                scored,
                attempted,
                current=current,
                failure=failure,
                hints=hints,
            )
            if next_row is None:
                break
            current = next_row
        if status != "accepted":
            passed = [row for row in scored if row["ear"].passed(limits)]
            if passed:
                selected = passed[0]
                status = "accepted_after_frontier_rerank"
            else:
                selected = scored[0]
        return RecommendationResult(
            selected=selected["candidate"],
            ear=selected["ear"],
            ear_score=float(selected["ear_score"]),
            decision_score=float(selected["decision_score"]),
            probe_satisfied=bool(selected["ear"].passed(limits)),
            status=status,
            frontier=[self._frontier_dict(row) for row in scored],
            model_class_priors=dict(priors),
            preprocessing_hints=list(hints),
            thresholds=limits,
            selection_eval_count=int(sum(max(int(row["candidate"].validation_fits), 0) for row in scored if row["candidate"].config_id in attempted)),
            trace=trace,
        )

    def _score_frontier_row(self, row: dict[str, Any], task_type: str, thresholds: ProbeThresholds) -> dict[str, Any]:
        candidate = row["candidate"]
        ear = evaluate_candidate_ear(candidate, task_type)
        ear_score = ear.score(self.ear_weights)
        probe_sat = 1.0 if ear.passed(thresholds) else 0.0
        utility = validation_utility(task_type, candidate)
        cost = normalized_cost(candidate, validation_budget=self.validation_budget, time_budget=self.time_budget)
        decision_score = float(utility + self.lambda_ear * ear_score + self.mu_probe * probe_sat - self.nu_cost * cost)
        return {
            **row,
            "ear": ear,
            "ear_score": ear_score,
            "probe_satisfied": bool(probe_sat),
            "decision_score": decision_score,
            "validation_utility": utility,
            "cost": cost,
        }

    def _corrective_action(self, failure: str) -> tuple[str, str]:
        if failure == "task_adequacy":
            return "budget", "task adequacy failed; increase budget or enlarge the frontier"
        if failure == "residual_sufficiency":
            return "prep", "residual sufficiency failed; retry profile-supported preprocessing"
        if failure == "perturbation_robustness":
            return "budget", "perturbation robustness failed; try a stronger same-class configuration"
        if failure == "model_class_stress":
            return "class", "model-class stress consistency failed; switch to the next supported class"
        return "stop", "no corrective action remains"

    def _next_candidate(
        self,
        scored: list[dict[str, Any]],
        attempted: set[str],
        *,
        current: dict[str, Any],
        failure: str,
        hints: list[str],
    ) -> dict[str, Any] | None:
        candidate = current["candidate"]
        current_class = canonical_model_class(candidate.model_class)
        untried = [row for row in scored if row["candidate"].config_id not in attempted]
        if not untried:
            return None
        if failure == "residual_sufficiency":
            for hint in hints:
                row = _first_match(untried, current_class, preprocessor=hint)
                if row is not None and hint != candidate.preprocessor:
                    return row
        if failure in {"task_adequacy", "perturbation_robustness"}:
            row = _higher_budget(untried, current_class, candidate.budget)
            if row is not None:
                return row
        if failure == "model_class_stress":
            row = _first_other_class(untried, current_class)
            if row is not None:
                return row
        row = _first_other_class(untried, current_class)
        return row or untried[0]

    def _trace_round(
        self,
        round_index: int,
        row: dict[str, Any],
        probe_satisfied: bool,
        failure_stage: str,
        action: str,
        reason: str,
    ) -> SelectionRound:
        return SelectionRound(
            round_index=int(round_index),
            candidate=row["candidate"],
            ear=row["ear"],
            ear_score=float(row["ear_score"]),
            decision_score=float(row["decision_score"]),
            probe_satisfied=probe_satisfied,
            failure_stage=failure_stage,
            action=action,
            reason=reason,
        )

    def _frontier_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "candidate": row["candidate"].to_dict(),
            "model_class": row["model_class"],
            "conditioned_score": float(row["conditioned_score"]),
            "validation_utility": float(row["validation_utility"]),
            "model_class_prior": float(row["model_class_prior"]),
            "preprocessor_score": float(row["preprocessor_score"]),
            "cost": float(row["cost"]),
            "ear": row["ear"].to_dict(),
            "ear_score": float(row["ear_score"]),
            "probe_satisfied": bool(row["probe_satisfied"]),
            "decision_score": float(row["decision_score"]),
        }


def _first_match(rows: list[dict[str, Any]], model_class: str, *, preprocessor: str | None = None) -> dict[str, Any] | None:
    for row in rows:
        candidate = row["candidate"]
        if canonical_model_class(candidate.model_class) != model_class:
            continue
        if preprocessor is not None and candidate.preprocessor != preprocessor:
            continue
        return row
    return None


def _higher_budget(rows: list[dict[str, Any]], model_class: str, current_budget: str) -> dict[str, Any] | None:
    current_rank = budget_rank(current_budget)
    for row in rows:
        candidate = row["candidate"]
        if canonical_model_class(candidate.model_class) == model_class and budget_rank(candidate.budget) > current_rank:
            return row
    return None


def _first_other_class(rows: list[dict[str, Any]], model_class: str) -> dict[str, Any] | None:
    for row in rows:
        if canonical_model_class(row["candidate"].model_class) != model_class:
            return row
    return None


def _anomaly_reference(candidates: list[CandidateConfig]) -> float | None:
    references = []
    for candidate in candidates:
        metrics = candidate.validation_metrics
        for key in ("no_anomaly_reference", "anomaly_reference", "majority_f1"):
            if key in metrics:
                try:
                    references.append(float(metrics[key]))
                except Exception:
                    pass
    return float(np.mean(references)) if references else None

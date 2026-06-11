# POSTAR

POSTAR is the reference implementation for "POSTAR: Post-Training Diagnostic Probes for Time-Series Pipeline Recommendation".

POSTAR recommends a time-series pipeline from a shared candidate pool by combining validation utility with an Embedded Audit Representation (EAR). The EAR contains four post-training diagnostic probes:

- task adequacy
- residual sufficiency
- perturbation robustness
- model-class stress consistency

The selector follows the paper's five-stage workflow: dataset profiling, model-class prior estimation, class-conditioned frontier construction, EAR-based diagnostic probing, and bounded corrective re-decision.

## Installation

```bash
pip install -e .
```

## Quick Start

```bash
postar recommend \
  --task classification \
  --profile examples/profile.json \
  --candidates examples/candidates.json \
  --archive examples/archive.json
```

The same command can also be run without installation:

```bash
python -m postar recommend \
  --task classification \
  --profile examples/profile.json \
  --candidates examples/candidates.json \
  --archive examples/archive.json
```

## Candidate Trace Format

POSTAR expects a candidate trace where each row is a trained configuration:

```json
{
  "config_id": "conv_small_standardize",
  "model_class": "convolutional",
  "model_name": "InceptionTime",
  "preprocessor": "standardize",
  "budget": "small",
  "validation_utility": 0.86,
  "validation_fits": 1,
  "fit_time": 12.4,
  "validation_metrics": {
    "accuracy": 0.86,
    "macro_f1": 0.84
  },
  "residuals": [0, 0, 1, 0, 0, 0],
  "perturbation_utility": 0.82,
  "stress_utility": 0.79
}
```

For forecasting, use `rmse` or `mse` in `validation_metrics`; a `baseline_rmse` value enables the last-value-relative adequacy probe. For anomaly detection, include `f1`, `recall`, `anomaly_ratio_pred`, and `anomaly_ratio_true` when available.

## Python API

```python
from postar import POSTARSelector, CandidateConfig

selector = POSTARSelector()
result = selector.recommend(
    task_type="classification",
    profile=profile,
    candidates=[CandidateConfig.from_mapping(row) for row in candidate_rows],
    archive_records=archive_rows,
)

print(result.selected.config_id)
print(result.ear_score)
```

## Reproducibility Boundary

The selector uses the target training split for profiling, the target validation split for candidate utility and probe values, and frozen archive records for model-class priors. Test or holdout values should be computed only after `result.selected` is fixed.

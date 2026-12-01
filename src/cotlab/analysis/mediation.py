"""Causal mediation analysis for confidence-mediation experiments.

The estimator follows the experiment's item-level design: every condition is
compared with the same prompt's baseline, then the treatment effect on the
outcome is decomposed into a path through a continuous mediator and a direct
path. Binary outcomes use a logistic model; continuous outcomes use OLS.
Inference uses a cluster bootstrap over prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

_EPS = 1e-12


@dataclass(frozen=True)
class MediationResult:
    """Point estimates and bootstrap interval for a single mediation model."""

    total_effect: float
    direct_effect: float
    indirect_effect: float
    proportion_mediated: float
    a_path: float
    b_path: float
    indirect_ci: tuple[float, float]
    n_bootstrap: int
    n_clusters: int
    outcome_model: str


def paired_deltas(
    rows: Sequence[Mapping[str, Any]],
    value_key: str,
    *,
    sample_key: str = "sample_id",
    condition_key: str = "condition",
    baseline: str = "baseline",
) -> Dict[str, Dict[Any, float]]:
    """Return per-condition deltas from each sample's own baseline.

    The result maps ``condition -> {sample_id: value - baseline_value}``.
    Conditions or samples missing either side are omitted.
    """
    baseline_values = {
        row[sample_key]: float(row[value_key])
        for row in rows
        if row.get(condition_key) == baseline and value_key in row
    }
    deltas: Dict[str, Dict[Any, float]] = {}
    for row in rows:
        condition = row.get(condition_key)
        if condition == baseline or condition is None or value_key not in row:
            continue
        sample = row.get(sample_key)
        if sample not in baseline_values:
            continue
        delta = float(row[value_key]) - baseline_values[sample]
        deltas.setdefault(str(condition), {})[sample] = delta
    return deltas


def _outcome_is_binary(y: np.ndarray) -> bool:
    unique = np.unique(y)
    return unique.size == 2 and np.all(np.isin(unique, [0.0, 1.0]))


def _fit_outcome(
    treatment: np.ndarray,
    mediator: np.ndarray,
    outcome: np.ndarray,
    covariates: Optional[np.ndarray],
) -> tuple[float, float, float]:
    """Fit outcome ~ treatment + mediator + covariates.

    Returns ``(total_treatment_coef, direct_treatment_coef, mediator_coef)``.
    """
    x_total = np.column_stack([treatment] + ([covariates] if covariates is not None else []))
    x_direct = np.column_stack(
        [treatment, mediator] + ([covariates] if covariates is not None else [])
    )

    if _outcome_is_binary(outcome):
        total_model = LogisticRegression(C=1e6, solver="liblinear", max_iter=2000)
        total_model.fit(x_total, outcome)
        direct_model = LogisticRegression(C=1e6, solver="liblinear", max_iter=2000)
        direct_model.fit(x_direct, outcome)
        return (
            float(total_model.coef_[0, 0]),
            float(direct_model.coef_[0, 0]),
            float(direct_model.coef_[0, 1]),
        )

    total_model = LinearRegression()
    total_model.fit(x_total, outcome)
    direct_model = LinearRegression()
    direct_model.fit(x_direct, outcome)
    return (
        float(total_model.coef_[0]),
        float(direct_model.coef_[0]),
        float(direct_model.coef_[1]),
    )


def _fit_a_path(
    treatment: np.ndarray,
    mediator: np.ndarray,
    covariates: Optional[np.ndarray],
) -> float:
    x = np.column_stack([treatment] + ([covariates] if covariates is not None else []))
    model = LinearRegression()
    model.fit(x, mediator)
    return float(model.coef_[0])


def _point_estimate(
    treatment: np.ndarray,
    mediator: np.ndarray,
    outcome: np.ndarray,
    covariates: Optional[np.ndarray],
) -> tuple[float, float, float, float, float, float]:
    total, direct, b_path = _fit_outcome(treatment, mediator, outcome, covariates)
    a_path = _fit_a_path(treatment, mediator, covariates)
    indirect = a_path * b_path
    proportion = indirect / total if abs(total) > _EPS else float("nan")
    return total, direct, indirect, proportion, a_path, b_path


def _resample_indices(
    n: int, clusters: Optional[Sequence[Any]], rng: np.random.Generator
) -> np.ndarray:
    if clusters is None:
        return rng.integers(0, n, size=n)

    labels = np.asarray(list(clusters), dtype=object)
    unique = np.unique(labels)
    picked = rng.choice(unique, size=unique.size, replace=True)
    indices: list[int] = []
    for label in picked:
        indices.extend(np.flatnonzero(labels == label).tolist())
    return np.asarray(indices, dtype=np.int64)


def estimate_mediation(
    treatment: Sequence[float],
    mediator: Sequence[float],
    outcome: Sequence[float],
    *,
    covariates: Optional[np.ndarray] = None,
    clusters: Optional[Sequence[Any]] = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> MediationResult:
    """Estimate total, direct, and indirect effects with a cluster bootstrap."""
    t = np.asarray(treatment, dtype=np.float64)
    m = np.asarray(mediator, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    if t.ndim != 1 or m.ndim != 1 or y.ndim != 1:
        raise ValueError("treatment, mediator, and outcome must be 1-D")
    if not (t.size == m.size == y.size):
        raise ValueError("treatment, mediator, and outcome must have equal length")
    if t.size < 3:
        raise ValueError("at least three observations are required")
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be non-negative")

    cov: Optional[np.ndarray] = None
    if covariates is not None:
        cov = np.asarray(covariates, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov[:, None]
        if cov.shape[0] != t.size:
            raise ValueError("covariates must have one row per observation")

    cluster_labels: Optional[Sequence[Any]] = None
    if clusters is not None:
        cluster_labels = list(clusters)
        if len(cluster_labels) != t.size:
            raise ValueError("clusters must have one label per observation")

    total, direct, indirect, proportion, a_path, b_path = _point_estimate(t, m, y, cov)
    if n_bootstrap == 0:
        ci = (float("nan"), float("nan"))
        n_clusters = len(set(cluster_labels)) if cluster_labels is not None else t.size
    else:
        rng = np.random.default_rng(seed)
        indirect_samples: list[float] = []
        for _ in range(n_bootstrap):
            indices = _resample_indices(t.size, cluster_labels, rng)
            cov_boot = cov[indices] if cov is not None else None
            try:
                boot = _point_estimate(t[indices], m[indices], y[indices], cov_boot)
            except (ValueError, FloatingPointError):
                continue
            indirect_samples.append(boot[2])
        if len(indirect_samples) >= 10:
            ci = (
                float(np.percentile(indirect_samples, 2.5)),
                float(np.percentile(indirect_samples, 97.5)),
            )
        else:
            ci = (float("nan"), float("nan"))
        n_clusters = len(set(cluster_labels)) if cluster_labels is not None else t.size

    return MediationResult(
        total_effect=float(total),
        direct_effect=float(direct),
        indirect_effect=float(indirect),
        proportion_mediated=float(proportion),
        a_path=float(a_path),
        b_path=float(b_path),
        indirect_ci=ci,
        n_bootstrap=int(n_bootstrap),
        n_clusters=int(n_clusters),
        outcome_model="logistic" if _outcome_is_binary(y) else "ols",
    )


__all__ = ["MediationResult", "estimate_mediation", "paired_deltas"]

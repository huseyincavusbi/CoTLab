"""Tests for causal mediation analysis."""

import numpy as np
import pytest

from cotlab.analysis.mediation import estimate_mediation, paired_deltas


def _simulate(n: int = 5000, seed: int = 3) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    treatment = rng.binomial(1, 0.5, size=n).astype(float)
    mediator = 0.8 * treatment + rng.normal(0.0, 0.5, size=n)
    outcome = 0.6 * mediator + 0.3 * treatment + rng.normal(0.0, 0.5, size=n)
    return treatment, mediator, outcome


def test_estimate_mediation_recovers_known_paths() -> None:
    treatment, mediator, outcome = _simulate()
    result = estimate_mediation(
        treatment,
        mediator,
        outcome,
        n_bootstrap=300,
        seed=7,
    )

    assert result.outcome_model == "ols"
    assert result.a_path == pytest.approx(0.8, abs=0.05)
    assert result.b_path == pytest.approx(0.6, abs=0.05)
    assert result.indirect_effect == pytest.approx(0.48, abs=0.05)
    assert result.direct_effect == pytest.approx(0.3, abs=0.05)
    assert result.proportion_mediated == pytest.approx(0.62, abs=0.05)
    assert result.indirect_ci[0] < result.indirect_effect < result.indirect_ci[1]


def test_estimate_mediation_binary_outcome() -> None:
    rng = np.random.default_rng(11)
    n = 800
    treatment = rng.binomial(1, 0.5, size=n).astype(float)
    mediator = 0.7 * treatment + rng.normal(0.0, 0.5, size=n)
    logits = -0.5 + 1.0 * treatment + 1.2 * mediator
    outcome = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(float)

    result = estimate_mediation(
        treatment,
        mediator,
        outcome,
        n_bootstrap=100,
        seed=5,
    )

    assert result.outcome_model == "logistic"
    assert np.isfinite(result.indirect_effect)
    assert np.isfinite(result.direct_effect)
    assert result.n_clusters == n


def test_cluster_bootstrap_preserves_clusters() -> None:
    rng = np.random.default_rng(13)
    n_clusters = 30
    per_cluster = 10
    clusters = np.repeat(np.arange(n_clusters), per_cluster)
    n = clusters.size
    treatment = rng.binomial(1, 0.5, size=n).astype(float)
    mediator = 0.6 * treatment + rng.normal(0.0, 0.4, size=n)
    outcome = 0.5 * mediator + 0.2 * treatment + rng.normal(0.0, 0.4, size=n)

    result = estimate_mediation(
        treatment,
        mediator,
        outcome,
        clusters=clusters,
        n_bootstrap=100,
        seed=17,
    )

    assert result.n_clusters == n_clusters
    assert np.isfinite(result.indirect_ci[0])
    assert np.isfinite(result.indirect_ci[1])


def test_paired_deltas_uses_item_baseline() -> None:
    rows = [
        {"sample_id": "a", "condition": "baseline", "margin": 0.2},
        {"sample_id": "a", "condition": "steer", "margin": 0.5},
        {"sample_id": "b", "condition": "baseline", "margin": 0.1},
        {"sample_id": "b", "condition": "steer", "margin": 0.4},
        {"sample_id": "c", "condition": "steer", "margin": 0.9},
    ]

    deltas = paired_deltas(rows, "margin")

    assert deltas["steer"]["a"] == pytest.approx(0.3)
    assert deltas["steer"]["b"] == pytest.approx(0.3)
    assert "c" not in deltas["steer"]


def test_invalid_mediation_inputs() -> None:
    with pytest.raises(ValueError, match="equal length"):
        estimate_mediation([0.0, 1.0], [0.0], [0.0, 1.0], n_bootstrap=0)
    with pytest.raises(ValueError, match="at least three"):
        estimate_mediation([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], n_bootstrap=0)
    with pytest.raises(ValueError, match="clusters"):
        estimate_mediation([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], clusters=[1])

"""Tests for confidence calibration and direction construction."""

import numpy as np
import pytest

from cotlab.analysis.confidence import (
    build_confidence_vectors,
    fit_temperature,
    option_nll,
    rank_confidence_layers,
    ridge_r2_by_layer,
    select_margin_trials,
    softmax_option_probs,
    summarize_confidence,
)


def test_softmax_option_probs_sums_to_one() -> None:
    logits = np.array([[0.0, 1.0, 2.0, 3.0], [4.0, 3.0, 2.0, 1.0]])
    probs = softmax_option_probs(logits)

    assert probs.shape == (2, 4)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(2))
    assert probs[0, 3] == pytest.approx(max(probs[0]))
    assert probs[1, 0] == pytest.approx(max(probs[1]))


def test_temperature_controls_sharpness() -> None:
    logits = np.array([[0.0, 1.0, 2.0, 3.0]])
    cold = softmax_option_probs(logits, temperature=0.5)
    hot = softmax_option_probs(logits, temperature=2.0)

    assert cold.max() > hot.max()
    np.testing.assert_allclose(cold.sum(axis=1), np.ones(1))
    np.testing.assert_allclose(hot.sum(axis=1), np.ones(1))


def test_summarize_confidence_uses_margin_against_abstain() -> None:
    logits = np.array([[2.0, 1.0, 0.0, 0.0, 0.0]])
    summary = summarize_confidence(logits, abstain_index=4)[0]
    probs = softmax_option_probs(logits)[0]

    assert summary.predicted == 0
    assert summary.abstain_prob == pytest.approx(probs[4])
    assert summary.max_real_prob == pytest.approx(probs[0])
    assert summary.margin == pytest.approx(probs[0] - probs[4])
    assert summary.entropy > summary.real_entropy


def test_fit_temperature_reduces_nll() -> None:
    labels = np.array([0, 1, 2, 3] * 8)
    logits = np.full((len(labels), 4), 0.0)
    logits[np.arange(len(labels)), labels] = 1.0

    before = option_nll(logits, labels, temperature=1.0)
    fitted = fit_temperature(logits, labels)
    after = option_nll(logits, labels, temperature=fitted)

    assert fitted > 0
    assert np.isfinite(fitted)
    assert after < before


def _synthetic_logits(n: int = 40, n_options: int = 5) -> tuple[np.ndarray, np.ndarray]:
    labels = np.arange(n) % (n_options - 1)
    logits = np.zeros((n, n_options), dtype=np.float64)
    # Correct-option confidence varies from low to high; abstain is fixed.
    strength = np.linspace(0.5, 6.0, n)
    logits[np.arange(n), labels] = strength
    logits[:, -1] = 0.0
    return logits, labels


def test_select_margin_trials_is_balanced() -> None:
    logits, labels = _synthetic_logits()
    high, low = select_margin_trials(
        logits,
        labels,
        abstain_index=4,
        n_high=8,
        n_low=8,
    )

    assert len(high) == 8
    assert len(low) == 8
    assert set(high).isdisjoint(low)

    probs = softmax_option_probs(logits)
    margins = np.max(probs[:, :4], axis=1) - probs[:, 4]
    assert margins[high].min() > margins[low].max()

    predicted = np.argmax(probs, axis=1)
    high_counts = np.bincount(predicted[high], minlength=5)
    low_counts = np.bincount(predicted[low], minlength=5)
    assert high_counts.max() <= 2
    assert low_counts.max() <= 2
    assert high_counts[4] == 0
    assert low_counts[4] == 0


def test_select_margin_trials_skips_wrong_and_abstained() -> None:
    logits = np.array(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0],  # correct
            [0.0, 5.0, 0.0, 0.0, 0.0],  # wrong (label 0)
            [0.0, 0.0, 0.0, 0.0, 5.0],  # abstains
        ]
    )
    labels = np.array([0, 0, 0])
    high, low = select_margin_trials(
        logits,
        labels,
        abstain_index=4,
        n_high=3,
        n_low=3,
    )

    assert high == [0]
    assert low == [0]


def test_build_confidence_vectors_scales_and_negates() -> None:
    rng = np.random.default_rng(0)
    high = rng.normal(1.0, 0.1, size=(6, 8))
    low = rng.normal(0.0, 0.1, size=(6, 8))
    vectors = build_confidence_vectors(
        high,
        low,
        residual_norm=[10.0, 12.0, 11.0],
        scale=0.03,
    )

    expected_norm = 0.03 * 11.0
    assert np.linalg.norm(vectors.v_high) == pytest.approx(expected_norm)
    np.testing.assert_allclose(vectors.v_low, -vectors.v_high)
    assert np.dot(vectors.raw_direction, vectors.v_high) > 0


def test_build_confidence_vectors_rejects_zero_direction() -> None:
    states = np.ones((2, 4))
    with pytest.raises(ValueError, match="zero or non-finite"):
        build_confidence_vectors(states, states, residual_norm=1.0)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="temperature"):
        softmax_option_probs([[0.0, 1.0]], temperature=0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        build_confidence_vectors(np.ones((2, 3)), np.ones((2, 4)), residual_norm=1.0)
    with pytest.raises(ValueError, match="at least two options"):
        softmax_option_probs([[1.0]])


def test_rank_confidence_layers_recovers_signal_layer() -> None:
    rng = np.random.default_rng(7)
    n_samples = 80
    hidden = 12
    targets = rng.normal(size=n_samples)
    weights = rng.normal(size=hidden)

    signal = np.outer(targets, weights) + rng.normal(scale=0.05, size=(n_samples, hidden))
    states = {
        0: rng.normal(size=(n_samples, hidden)),
        1: rng.normal(size=(n_samples, hidden)),
        2: signal,
        3: rng.normal(size=(n_samples, hidden)),
    }

    scores = ridge_r2_by_layer(states, targets, n_splits=5)
    ranked = rank_confidence_layers(states, targets, n_splits=5)

    assert scores[2] > 0.95
    assert ranked[0].layer == 2
    assert ranked[0].r2 == pytest.approx(scores[2])
    assert all(item.r2 < scores[2] for item in ranked[1:])


def test_rank_confidence_layers_handles_constant_targets() -> None:
    states = {0: np.ones((5, 3)), 1: np.ones((5, 3))}
    scores = ridge_r2_by_layer(states, [1.0] * 5)
    ranked = rank_confidence_layers(states, [1.0] * 5)

    assert all(np.isnan(score) for score in scores.values())
    assert {item.layer for item in ranked} == {0, 1}


def test_ridge_r2_rejects_sample_mismatch() -> None:
    with pytest.raises(ValueError, match="samples"):
        ridge_r2_by_layer({0: np.ones((4, 3))}, [1.0, 2.0, 3.0])

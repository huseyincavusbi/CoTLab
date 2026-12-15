"""Confidence calibration and direction construction helpers.

These utilities implement the confidence side of the confidence-mediation
experiment: turn option logits into calibrated probabilities, summarize the
confidence margin against an abstention option, fit a temperature-scaling
parameter, select high/low-margin trials, and build the contrastive steering
direction used by the experiment runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

_EPS = 1e-12


@dataclass(frozen=True)
class ConfidenceSummary:
    """Per-sample confidence readouts from a set of option logits."""

    probs: np.ndarray
    predicted: int
    max_real_prob: float
    abstain_prob: float | None
    margin: float
    entropy: float
    real_entropy: float


@dataclass(frozen=True)
class ConfidenceVectors:
    """Contrastive confidence direction and its scaled high/low variants."""

    v_high: np.ndarray
    v_low: np.ndarray
    raw_direction: np.ndarray
    residual_norm: float
    scale: float


@dataclass(frozen=True)
class LayerScore:
    """Cross-validated ridge readout score for one layer."""

    layer: int
    r2: float


def softmax_option_probs(
    option_logits: np.ndarray | Sequence[Sequence[float]],
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Return option probabilities after temperature scaling.

    ``option_logits`` may be a single vector or a batch. The result is always
    two-dimensional ``(n_samples, n_options)``.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    logits = np.asarray(option_logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[None, :]
    if logits.ndim != 2:
        raise ValueError(f"option_logits must be 1-D or 2-D, got {logits.ndim}-D")
    if logits.shape[1] < 2:
        raise ValueError("at least two options are required")

    scaled = logits / float(temperature)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def summarize_confidence(
    option_logits: np.ndarray | Sequence[Sequence[float]],
    *,
    temperature: float = 1.0,
    abstain_index: int | None = None,
) -> list[ConfidenceSummary]:
    """Summarize predicted option, margin, and entropy for each sample.

    When ``abstain_index`` is provided, ``max_real_prob`` ignores that option
    and ``margin`` is ``max_real_prob - abstain_prob``.
    """
    probs = softmax_option_probs(option_logits, temperature=temperature)
    n_options = probs.shape[1]
    if abstain_index is not None and not 0 <= abstain_index < n_options:
        raise ValueError(f"abstain_index {abstain_index} outside [0, {n_options})")

    summaries: list[ConfidenceSummary] = []
    for row in probs:
        predicted = int(np.argmax(row))
        if abstain_index is None:
            max_real_prob = float(np.max(row))
            abstain_prob = None
            margin = max_real_prob
            real_probs = row
        else:
            real_mask = np.ones(n_options, dtype=bool)
            real_mask[abstain_index] = False
            real_probs = row[real_mask]
            max_real_prob = float(np.max(real_probs))
            abstain_prob = float(row[abstain_index])
            margin = max_real_prob - abstain_prob

        entropy = float(-np.sum(row * np.log(np.clip(row, _EPS, None))))
        real_entropy = float(-np.sum(real_probs * np.log(np.clip(real_probs, _EPS, None))))
        summaries.append(
            ConfidenceSummary(
                probs=row,
                predicted=predicted,
                max_real_prob=max_real_prob,
                abstain_prob=abstain_prob,
                margin=margin,
                entropy=entropy,
                real_entropy=real_entropy,
            )
        )
    return summaries


def option_nll(
    option_logits: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    temperature: float = 1.0,
) -> float:
    """Mean negative log-likelihood of the labelled option."""
    probs = softmax_option_probs(option_logits, temperature=temperature)
    targets = np.asarray(labels, dtype=np.int64)
    if targets.ndim != 1 or targets.shape[0] != probs.shape[0]:
        raise ValueError("labels must be 1-D with one entry per sample")
    if np.any(targets < 0) or np.any(targets >= probs.shape[1]):
        raise ValueError("labels must index an existing option")

    picked = probs[np.arange(probs.shape[0]), targets]
    return float(-np.mean(np.log(np.clip(picked, _EPS, None))))


def fit_temperature(
    option_logits: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    min_temperature: float = 0.05,
    max_temperature: float = 20.0,
    grid_size: int = 200,
    refine_steps: int = 60,
) -> float:
    """Fit a scalar temperature by minimizing option NLL.

    A log-spaced coarse grid is followed by a golden-section refinement around
    the best grid point. This avoids adding a SciPy dependency for a
    one-parameter fit.
    """
    if min_temperature <= 0 or max_temperature <= min_temperature:
        raise ValueError("temperature bounds must satisfy 0 < min < max")
    if grid_size < 3:
        raise ValueError("grid_size must be >= 3")

    logits = np.asarray(option_logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[None, :]
    if logits.ndim != 2:
        raise ValueError("option_logits must be 1-D or 2-D")
    if len(labels) != logits.shape[0]:
        raise ValueError("labels must have one entry per sample")

    grid = np.geomspace(min_temperature, max_temperature, num=grid_size)
    losses = np.array(
        [option_nll(logits, labels, temperature=float(t)) for t in grid],
        dtype=np.float64,
    )
    best = int(np.argmin(losses))
    lo = float(grid[max(0, best - 1)])
    hi = float(grid[min(grid_size - 1, best + 1)])

    inv_phi = (sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    f_c = option_nll(logits, labels, temperature=c)
    f_d = option_nll(logits, labels, temperature=d)
    for _ in range(refine_steps):
        if f_c < f_d:
            hi, d, f_d = d, c, f_c
            c = hi - inv_phi * (hi - lo)
            f_c = option_nll(logits, labels, temperature=c)
        else:
            lo, c, f_c = c, d, f_d
            d = lo + inv_phi * (hi - lo)
            f_d = option_nll(logits, labels, temperature=d)
    return float((lo + hi) / 2.0)


def select_margin_trials(
    option_logits: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    temperature: float = 1.0,
    abstain_index: int | None = None,
    require_correct: bool = True,
    n_high: int = 25,
    n_low: int = 25,
    max_option_share: float = 0.28,
    candidate_multiplier: int = 3,
) -> tuple[list[int], list[int]]:
    """Select high- and low-confidence-margin trials.

    Trials are filtered to correct, non-abstained responses, then ranked by
    ``max_real_prob - abstain_prob`` (or ``max_real_prob`` without an
    abstention option). Selection is greedily balanced over the predicted
    option so one answer choice cannot dominate either tail.
    """
    if n_high < 0 or n_low < 0:
        raise ValueError("n_high and n_low must be non-negative")
    if candidate_multiplier < 1:
        raise ValueError("candidate_multiplier must be >= 1")
    if not 0 < max_option_share <= 1:
        raise ValueError("max_option_share must be in (0, 1]")

    probs = softmax_option_probs(option_logits, temperature=temperature)
    targets = np.asarray(labels, dtype=np.int64)
    if targets.ndim != 1 or targets.shape[0] != probs.shape[0]:
        raise ValueError("labels must be 1-D with one entry per sample")
    if np.any(targets < 0) or np.any(targets >= probs.shape[1]):
        raise ValueError("labels must index an existing option")

    predicted = np.argmax(probs, axis=1)
    valid = predicted == targets if require_correct else np.ones(len(targets), dtype=bool)
    if abstain_index is not None:
        if not 0 <= abstain_index < probs.shape[1]:
            raise ValueError("abstain_index outside the option range")
        valid &= predicted != abstain_index

    if abstain_index is None:
        margins = np.max(probs, axis=1)
    else:
        real = probs.copy()
        real[:, abstain_index] = -np.inf
        margins = np.max(real, axis=1) - probs[:, abstain_index]

    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        return [], []

    max_per_choice = max(1, int(min(n_high, n_low) * max_option_share))
    high_order = valid_indices[np.argsort(-margins[valid_indices], kind="stable")]
    low_order = valid_indices[np.argsort(margins[valid_indices], kind="stable")]

    def pick(order: np.ndarray, quota: int) -> list[int]:
        candidate_pool = order[: max(quota * candidate_multiplier, quota)]
        counts: dict[int, int] = {}
        chosen: list[int] = []
        for idx in candidate_pool:
            option = int(predicted[idx])
            if counts.get(option, 0) >= max_per_choice:
                continue
            chosen.append(int(idx))
            counts[option] = counts.get(option, 0) + 1
            if len(chosen) >= quota:
                break
        return chosen

    high_selected = pick(high_order, n_high)
    low_selected = pick(low_order, n_low)
    # Balance the two tails. Option balancing can make one side short; the
    # contrastive direction must use the same number of trials per tail.
    n_selected = min(len(high_selected), len(low_selected))
    return high_selected[:n_selected], low_selected[:n_selected]


def build_confidence_vectors(
    high_states: np.ndarray | Sequence[Sequence[float]],
    low_states: np.ndarray | Sequence[Sequence[float]],
    *,
    residual_norm: float | Sequence[float],
    scale: float = 0.03,
) -> ConfidenceVectors:
    """Build ``v_high = mean(high) - mean(low)`` and its negation.

    The raw direction is rescaled so its norm is ``scale * residual_norm``.
    When ``residual_norm`` is a sequence, its mean is used, matching the
    vector-construction recipe.
    """
    high = np.asarray(high_states, dtype=np.float64)
    low = np.asarray(low_states, dtype=np.float64)
    if high.ndim != 2 or low.ndim != 2:
        raise ValueError("high_states and low_states must be 2-D")
    if high.shape != low.shape:
        raise ValueError(f"shape mismatch: high={high.shape} low={low.shape}")
    if high.shape[0] == 0:
        raise ValueError("at least one state per condition is required")
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")

    raw = high.mean(axis=0) - low.mean(axis=0)
    raw_norm = float(np.linalg.norm(raw))
    if not np.isfinite(raw_norm) or raw_norm == 0:
        raise ValueError("contrastive direction has zero or non-finite norm")

    if np.isscalar(residual_norm):
        norm_value = float(residual_norm)
    else:
        norm_value = float(np.mean(np.asarray(residual_norm, dtype=np.float64)))
    if not np.isfinite(norm_value) or norm_value <= 0:
        raise ValueError("residual_norm must be finite and > 0")

    scaled = raw * (scale * norm_value / raw_norm)
    return ConfidenceVectors(
        v_high=scaled,
        v_low=-scaled,
        raw_direction=raw,
        residual_norm=norm_value,
        scale=float(scale),
    )


def ridge_r2_by_layer(
    states_by_layer: Mapping[int, np.ndarray | Sequence[Sequence[float]]],
    targets: Sequence[float],
    *,
    alpha: float = 1.0,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[int, float]:
    """Fit a cross-validated ridge readout per layer.

    Each layer's answer-colon states are standardized and used to predict the
    continuous target (for example calibrated confidence). The returned value
    is the mean held-out R² over folds. Layers with fewer than three samples
    or constant targets receive ``nan``.
    """
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    target = np.asarray(targets, dtype=np.float64)
    if target.ndim != 1:
        raise ValueError("targets must be 1-D")
    if target.size < 3:
        return {int(layer): float("nan") for layer in states_by_layer}

    scores: dict[int, float] = {}
    for layer, states in states_by_layer.items():
        x = np.asarray(states, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"layer {layer} states must be 2-D")
        if x.shape[0] != target.shape[0]:
            raise ValueError(
                f"layer {layer} has {x.shape[0]} samples but targets has {target.shape[0]}"
            )
        if np.ptp(target) == 0 or not np.isfinite(target).all() or not np.isfinite(x).all():
            scores[int(layer)] = float("nan")
            continue

        folds = min(n_splits, x.shape[0] // 2)
        if folds < 2:
            scores[int(layer)] = float("nan")
            continue
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_scores: list[float] = []
        for train_idx, test_idx in splitter.split(x):
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x[train_idx])
            x_test = scaler.transform(x[test_idx])
            model = Ridge(alpha=alpha, solver="lsqr")
            model.fit(x_train, target[train_idx])
            fold_scores.append(float(r2_score(target[test_idx], model.predict(x_test))))
        scores[int(layer)] = float(np.mean(fold_scores))

    return scores


def rank_confidence_layers(
    states_by_layer: Mapping[int, np.ndarray | Sequence[Sequence[float]]],
    targets: Sequence[float],
    *,
    alpha: float = 1.0,
    n_splits: int = 5,
    seed: int = 0,
) -> list[LayerScore]:
    """Rank layers by cross-validated confidence-readout R², descending."""
    scores = ridge_r2_by_layer(
        states_by_layer,
        targets,
        alpha=alpha,
        n_splits=n_splits,
        seed=seed,
    )
    ranked = [LayerScore(layer=layer, r2=score) for layer, score in scores.items()]
    return sorted(
        ranked,
        key=lambda item: (np.isnan(item.r2), -(item.r2 if np.isfinite(item.r2) else -np.inf)),
    )


__all__ = [
    "ConfidenceSummary",
    "ConfidenceVectors",
    "LayerScore",
    "build_confidence_vectors",
    "fit_temperature",
    "option_nll",
    "rank_confidence_layers",
    "ridge_r2_by_layer",
    "select_margin_trials",
    "softmax_option_probs",
    "summarize_confidence",
]

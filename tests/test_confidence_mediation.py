"""Tests for confidence calibration and direction construction."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from cotlab.analysis.confidence import (
    ConfidenceVectors,
    build_confidence_vectors,
    fit_temperature,
    option_nll,
    rank_confidence_layers,
    ridge_r2_by_layer,
    select_margin_trials,
    softmax_option_probs,
    summarize_confidence,
)
from cotlab.datasets.loaders import SimpleQA4MCQDataset
from cotlab.experiments.confidence_mediation import (
    ConfidenceMediationExperiment,
    _answer_index,
    _chat_mcq_prompt,
    _hidden_size,
    _mcq_prompt,
)
from cotlab.patching.hooks import HookManager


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


def test_select_margin_trials_balances_unequal_tails() -> None:
    # The top candidate pool is all option 0, so option balancing limits the
    # high tail to one trial. The low pool contains other options and can
    # fill three; the function must return equal-sized tails.
    logits = np.zeros((12, 5), dtype=float)
    logits[:9, 0] = np.linspace(9.0, 5.0, 9)
    logits[9, 1] = 1.0
    logits[10, 2] = 1.0
    logits[11, 3] = 1.0
    labels = np.zeros(12, dtype=int)
    high, low = select_margin_trials(
        logits,
        labels,
        abstain_index=4,
        require_correct=False,
        n_high=3,
        n_low=3,
        max_option_share=0.28,
    )

    assert len(high) == len(low) == 1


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


def test_neuron_conditions_use_their_own_layer_norm() -> None:
    backend = _ToyBackend()
    vectors = ConfidenceVectors(
        v_high=np.ones(8),
        v_low=-np.ones(8),
        raw_direction=np.ones(8),
        residual_norm=10.0,
        scale=0.03,
    )
    experiment = ConfidenceMediationExperiment(
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[1.0],
        controls=[],
    )

    conditions = experiment._conditions(
        backend,
        0,
        vectors,
        residual_norms={0: 10.0, 1: 100.0},
    )
    by_name = {condition.name: condition for condition in conditions}
    inc = by_name["neuron_increaser_a1"]
    dec = by_name["neuron_decreaser_a1"]

    assert inc.delta is not None and dec.delta is not None
    assert np.linalg.norm(dec.delta) > 5 * np.linalg.norm(inc.delta)


def test_controls_reuse_same_direction_across_doses() -> None:
    backend = _ToyBackend()
    vectors = ConfidenceVectors(
        v_high=np.ones(8),
        v_low=-np.ones(8),
        raw_direction=np.ones(8),
        residual_norm=10.0,
        scale=0.03,
    )
    experiment = ConfidenceMediationExperiment(
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[0.5, 1.5],
        controls=["random", "norm"],
        control_seeds=1,
    )

    conditions = experiment._conditions(
        backend,
        0,
        vectors,
        residual_norms={0: 10.0, 1: 100.0},
    )
    by_name = {condition.name: condition for condition in conditions}
    for prefix in ["random_direction_s0", "norm_matched_s0"]:
        first = by_name[f"{prefix}_a0.5"]
        second = by_name[f"{prefix}_a1.5"]
        assert first.delta is not None and second.delta is not None
        np.testing.assert_allclose(first.delta / 0.5, second.delta / 1.5)


def test_controls_only_excludes_treatment_arms() -> None:
    backend = _ToyBackend()
    vectors = ConfidenceVectors(
        v_high=np.ones(8),
        v_low=-np.ones(8),
        raw_direction=np.ones(8),
        residual_norm=10.0,
        scale=0.03,
    )
    experiment = ConfidenceMediationExperiment(
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[0.5],
        controls=["random", "norm"],
        control_seeds=1,
        controls_only=True,
    )

    conditions = experiment._conditions(backend, 0, vectors, residual_norms={0: 10.0, 1: 100.0})
    names = {condition.name for condition in conditions}

    assert not any(name.startswith("confidence_") for name in names)
    assert not any(name.startswith("neuron_increaser") for name in names)
    assert not any(name.startswith("neuron_decreaser") for name in names)
    assert "random_direction_s0_a0.5" in names
    assert "norm_matched_s0_a0.5" in names


def test_include_neurons_false_excludes_neuron_arms_and_controls() -> None:
    backend = _ToyBackend()
    vectors = ConfidenceVectors(
        v_high=np.ones(8),
        v_low=-np.ones(8),
        raw_direction=np.ones(8),
        residual_norm=10.0,
        scale=0.03,
    )
    experiment = ConfidenceMediationExperiment(
        increaser=(0, 0),
        decreaser=(1, 0),
        include_neurons=False,
        alphas=[0.5],
        controls=["random", "norm", "neuron"],
        control_seeds=1,
        neuron_control_seeds=1,
    )

    conditions = experiment._conditions(backend, 0, vectors, residual_norms={0: 10.0, 1: 100.0})
    names = {condition.name for condition in conditions}

    assert "confidence_high_a0.5" in names
    assert "confidence_low_a0.5" in names
    assert "random_direction_s0_a0.5" in names
    assert "norm_matched_s0_a0.5" in names
    assert not any(name.startswith("neuron_increaser") for name in names)
    assert not any(name.startswith("neuron_decreaser") for name in names)
    assert not any(name.startswith("neuron_random") for name in names)


def test_neuron_controls_use_treatment_layers() -> None:
    backend = _ToyBackend()
    vectors = ConfidenceVectors(
        v_high=np.ones(8),
        v_low=-np.ones(8),
        raw_direction=np.ones(8),
        residual_norm=10.0,
        scale=0.03,
    )
    experiment = ConfidenceMediationExperiment(
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[0.5],
        controls=["neuron"],
        neuron_control_seeds=1,
    )

    conditions = experiment._conditions(backend, 0, vectors, residual_norms={0: 10.0, 1: 100.0})
    by_name = {condition.name: condition for condition in conditions}

    assert by_name["neuron_random_L0_s0_a0.5"].layer == 0
    assert by_name["neuron_random_L1_s0_a0.5"].layer == 1


def test_hidden_size_reads_nested_text_config() -> None:
    model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=2560)))
    assert _hidden_size(model) == 2560


def test_option_shuffle_is_deterministic_and_spreads_labels() -> None:
    samples = [
        {"id": i, "question": f"Question {i}?", "options": ["a", "b", "c", "d"], "answer": 0}
        for i in range(20)
    ]
    experiment = ConfidenceMediationExperiment(shuffle_seed=1042)

    first = experiment._prepare(_ToyBackend(), samples)
    second = experiment._prepare(_ToyBackend(), samples)

    assert [item["label"] for item in first] == [item["label"] for item in second]
    assert [item["prompt"] for item in first] == [item["prompt"] for item in second]
    assert len({item["label"] for item in first}) > 1


def test_mcq_prompt_and_answer_index() -> None:
    prompt = _mcq_prompt("What is 2+2?", ["3", "4", "5", "6"], include_abstain=True)
    assert "1) 3" in prompt
    assert "choose '5'" in prompt
    assert prompt.rstrip().endswith("Answer:")
    assert "Abstain" not in prompt

    options = ["3", "4", "5", "6"]
    assert _answer_index({"answer": 1}, options) == 1
    assert _answer_index({"answer": "4"}, options) == 1
    with pytest.raises(ValueError, match="does not match"):
        _answer_index({"answer": "7"}, options)


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int = 8, intermediate: int = 16):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.post_feedforward_layernorm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.ones(
            *x.shape[:-1],
            self.mlp.down_proj.in_features,
            dtype=x.dtype,
            device=x.device,
        )
        return x + self.post_feedforward_layernorm(self.mlp.down_proj(z))


class _ToyInner(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(hidden), _ToyLayer(hidden)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _ToyModel(nn.Module):
    def __init__(self, hidden: int = 8, vocab: int = 32):
        super().__init__()
        self.config = SimpleNamespace(model_type="gemma3", hidden_size=hidden)
        self.model = _ToyInner(hidden)
        self.embedding = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            # "1" is encoded as 17 by _ToyTokenizer; make it the high-logit option.
            self.lm_head.weight[17] = 1.0

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        x = self.embedding(input_ids)
        x = self.model(x)
        return SimpleNamespace(logits=self.lm_head(x))


class _ToyTokenizer:
    def __call__(self, prompt: str, return_tensors: object = None) -> dict:
        seed = sum(ord(c) for c in prompt)
        return {"input_ids": [1, 2, 3, 4, 2 + seed % 10]}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        letter = text.strip()
        if len(letter) == 1 and letter in "ABCDE":
            return [10 + "ABCDE".index(letter)]
        return [ord(text[-1]) % 32]


class _ToyBackend:
    def __init__(self) -> None:
        torch.manual_seed(0)
        self.device = "cpu"
        self.model = _ToyModel()
        self.tokenizer = _ToyTokenizer()
        self.hook_manager = HookManager(self.model)
        self.model_name = "toy"
        self.supports_activations = True


def test_confidence_mediation_toy_run() -> None:
    samples = [
        {"id": i, "question": f"Question {i}?", "options": ["a", "b", "c", "d"], "answer": 0}
        for i in range(10)
    ]
    backend = _ToyBackend()
    experiment = ConfidenceMediationExperiment(
        vector_samples=samples[:5],
        samples=samples[5:],
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[0.5],
        controls=[],
        confidence_layer=0,
        n_high=2,
        n_low=2,
        max_option_share=1.0,
        require_correct=False,
        seed=0,
    )

    result = experiment.run(backend)

    assert result.metrics["n_vector_samples"] == 5
    assert result.metrics["n_eval_samples"] == 5
    assert result.metrics["no_op_identical"] is True
    assert result.metrics["selected_confidence_layer"] in backend.hook_manager.available_layers
    assert "confidence_high_a0.5" in result.metrics["conditions"]
    assert result.metrics["n_rows"] > 0


def test_confidence_mediation_config_target() -> None:
    path = Path(__file__).parent.parent / "conf/experiment/confidence_mediation.yaml"
    cfg = OmegaConf.load(path)
    assert cfg._target_ == "cotlab.experiments.ConfidenceMediationExperiment"
    assert cfg.include_abstain is True
    assert cfg.vector_scale == pytest.approx(0.03)


def test_confidence_mediation_output_truncates_without_resume(tmp_path: Path) -> None:
    samples = [
        {"id": i, "question": f"Question {i}?", "options": ["a", "b", "c", "d"], "answer": 0}
        for i in range(8)
    ]
    backend = _ToyBackend()
    output_path = tmp_path / "rows.jsonl"
    experiment = ConfidenceMediationExperiment(
        vector_samples=samples[:4],
        samples=samples[4:],
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[0.5],
        controls=[],
        confidence_layer=0,
        n_high=2,
        n_low=2,
        max_option_share=1.0,
        require_correct=False,
        output_path=str(output_path),
        resume=False,
        seed=0,
    )

    experiment.run(backend)
    first = output_path.read_text().count("\n")
    experiment.run(backend)
    second = output_path.read_text().count("\n")

    assert first > 0
    assert second == first


def test_confidence_mediation_resumes_without_duplicates(tmp_path: Path) -> None:
    samples = [
        {"id": i, "question": f"Question {i}?", "options": ["a", "b", "c", "d"], "answer": 0}
        for i in range(8)
    ]
    backend = _ToyBackend()
    output_path = tmp_path / "rows.jsonl"
    experiment = ConfidenceMediationExperiment(
        vector_samples=samples[:4],
        samples=samples[4:],
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[0.5],
        controls=[],
        confidence_layer=0,
        n_high=2,
        n_low=2,
        max_option_share=1.0,
        require_correct=False,
        output_path=str(output_path),
        resume=True,
        seed=0,
    )

    experiment.run(backend)
    first = output_path.read_text().count("\n")
    experiment.run(backend)
    second = output_path.read_text().count("\n")

    assert first > 0
    assert second == first


def test_confidence_mediation_rejects_vector_eval_overlap() -> None:
    samples = [{"id": "same", "question": "Q?", "options": ["a", "b", "c", "d"], "answer": 0}]
    experiment = ConfidenceMediationExperiment(
        vector_samples=samples,
        samples=samples,
        increaser=(0, 0),
        decreaser=(1, 0),
        alphas=[0.5],
        controls=[],
    )

    with pytest.raises(ValueError, match="overlap"):
        experiment.run(_ToyBackend())


def test_simpleqa_4mcq_dataset_parses_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_path = tmp_path / "phase1_questions.csv"
    csv_path.write_text(
        "question,choice_1,choice_2,choice_3,choice_4\n"
        "Who wrote Hamlet?,Shakespeare,Marlowe,Jonson,Webster\n"
        "What is 2+2?,4,3,5,6\n"
    )
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: str(csv_path),
    )

    dataset = SimpleQA4MCQDataset(split="phase1")

    assert len(dataset) == 2
    first = dataset[0]
    assert first.text == "Who wrote Hamlet?"
    assert first.metadata["options"] == ["Shakespeare", "Marlowe", "Jonson", "Webster"]
    assert first.metadata["answer"] == 0
    assert first.metadata["id"] == "phase1_0"


class _ChatTokenizer:
    chat_template = "dummy"

    def apply_chat_template(
        self,
        messages,
        tokenize,
        add_generation_prompt,
        enable_thinking=None,
    ):
        assert tokenize is False
        assert add_generation_prompt is True
        assert enable_thinking is False
        return f"<chat>{messages[0]['content']}"


def test_chat_mcq_prompt_strips_answer_cue_and_disables_thinking() -> None:
    prompt = _mcq_prompt("Question?", ["a", "b", "c", "d"], include_abstain=True)

    out = _chat_mcq_prompt(_ChatTokenizer(), prompt)

    assert out.startswith("<chat>")
    assert "Answer:" not in out
    assert "Question: Question?" in out

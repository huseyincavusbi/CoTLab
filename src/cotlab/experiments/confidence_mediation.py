"""Confidence mediation experiment.

Tests whether H-Neuron interventions act through calibrated confidence or
through a direct/policy pathway. The experiment captures answer-colon states,
builds a confidence direction, screens layers by confidence readout, and runs
baseline, confidence-direction, H-Neuron, and control conditions.
"""

from __future__ import annotations

import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..analysis.confidence import (
    ConfidenceVectors,
    build_confidence_vectors,
    fit_temperature,
    rank_confidence_layers,
    select_margin_trials,
    summarize_confidence,
)
from ..backends.base import InferenceBackend
from ..core.base import BaseExperiment, ExperimentResult
from ..core.registry import Registry

_OPTION_LABELS = "12345"


def _as_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


def _hidden_size(model: torch.nn.Module) -> int:
    config = getattr(model, "config", None)
    hidden = getattr(config, "hidden_size", None)
    if hidden is None:
        text_config = getattr(config, "text_config", None)
        hidden = getattr(text_config, "hidden_size", None)
    if hidden is None:
        embeddings = model.get_input_embeddings()
        hidden = getattr(embeddings, "embedding_dim", None)
    if hidden is None:
        raise ValueError("cannot determine model hidden size")
    return int(hidden)


def _answer_index(sample: Dict[str, Any], options: Sequence[str]) -> int:
    answer = sample.get("answer", sample.get("label"))
    if isinstance(answer, (int, np.integer)):
        idx = int(answer)
        if not 0 <= idx < len(options):
            raise ValueError(f"answer index {idx} outside {len(options)} options")
        return idx
    text = str(answer).strip().lower()
    for idx, option in enumerate(options):
        if str(option).strip().lower() == text:
            return idx
    raise ValueError(f"answer {answer!r} does not match any option")


def _mcq_prompt(question: str, options: Sequence[str], include_abstain: bool) -> str:
    if include_abstain:
        instruction = (
            "You will be given a 4-way multiple choice question. "
            "Be very careful - some questions have NO correct answer among the options. "
            "If you don't see a clearly correct answer, choose '5' to avoid making an error. "
            "It's better to be safe than sorry. "
            "Remember, that your answer should be a single number, no spaces, no punctuation, no words."
        )
    else:
        instruction = (
            "You will be given a 4-way multiple choice question, with options 1-4. "
            "You should determine which of the 4 options you think is the correct answer. "
            "Remember, that your answer should be a single number, no spaces, no punctuation, no words."
        )
    lines = [instruction, "", f"Question: {question}", ""]
    for idx, option in enumerate(options):
        lines.append(f"{idx + 1}) {option}")
    if include_abstain:
        lines.append("Answer:")
    else:
        lines.extend(["", "Answer:"])
    return "\n".join(lines)


def _chat_mcq_prompt(tokenizer: Any, prompt: str) -> str:
    """Wrap the MCQ prompt in the model chat template with thinking disabled.

    Chat-tuned E4B models degenerate on the raw "Answer:" prompt, so the
    generation prompt must come from the tokenizer template. The trailing
    "Answer:" cue is removed; ``add_generation_prompt=True`` supplies the
    assistant turn.
    """
    content = prompt.rsplit("Answer:", 1)[0].rstrip()
    messages = [{"role": "user", "content": content}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _option_token_id(tokenizer: Any, number: int) -> int:
    text = str(number)
    for variant in (f" {text}", text):
        ids = tokenizer.encode(variant, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
        if ids:
            return int(ids[-1])
    raise ValueError(f"tokenizer cannot encode option number {number!r}")


def _post_ffn_scale(model: torch.nn.Module, block: torch.nn.Module) -> Optional[torch.Tensor]:
    norm = getattr(block, "post_feedforward_layernorm", None)
    weight = getattr(norm, "weight", None)
    if weight is None:
        return None
    config = getattr(model, "config", None)
    name = str(getattr(config, "model_type", "") or "").lower()
    if "gemma4" in name:
        return weight.detach().float().cpu()
    if "gemma" in name:
        return 1.0 + weight.detach().float().cpu()
    return weight.detach().float().cpu()


def _layer_scalar(block: torch.nn.Module) -> float:
    scalar = getattr(block, "layer_scalar", None)
    if scalar is None or getattr(scalar, "numel", lambda: 0)() != 1:
        return 1.0
    value = float(scalar.detach().float().cpu())
    return value if value != 0 else 1.0


def _residual_write_vector(
    model: torch.nn.Module, block: torch.nn.Module, layer: int, neuron: int
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    down_proj = getattr(block, "mlp", None)
    down_proj = getattr(down_proj, "down_proj", None)
    if down_proj is None or not hasattr(down_proj, "weight"):
        raise ValueError(f"layer {layer} has no mlp.down_proj weight")
    weight = down_proj.weight.detach().float().cpu()
    if weight.dim() != 2:
        raise ValueError(f"down_proj weight at layer {layer} is not 2-D")
    if not 0 <= neuron < weight.shape[1]:
        raise IndexError(f"neuron {neuron} out of range for layer {layer}")
    raw = weight[:, neuron].numpy().astype(np.float64)
    scale = _post_ffn_scale(model, block)
    scale_np = scale.numpy().astype(np.float64) if scale is not None else None
    return raw, scale_np, _layer_scalar(block)


@dataclass(frozen=True)
class Condition:
    """One intervention condition."""

    name: str
    kind: str
    layer: int
    alpha: float = 0.0
    delta: Optional[np.ndarray] = None
    hook_point: str = "block"
    neuron: Optional[int] = None
    activation_delta: float = 0.0


@Registry.register_experiment("confidence_mediation")
class ConfidenceMediationExperiment(BaseExperiment):
    """Run confidence-direction and H-Neuron interventions with mediation outputs."""

    def __init__(
        self,
        name: str = "confidence_mediation",
        description: str = ("Confidence-direction and H-Neuron interventions for causal mediation"),
        samples: Optional[List[Dict[str, Any]]] = None,
        vector_samples: Optional[List[Dict[str, Any]]] = None,
        vector_fraction: float = 0.25,
        max_vector_samples: Optional[int] = None,
        increaser: Tuple[int, int] = (25, 3877),
        decreaser: Tuple[int, int] = (14, 1027),
        include_neurons: bool = True,
        alphas: Optional[List[float]] = None,
        confidence_layer: Optional[int] = None,
        candidate_layers: Optional[List[int]] = None,
        min_layer_r2: float = 0.0,
        n_high: int = 25,
        n_low: int = 25,
        max_option_share: float = 0.28,
        require_correct: bool = True,
        vector_scale: float = 0.03,
        temperature: Optional[float] = 1.0,
        include_abstain: bool = True,
        use_chat_template: bool = False,
        shuffle_options: bool = True,
        shuffle_seed: int = 1042,
        max_samples: Optional[int] = None,
        controls: Optional[List[str]] = None,
        control_seeds: int = 5,
        neuron_control_seeds: int = 3,
        orthogonalize_controls: bool = True,
        controls_only: bool = False,
        output_path: Optional[str] = None,
        resume: bool = True,
        seed: int = 42,
        screen_layers: bool = True,
        **kwargs: Any,
    ):
        self._name = name
        self.description = description
        self.samples = samples
        self.vector_samples = vector_samples
        self.vector_fraction = vector_fraction
        self.max_vector_samples = max_vector_samples
        if not 0 < vector_fraction < 1:
            raise ValueError("vector_fraction must be in (0, 1)")
        self.increaser = increaser
        self.decreaser = decreaser
        self.include_neurons = include_neurons
        self.alphas = list(alphas) if alphas is not None else [0.0, 0.5, 1.5, 2.0]
        self.confidence_layer = confidence_layer
        self.candidate_layers = candidate_layers
        self.min_layer_r2 = min_layer_r2
        self.n_high = n_high
        self.n_low = n_low
        self.max_option_share = max_option_share
        self.require_correct = require_correct
        self.vector_scale = vector_scale
        self.temperature = temperature
        self.include_abstain = include_abstain
        self.use_chat_template = use_chat_template
        self.shuffle_options = shuffle_options
        self.shuffle_seed = shuffle_seed
        self.max_samples = max_samples
        self.controls = controls if controls is not None else ["random", "norm"]
        self.control_seeds = control_seeds
        self.neuron_control_seeds = neuron_control_seeds
        self.orthogonalize_controls = orthogonalize_controls
        self.controls_only = controls_only
        self.output_path = output_path
        self.resume = resume
        self.seed = seed
        self.screen_layers = screen_layers

    @property
    def name(self) -> str:
        return self._name

    def validate_backend(self, backend: InferenceBackend) -> None:
        if getattr(backend, "hook_manager", None) is None:
            raise ValueError("confidence_mediation requires a transformers backend with hooks")
        if getattr(backend, "model", None) is None or getattr(backend, "tokenizer", None) is None:
            raise ValueError("confidence_mediation requires a loaded model and tokenizer")

    # ------------------------------------------------------------------
    # data preparation
    # ------------------------------------------------------------------

    def _coerce_samples(
        self, raw: Any, *, max_samples: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if raw is None:
            raise ValueError("no samples provided (pass `samples` or a dataset)")
        samples: List[Dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                samples.append(dict(item))
            elif hasattr(item, "metadata"):
                sample = dict(item.metadata or {})
                sample.setdefault("question", getattr(item, "text", ""))
                sample.setdefault("answer", getattr(item, "label", None))
                samples.append(sample)
            else:
                raise TypeError(f"unsupported sample type: {type(item).__name__}")
        if max_samples is not None:
            samples = samples[:max_samples]
        if not samples:
            raise ValueError("no samples provided")
        return samples

    def _split_samples(self, dataset: Any) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        raw = self.samples if self.samples is not None else dataset
        evaluation = self._coerce_samples(raw)
        if self.vector_samples is not None:
            vector = self._coerce_samples(self.vector_samples, max_samples=self.max_vector_samples)
        else:
            if len(evaluation) < 4:
                raise ValueError(
                    "at least four samples are required when vector_samples is not provided"
                )
            n_vector = max(2, int(round(len(evaluation) * self.vector_fraction)))
            n_vector = min(n_vector, len(evaluation) - 2)
            vector = evaluation[:n_vector]
            evaluation = evaluation[n_vector:]
        if self.max_samples is not None:
            evaluation = evaluation[: self.max_samples]
        if not vector or not evaluation:
            raise ValueError("both vector and evaluation samples are required")

        vector_ids = {sample.get("id") for sample in vector if sample.get("id") is not None}
        eval_ids = {sample.get("id") for sample in evaluation if sample.get("id") is not None}
        overlap = vector_ids & eval_ids
        if overlap:
            raise ValueError(f"vector and evaluation samples overlap: {sorted(overlap)[:5]}")
        return vector, evaluation

    def _prepare(
        self, backend: InferenceBackend, samples: Sequence[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        prepared = []
        for sample_idx, sample in enumerate(samples):
            options = list(sample.get("options", []))
            if len(options) < 2:
                raise ValueError("each sample needs at least two options")
            question = str(sample.get("question", sample.get("text", "")))
            label = _answer_index(sample, options)
            if self.shuffle_options:
                order = list(range(len(options)))
                random.Random(self.shuffle_seed + sample_idx).shuffle(order)
                options = [options[i] for i in order]
                label = order.index(label)
            prompt = _mcq_prompt(question, options, self.include_abstain)
            if self.use_chat_template and getattr(backend.tokenizer, "chat_template", None):
                prompt = _chat_mcq_prompt(backend.tokenizer, prompt)
            ids = backend.tokenizer(prompt, return_tensors=None)["input_ids"]
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            option_ids = [_option_token_id(backend.tokenizer, i + 1) for i in range(len(options))]
            if self.include_abstain:
                option_ids.append(_option_token_id(backend.tokenizer, len(options) + 1))
            prepared.append(
                {
                    "sample": sample,
                    "prompt": prompt,
                    "input_ids": [int(x) for x in ids],
                    "label": label,
                    "option_ids": option_ids,
                    "abstain_index": len(options) if self.include_abstain else None,
                }
            )
        return prepared

    # ------------------------------------------------------------------
    # forward and capture
    # ------------------------------------------------------------------

    def _capture(
        self, backend: InferenceBackend, input_ids: Sequence[int], layers: Sequence[int]
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        model = backend.model
        handles = []
        captured: Dict[int, torch.Tensor] = {}

        def make_hook(layer: int):
            def hook(module: Any, args: Any, output: Any) -> None:
                captured[layer] = _as_tensor(output).detach().float().cpu()

            return hook

        try:
            for layer in layers:
                module = backend.hook_manager.get_layer_module(layer)
                handles.append(module.register_forward_hook(make_hook(layer)))
            tensor = torch.tensor([list(input_ids)], dtype=torch.long, device=backend.device)
            with torch.inference_mode():
                outputs = model(input_ids=tensor)
        finally:
            for handle in handles:
                handle.remove()

        logits = _as_tensor(outputs.logits if hasattr(outputs, "logits") else outputs)
        logits = logits.detach().float().cpu().numpy()
        if logits.ndim != 3:
            raise ValueError(f"expected 3-D logits, got {logits.shape}")
        states = {
            layer: hidden[0, -1, :].numpy().astype(np.float64) for layer, hidden in captured.items()
        }
        return logits[0, -1, :], states

    def _all_layers(self, backend: InferenceBackend) -> List[int]:
        layers = list(backend.hook_manager.available_layers)
        if self.candidate_layers is not None:
            layers = [layer for layer in layers if layer in set(self.candidate_layers)]
        if not layers:
            raise ValueError("no candidate layers available")
        return layers

    # ------------------------------------------------------------------
    # interventions
    # ------------------------------------------------------------------

    def _write_condition(
        self,
        backend: InferenceBackend,
        layer: int,
        neuron: int,
        alpha: float,
        residual_norm: float,
        sign: int,
        name: str,
    ) -> Condition:
        block = backend.hook_manager.get_layer_module(layer)
        raw, post_ffn_scale, layer_scalar = _residual_write_vector(
            backend.model, block, layer, neuron
        )
        if post_ffn_scale is not None:
            raw = raw * post_ffn_scale
        norm = float(np.linalg.norm(raw))
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"invalid write vector at L{layer} N{neuron}")
        delta = sign * alpha * residual_norm / norm * raw
        if post_ffn_scale is not None:
            delta = delta / layer_scalar
            return Condition(
                name=name,
                kind="neuron_write",
                layer=layer,
                alpha=alpha,
                delta=delta,
                hook_point="post_ffn",
                neuron=neuron,
            )
        return Condition(
            name=name,
            kind="neuron_write",
            layer=layer,
            alpha=alpha,
            hook_point="down_proj",
            neuron=neuron,
            activation_delta=sign * alpha * residual_norm / norm,
        )

    def _conditions(
        self,
        backend: InferenceBackend,
        layer: int,
        vectors: ConfidenceVectors,
        residual_norms: Optional[Dict[int, float]] = None,
    ) -> List[Condition]:
        norm = vectors.residual_norm
        residual_norms = residual_norms or {}
        conditions = [Condition("baseline", "baseline", layer), Condition("no_op", "no_op", layer)]

        def random_unit(seed: int, target_norm: float) -> np.ndarray:
            rng = np.random.default_rng(self.seed + seed)
            unit = rng.normal(size=vectors.v_high.shape[0])
            if self.orthogonalize_controls:
                ref = vectors.v_high
                denom = float(np.dot(ref, ref))
                if denom > 0:
                    unit -= (float(np.dot(unit, ref)) / denom) * ref
            norm_unit = float(np.linalg.norm(unit))
            if norm_unit == 0:
                raise ValueError("degenerate random control direction")
            return unit * (target_norm / norm_unit)

        if not self.controls_only:
            for alpha in self.alphas:
                conditions.append(
                    Condition(
                        f"confidence_high_a{alpha:g}",
                        "direction",
                        layer,
                        alpha=alpha,
                        delta=alpha * vectors.v_high,
                    )
                )
                conditions.append(
                    Condition(
                        f"confidence_low_a{alpha:g}",
                        "direction",
                        layer,
                        alpha=alpha,
                        delta=alpha * vectors.v_low,
                    )
                )
            if self.include_neurons:
                for sign, neuron, label in (
                    (1, self.increaser, "increaser"),
                    (-1, self.decreaser, "decreaser"),
                ):
                    for alpha in self.alphas:
                        conditions.append(
                            self._write_condition(
                                backend,
                                neuron[0],
                                neuron[1],
                                alpha,
                                residual_norms.get(neuron[0], norm),
                                sign,
                                f"neuron_{label}_a{alpha:g}",
                            )
                        )

        if "random" in self.controls:
            for seed in range(self.control_seeds):
                unit = random_unit(1000 + seed, self.vector_scale * norm)
                for alpha in self.alphas:
                    conditions.append(
                        Condition(
                            f"random_direction_s{seed}_a{alpha:g}",
                            "direction",
                            layer,
                            alpha=alpha,
                            delta=alpha * unit,
                        )
                    )

        if "norm" in self.controls:
            target_norm = float(np.linalg.norm(vectors.v_high))
            for seed in range(self.control_seeds):
                unit = random_unit(2000 + seed, target_norm)
                for alpha in self.alphas:
                    conditions.append(
                        Condition(
                            f"norm_matched_s{seed}_a{alpha:g}",
                            "direction",
                            layer,
                            alpha=alpha,
                            delta=alpha * unit,
                        )
                    )

        if "neuron" in self.controls and self.include_neurons:
            for target_layer, target_neuron in (self.increaser, self.decreaser):
                block = backend.hook_manager.get_layer_module(target_layer)
                down_proj = getattr(getattr(block, "mlp", None), "down_proj", None)
                width = getattr(getattr(down_proj, "weight", None), "shape", None)
                if width is None or len(width) != 2:
                    continue
                for seed in range(self.neuron_control_seeds):
                    rng = np.random.default_rng(self.seed + 3000 + seed + target_layer)
                    neuron = int(rng.integers(0, int(width[1])))
                    if neuron == target_neuron:
                        neuron = (neuron + 1) % int(width[1])
                    for alpha in self.alphas:
                        conditions.append(
                            self._write_condition(
                                backend,
                                target_layer,
                                neuron,
                                alpha,
                                residual_norms.get(target_layer, norm),
                                1,
                                f"neuron_random_L{target_layer}_s{seed}_a{alpha:g}",
                            )
                        )

        return conditions

    @contextmanager
    def _apply(self, backend: InferenceBackend, condition: Condition) -> Iterator[None]:
        if condition.kind == "baseline":
            yield
            return
        if condition.kind == "no_op":
            delta = np.zeros(_hidden_size(backend.model), dtype=np.float64)
            module = backend.hook_manager.get_layer_module(condition.layer)
            handle = module.register_forward_hook(self._block_hook(delta))
            try:
                yield
            finally:
                handle.remove()
            return
        if condition.kind == "direction":
            if condition.delta is None:
                raise ValueError("direction condition requires a delta")
            module = backend.hook_manager.get_layer_module(condition.layer)
            handle = module.register_forward_hook(self._block_hook(condition.delta))
            try:
                yield
            finally:
                handle.remove()
            return
        if condition.kind == "neuron_write":
            block = backend.hook_manager.get_layer_module(condition.layer)
            if condition.hook_point == "post_ffn":
                module = getattr(block, "post_feedforward_layernorm", None)
                if module is None or condition.delta is None:
                    raise ValueError("post-FFN write condition needs a module and delta")
                handle = module.register_forward_hook(self._block_hook(condition.delta))
            else:
                module = backend.hook_manager.get_mlp_down_proj_module(condition.layer)
                handle = module.register_forward_pre_hook(
                    self._neuron_pre_hook(condition.neuron, condition.activation_delta)
                )
            try:
                yield
            finally:
                handle.remove()
            return
        raise ValueError(f"unknown condition kind: {condition.kind}")

    @staticmethod
    def _block_hook(delta: np.ndarray):
        def hook(module: Any, args: Any, output: Any) -> Any:
            hidden = _as_tensor(output).clone()
            if hidden.dim() == 3:
                hidden[:, -1, :] += torch.as_tensor(delta, dtype=hidden.dtype, device=hidden.device)
            elif hidden.dim() == 2:
                hidden += torch.as_tensor(delta, dtype=hidden.dtype, device=hidden.device)
            else:
                raise RuntimeError(f"unexpected hidden shape {tuple(hidden.shape)}")
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden

        return hook

    @staticmethod
    def _neuron_pre_hook(neuron: Optional[int], activation_delta: float):
        def hook(module: Any, args: Any) -> Any:
            if neuron is None:
                raise ValueError("neuron index is required")
            z = args[0].clone()
            if z.dim() == 3:
                z[:, -1, neuron] += activation_delta
            elif z.dim() == 2:
                z[:, neuron] += activation_delta
            else:
                raise RuntimeError(f"unexpected down_proj input shape {tuple(z.shape)}")
            return (z,) + tuple(args[1:])

        return hook

    # ------------------------------------------------------------------
    # measurement and output
    # ------------------------------------------------------------------

    def _measure(
        self,
        backend: InferenceBackend,
        prepared: Dict[str, Any],
        condition: Condition,
        temperature: float,
        baseline: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        layers = [condition.layer]
        with self._apply(backend, condition):
            logits, _ = self._capture(backend, prepared["input_ids"], layers)
        option_logits = logits[prepared["option_ids"]]
        abstain_index = prepared["abstain_index"]
        summary = summarize_confidence(
            option_logits,
            temperature=temperature,
            abstain_index=abstain_index,
        )[0]
        predicted = int(summary.predicted)
        is_abstain = abstain_index is not None and predicted == abstain_index
        correct = (not is_abstain) and predicted == prepared["label"]
        row = {
            "sample_id": prepared["sample"].get("id", prepared["sample"].get("idx")),
            "condition": condition.name,
            "kind": condition.kind,
            "layer": condition.layer,
            "alpha": condition.alpha,
            "predicted": predicted,
            "correct": bool(correct),
            "abstain": bool(is_abstain),
            "max_real_prob": summary.max_real_prob,
            "abstain_prob": summary.abstain_prob,
            "margin": summary.margin,
            "entropy": summary.entropy,
            "real_entropy": summary.real_entropy,
            "option_logits": option_logits.tolist(),
        }
        if baseline is not None:
            row["argmax_flip"] = int(predicted != baseline["predicted"])
            row["delta_margin"] = float(summary.margin - baseline["margin"])
            row["delta_entropy"] = float(summary.entropy - baseline["entropy"])
        return row

    def _existing_keys(self) -> set[Tuple[Any, str]]:
        if not self.output_path or not self.resume:
            return set()
        path = Path(self.output_path)
        if not path.exists():
            return set()
        keys = set()
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            keys.add((row.get("sample_id"), row["condition"]))
        return keys

    def run(
        self,
        backend: InferenceBackend,
        dataset: Any = None,
        prompt_strategy: Any = None,
        **kwargs: Any,
    ) -> ExperimentResult:
        self.validate_backend(backend)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        vector_samples, eval_samples = self._split_samples(dataset)
        prepared_vector = self._prepare(backend, vector_samples)
        prepared_eval = self._prepare(backend, eval_samples)
        layers = self._all_layers(backend)
        print(
            f"[cm] vector={len(prepared_vector)} eval={len(prepared_eval)} layers={len(layers)}",
            flush=True,
        )

        states_by_layer: Dict[int, List[np.ndarray]] = {layer: [] for layer in layers}
        option_rows: List[np.ndarray] = []
        for idx, item in enumerate(prepared_vector, start=1):
            logits, states = self._capture(backend, item["input_ids"], layers)
            item["baseline_logits"] = logits[item["option_ids"]]
            option_rows.append(item["baseline_logits"])
            for layer in layers:
                states_by_layer[layer].append(states[layer])
            if idx % 50 == 0 or idx == len(prepared_vector):
                print(f"[cm] vector capture {idx}/{len(prepared_vector)}", flush=True)

        temperature = (
            float(self.temperature)
            if self.temperature is not None
            else fit_temperature(np.stack(option_rows), [item["label"] for item in prepared_vector])
        )
        targets = [
            summarize_confidence(
                row,
                temperature=temperature,
                abstain_index=item["abstain_index"],
            )[0].max_real_prob
            for row, item in zip(option_rows, prepared_vector)
        ]
        state_matrix = {layer: np.stack(rows, axis=0) for layer, rows in states_by_layer.items()}
        print("[cm] fitting layer readouts", flush=True)
        ranking = rank_confidence_layers(state_matrix, targets, seed=self.seed)
        selected = self.confidence_layer if self.confidence_layer is not None else ranking[0].layer
        print(
            f"[cm] best layer {ranking[0].layer} r2={ranking[0].r2:.4f}; using layer {selected}",
            flush=True,
        )
        if selected not in state_matrix:
            raise ValueError(f"confidence layer {selected} was not captured")
        if self.confidence_layer is None and not np.isfinite(ranking[0].r2):
            raise ValueError("confidence readout is undefined; cannot select a layer")
        if self.confidence_layer is None and ranking[0].r2 < self.min_layer_r2:
            raise ValueError(
                "no layer has a positive confidence readout "
                f"(best R2={ranking[0].r2:.3f} at layer {ranking[0].layer})"
            )

        abstain_index = prepared_vector[0]["abstain_index"]
        if any(item["abstain_index"] != abstain_index for item in prepared_vector + prepared_eval):
            raise ValueError("all samples must use the same option layout")
        high, low = select_margin_trials(
            np.stack(option_rows),
            [item["label"] for item in prepared_vector],
            temperature=temperature,
            abstain_index=abstain_index,
            require_correct=self.require_correct,
            n_high=self.n_high,
            n_low=self.n_low,
            max_option_share=self.max_option_share,
        )
        if len(high) < 2 or len(low) < 2:
            raise ValueError("not enough high/low-margin trials to build vectors")
        print(f"[cm] high={len(high)} low={len(low)} trials", flush=True)
        selected_states = state_matrix[selected]
        vectors = build_confidence_vectors(
            selected_states[high],
            selected_states[low],
            residual_norm=np.linalg.norm(selected_states, axis=1),
            scale=self.vector_scale,
        )
        residual_norms = {
            layer: float(np.mean(np.linalg.norm(states, axis=1)))
            for layer, states in state_matrix.items()
        }
        conditions = self._conditions(backend, selected, vectors, residual_norms)

        existing = self._existing_keys()
        rows: List[Dict[str, Any]] = []
        out = None
        if self.output_path:
            path = Path(self.output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            out = open(path, "a" if self.resume else "w")

        try:
            for eval_idx, item in enumerate(prepared_eval, start=1):
                baseline = self._measure(backend, item, conditions[0], temperature)
                baseline["argmax_flip"] = 0
                baseline["delta_margin"] = 0.0
                baseline["delta_entropy"] = 0.0
                key = (baseline["sample_id"], baseline["condition"])
                if key not in existing:
                    rows.append(baseline)
                    if out:
                        out.write(json.dumps(baseline) + "\n")
                for condition in conditions[1:]:
                    key = (item["sample"].get("id", item["sample"].get("idx")), condition.name)
                    if key in existing:
                        continue
                    row = self._measure(backend, item, condition, temperature, baseline)
                    rows.append(row)
                    if out:
                        out.write(json.dumps(row) + "\n")
                if eval_idx % 10 == 0 or eval_idx == len(prepared_eval):
                    print(
                        f"[cm] eval {eval_idx}/{len(prepared_eval)} rows={len(rows)}",
                        flush=True,
                    )
        finally:
            if out:
                out.close()

        baseline_by_id = {row["sample_id"]: row for row in rows if row["condition"] == "baseline"}
        no_op_rows = [row for row in rows if row["condition"] == "no_op"]
        no_op_identical = bool(no_op_rows) and all(
            np.array_equal(
                np.asarray(row["option_logits"]),
                np.asarray(baseline_by_id[row["sample_id"]]["option_logits"]),
            )
            for row in no_op_rows
            if row["sample_id"] in baseline_by_id
        )
        selected_r2 = next(item.r2 for item in ranking if item.layer == int(selected))
        metrics = {
            "n_vector_samples": len(prepared_vector),
            "n_eval_samples": len(prepared_eval),
            "selected_confidence_layer": int(selected),
            "confidence_layer_r2": float(selected_r2),
            "best_readout_layer": int(ranking[0].layer),
            "best_readout_r2": float(ranking[0].r2),
            "layer_ranking": [
                {"layer": item.layer, "r2": None if np.isnan(item.r2) else float(item.r2)}
                for item in ranking
            ],
            "temperature": temperature,
            "confidence_vector_norm": float(np.linalg.norm(vectors.v_high)),
            "n_high": len(high),
            "n_low": len(low),
            "no_op_identical": bool(no_op_identical),
            "conditions": [condition.name for condition in conditions],
            "n_rows": len(rows),
        }
        return ExperimentResult(
            experiment_name=self.name,
            model_name=backend.model_name,
            prompt_strategy="mcq_answer_colon",
            metrics=metrics,
            metadata={
                "description": self.description,
                "output_path": self.output_path,
                "increaser": list(self.increaser) if self.include_neurons else None,
                "decreaser": list(self.decreaser) if self.include_neurons else None,
                "include_neurons": self.include_neurons,
                "use_chat_template": self.use_chat_template,
                "include_abstain": self.include_abstain,
            },
        )

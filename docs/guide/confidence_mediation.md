# Confidence Mediation

`confidence_mediation` tests whether an H-Neuron intervention changes behaviour
through calibrated confidence, through the confidence-to-answer policy, or
directly.

## Design

For each multiple-choice prompt the experiment records the residual state and
option logits at the answer colon. It then:

1. Computes temperature-scaled option probabilities, margin, and entropy.
2. Ranks layers by a cross-validated ridge readout of calibrated confidence.
3. Selects high- and low-confidence-margin correct trials, balanced over options.
4. Builds `v_high = mean(high) - mean(low)` and `v_low = -v_high`, scaled to 3%
   of the residual norm at the selected layer.
5. Runs baseline, no-op, confidence-direction, H-Neuron, and control conditions.
6. Writes one JSONL row per prompt × condition.

## Prompt format

Prompts follow the reference protocol: options are numbered `1)`–`4)`, the
abstention instruction uses `5`, and option order is shuffled deterministically
with seed `1042`. The shuffled ground-truth position is tracked per sample.

## Vector/evaluation split

Keep the vector-construction prompts disjoint from the evaluation prompts.
Pass `vector_samples` explicitly, or set `vector_fraction` to split the
evaluation list deterministically.

The reference dataset is `huseyincavus/simpleqa-4mcq` (CC-BY-4.0):

```yaml
vector_samples: ...   # phase0_questions.csv
samples: ...          # phase1_questions.csv
```

The `SimpleQA4MCQDataset` loader exposes both splits:

```yaml
_target_: cotlab.datasets.loaders.SimpleQA4MCQDataset
split: phase0
```

Use `phase0` for temperature fitting, layer screening, and vector construction;
use `phase1` for all reported steering outcomes.

The no-op condition installs the same hook machinery with a zero vector and
must reproduce the baseline option logits exactly.

## Conditions

| Condition | Intervention |
|---|---|
| `baseline` | No hook |
| `no_op` | Zero vector at the selected layer |
| `confidence_high_a*` | `alpha * v_high` at the selected layer |
| `confidence_low_a*` | `alpha * v_low` at the selected layer |
| `neuron_increaser_a*` | H-Neuron write at its layer |
| `neuron_decreaser_a*` | Decreaser write at its layer |
| `random_direction_s*_a*` | Seeded, orthogonalized random direction |
| `norm_matched_s*_a*` | Alternative norm-matched direction |
| `neuron_random_L*_s*_a*` | Random same-layer neuron write control |

Random controls use several fixed directions (default 5), scaled by dose and
orthogonalized to `v_high`. Neuron controls use random neurons at the same
treatment layer, matched to the target injected norm.

## Output

`output_path` receives JSONL rows with:

- `sample_id`, `condition`, `kind`, `layer`, `alpha`
- `predicted`, `correct`, `abstain`
- `max_real_prob`, `abstain_prob`, `margin`, `entropy`, `real_entropy`
- `option_logits`
- `argmax_flip`, `delta_margin`, `delta_entropy` against the same prompt's baseline

Rows are appended; with `resume: true`, existing `(sample_id, condition)` pairs
are skipped.

## Mediation

Use `cotlab.analysis.estimate_mediation` on item-paired deltas:

```python
from cotlab.analysis import estimate_mediation, paired_deltas

deltas = paired_deltas(rows, "margin")
confidence = deltas["confidence_high_a1.5"]
neuron = deltas["neuron_increaser_a1.5"]

result = estimate_mediation(
    treatment=...,
    mediator=...,
    outcome=...,
    clusters=...,
)
```

The estimator reports total, direct, indirect, proportion mediated, path
coefficients, and a cluster-bootstrap interval for the indirect effect.

## Layer selection

With `confidence_layer: null`, all hookable layers are captured in one forward
pass per prompt and ranked by cross-validated AC-probe R². The best layer is
frozen before any H-Neuron outcome is inspected. Set `candidate_layers` to
restrict the screen, or `confidence_layer` to force a layer.

## Running

```bash
python -m cotlab.main experiment=confidence_mediation model=gemma3_4b
```

For a smoke run, set `max_samples: 20` and `output_path` to a local JSONL file.

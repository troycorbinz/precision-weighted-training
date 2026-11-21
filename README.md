# Precision-Weighted Training for Language Models

**When Loss and Quality Diverge**

Standard language model training treats every token and every layer equally. This repository provides two composable training-time interventions, inspired by [Predictive Coding](https://en.wikipedia.org/wiki/Predictive_coding) theory from neuroscience, that reshape the learning signal to produce qualitatively better output, even when aggregate loss metrics show no difference.

**Read the full paper: [paper/precision-weighted-training.md](paper/precision-weighted-training.md)**

## Status (November 2026)

What has been learned since the April 2026 release. Full detail, references and the plan for a v1.1 of the paper are in [paper/CHANGES.md](paper/CHANGES.md).

- **The April results should be read more narrowly than the text implies.** Both Phase 3 runs trained under a Muon configuration later found to make hidden-matrix updates roughly 250 times smaller than intended, so both arms were far more under-trained than their token count suggests. The comparison was still controlled (same data, order, seed and architecture), and the preference result stands as a measurement of that regime. Separately, the layer gain as applied in Phase 3 (a gradient scale before the optimizer) is largely absorbed by Muon's orthogonalisation, so Phase 3's effect should be attributed to the token gain. The Section 6.4 layer-0 comparison is held as unresolved: from the committed code, the scaler matched no parameter under `torch.compile`, which both of those runs used.
- **First evidence on a correctly scaled optimizer.** The author's current production run (a 1.6B dense Qwen3-layout model, Muon with Moonlight scaling, 262K-token batches) runs both mechanisms. Through the first 2B tokens the token gain stays bounded: gains between about 0.6 and 3.0, standard deviation 0.37 to 0.39, neither clamp touched after step 60. No quality claim is made from this run; it has no baseline arm.
- **On this optimizer the layer gain is a learning-rate profile, not a redistribution.** Applied as per-layer learning-rate multipliers (the post-optimizer variant the paper listed as untested), layer 0 pins at the ceiling and the other 27 layers settle at 0.55 to 0.66: a global 0.6× rate on the body plus a boost on layer 0. Forward divergence mostly tracks residual-stream norm growth with depth rather than where learning is needed. The token gain alone is now the recommended starting point.
- **Theory, corrected.** The spread of the gains equals 1/std(per-token loss), so the mechanism is self-limiting. Under Muon or Adam it changes the direction of the step, never its size. Its blind spot is that it cannot separate hard-but-learnable tokens from irreducible ones; a per-vocabulary-item loss baseline is the proposed fix.
- **Related work added:** Rho-1 (NeurIPS 2024), MiLe loss (NAACL Findings 2024), RHO-LOSS (ICML 2022), loss truncation (ACL 2020) and importance sampling (ICML 2018), positioned in CHANGES.md.
- **Code:** `exclude_layers` now defaults to `[]` as the paper states; a `renormalize` option (default on) re-centres gains after the clamp, and turning it off reproduces the April runs; the layer scaler strips `torch.compile`'s `_orig_mod.` prefix and reports `layer_gain/params_scaled`.
- **Next:** a paired, seeded ablation (no gain / token gain / layer gain / both) with per-domain and rare-token loss as the metrics. The paper's v1.1 will be written after that result, not before.

## What This Does

### 1. Per-token precision-weighted gain (`src/gain_functions.py`)

Instead of treating every token's loss equally, the gain function scales each token's contribution based on how surprising it is relative to the batch:

```
gain_i = clamp(1 + scale * (loss_i - mean_loss) / variance, min, max)
```

- Tokens the model is uncertain about (high loss relative to batch mean) get **amplified** gradient
- Tokens it already predicts well get **attenuated** gradient
- The `1/variance` term is the **precision**: it self-regulates. Noisy batches (high variance) get conservative, near-uniform gain; consistent batches (low variance) get stronger redistribution
- **Mean-normalized by construction**: since `mean(loss_i - mean_loss) = 0`, the average gain is exactly 1.0. Total gradient magnitude is preserved; gain redistributes the learning signal, it does not amplify or suppress it. This property is critical; our experiments showed that gain functions where the mean drifts away from 1.0 cause training degeneration

### 2. Per-layer divergence gradient scaling (`src/layer_gain.py`)

After each forward pass, each transformer block's "divergence" is measured (how much it changed the representation: `||output - input|| / ||input||`). After backward, gradients are scaled by this divergence:

- **High-divergence layers** (actively revising representations) get amplified gradients
- **Low-divergence layers** (stable, not changing much) get attenuated gradients
- Like token gain, layer gain is **mean-normalized**: a layer with average divergence gets scale 1.0

Together: token gain reshapes **what** the model learns from; layer gain reshapes **where** in the network the learning lands.

## Key Results

In a controlled 1.2B-parameter comparison (3.9B tokens, both models trained on identical data in identical order):

| Metric | Baseline | Gain-trained |
|---|---|---|
| Smoothed val loss | 3.946 | 3.950 (**indistinguishable**, diff 0.004) |
| Blind A/B preference | 40.1% of decisive | **59.9% of decisive** (p = 2.80 × 10⁻⁸) |
| Compute overhead | — | **none** (identical wall-clock throughput) |

Across 1,181 judgments from a 42-judge blind panel (29 humans, including the author, plus 13 foundation-model judges spanning eleven vendors), the gain-trained model is preferred by humans (60.5% decisive) and foundation models (59.0% decisive) within 1.5 points of each other. Humans and foundation-model judges also agree on which prompts favor gain: 26 of 32 questions show the same human-majority and FM-majority direction (81.2%), and per-question gain rates correlate at Pearson r = 0.78 between the two judge types. The direction survives every sensitivity filter we apply (FMs only, humans only, exclude human speed-clickers, exclude tie-biased judges, exclude partial completions, exclude the author, exclude all of the above simultaneously); the strictest filter leaves 26 engaged judges and 832 judgments with **62.9% decisive gain preference at p = 2.5 × 10⁻¹⁰**. The preference is strongest on open-ended tasks (creative 71.3%, world knowledge 74.5%, instruction following 68.3%, conversational 64.1%) and narrowest on factual recall, the one category with a small baseline lean (46.2% decisive), consistent with the mechanism's theoretical prediction that precision weighting favors generalization over rote memorization.

**Full methodology, per-category breakdowns, and discussion in the [paper](paper/precision-weighted-training.md).**

> **Read with the status note above.** Both Phase 3 runs trained under a Muon scaling bug that left hidden-matrix updates far smaller than intended, and the layer gain as applied there is largely absorbed by the optimizer. The comparison is still controlled; its interpretation is narrower than the April text implies. Details in [paper/CHANGES.md](paper/CHANGES.md).

## Repository Structure

```
src/
  gain_functions.py             # Per-token gain functions (precision, linear, focal, sigmoid, uniform)
  layer_gain.py                 # Per-layer divergence gradient scaler
eval/
  ab_compare.py                 # Blind A/B comparison Flask webapp (see note below)
configs/
  eval_questions_1.2B.json      # 32 evaluation prompts across 7 categories
paper/
  precision-weighted-training.md   # Full paper source (markdown)
  precision-weighted-training.pdf  # Rendered PDF
  CHANGES.md                       # November 2026: corrections, new evidence, related work, v1.1 plan
  build_pdf.py                     # Pandoc-based renderer used to build the PDF
  data/                            # JSON metrics extracted from W&B (per-judge, per-step, per-layer)
    phase1_final_metrics.json      # Phase 1: 50M / 5K-step gain-function variant comparison
    phase2_final_metrics.json      # Phase 2: ablation study metrics
    phase3_run_summary.json        # Phase 3: 1.2B baseline vs gain-trained run summary
    phase3_loss_trajectories.json  # Step-by-step train/val loss for both 1.2B runs
    phase3_layer_divergence.json   # Per-layer divergence over training (used in Fig. 1)
    phase3_ab_preference.json      # Full per-judge A/B preference dataset (1,181 judgments)
  figures/                         # Paper figures + the scripts that generate them from data/
LICENSE                            # MIT
```

## Quick Start

### Installing

```bash
git clone https://github.com/troycorbinz/precision-weighted-training.git
cd precision-weighted-training
pip install torch  # PyTorch 2.0+ required
```

### Per-token precision-weighted gain (standalone)

Portable to most PyTorch transformer training loops with minimal changes. The per-token gain function requires only switching to `reduction='none'` and one multiply; the layer-gain scaler requires small architecture-specific edits (see porting checklist below).

**Per-token gain.** The only change is using `reduction='none'` to get per-token losses, then multiplying by the gain before taking the mean:

```python
import torch.nn.functional as F
from src.gain_functions import create_gain_function

# Configure: "precision" is the recommended variant (see paper Section 4.1)
config = {
    "training": {
        "gain_function": "precision",
        "gain_config": {"scale": 1.0}
    }
}
gain_fn = create_gain_function(config)

# In your training step, replace:
#   loss = F.cross_entropy(logits, targets)
# with:
per_token_loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)),  # (batch*seq, vocab)
    targets.view(-1),                   # (batch*seq,)
    reduction='none'                    # key change: get per-token losses
)
gain = gain_fn(per_token_loss, logits.view(-1, logits.size(-1)), targets.view(-1))
loss = (per_token_loss * gain).mean()

loss.backward()
optimizer.step()
```

The gain function is **detached** (no additional gradients flow through it) and works with any optimizer (Adam, AdamW, SGD, Muon, etc.).

### Per-layer divergence gradient scaling (standalone)

This requires two small additions to your code:

**Step 1: Record divergence during the forward pass.**

In your transformer model's forward method, initialize the divergence list before running the blocks, and record each block's divergence:

```python
class YourTransformerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(...) for _ in range(n_layers)])
        # ...

    def forward(self, x):
        # Reset divergence tracking at the start of each forward pass
        self._layer_divergences = []

        for block in self.blocks:
            x_in = x
            x = block(x)

            # Record how much this block changed the representation.
            # .item() moves the scalar to CPU; detach + no_grad ensure
            # this measurement doesn't affect the backward graph.
            if self.training:
                with torch.no_grad():
                    div = (x - x_in).norm() / (x_in.norm() + 1e-8)
                    self._layer_divergences.append(div.item())

        return x
```

**Step 2: Scale gradients after backward, before the optimizer step.**

```python
from src.layer_gain import LayerGainScaler

config = {
    "training": {
        "layer_gain": {
            "enabled": True,
            "strength": 0.5,       # 0 = no effect, 1.0 = full scaling
            "min_scale": 0.1,      # safety floor (no layer gets <10% gradient)
            "max_scale": 3.0,      # safety ceiling
            "exclude_layers": []  # all layers participate in the mean; see paper Section 6.4
        }
    }
}
layer_scaler = LayerGainScaler(config)

# In your training step:
loss.backward()
layer_scaler.scale_gradients(model)  # scale gradients in-place
optimizer.step()
```

**Important:** The scaler looks up parameters by name prefix `blocks.{i}.` to match them to layer indices. If your model uses a different attribute name (e.g. `model.layers`, `model.transformer.h`), you'll need to update the prefix in `scale_gradients()`. Search for `scale_map[f"blocks.{i}."]` in `layer_gain.py`.

### Using both together

The two mechanisms are independent and compose naturally. Token gain happens before backward; layer gain happens after. As of November 2026 the recommended starting point is the token gain alone; the status note above explains why the layer gain is being re-evaluated. Here is a complete training step with both:

```python
import torch
import torch.nn.functional as F
from src.gain_functions import create_gain_function
from src.layer_gain import LayerGainScaler

# --- Setup (once) ---
config = {
    "training": {
        "gain_function": "precision",
        "gain_config": {"scale": 1.0},
        "layer_gain": {
            "enabled": True,
            "strength": 0.5,
            "min_scale": 0.1,
            "max_scale": 3.0,
            "exclude_layers": []
        }
    }
}
gain_fn = create_gain_function(config)
layer_scaler = LayerGainScaler(config)

# --- Training step ---
optimizer.zero_grad()

# Forward pass (model records _layer_divergences internally, see Step 1 above)
logits = model(input_ids)

# Per-token gain-weighted loss
logits_flat = logits.view(-1, logits.size(-1))
targets_flat = targets.view(-1)
per_token_loss = F.cross_entropy(logits_flat, targets_flat, reduction='none')
gain = gain_fn(per_token_loss, logits_flat, targets_flat)
loss = (per_token_loss * gain).mean()

# Backward
loss.backward()

# Layer-gain gradient scaling (after backward, before optimizer)
layer_scaler.scale_gradients(model)

# Optional: gradient clipping, then step
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()

# Optional: log stats to W&B or similar
# gain_fn.stats()        -> {"gain/mean": ..., "gain/std": ..., ...}
# layer_scaler.stats()   -> {"layer_gain/div_mean": ..., "layer_gain/scale_mean": ..., ...}
```

### Config reference

```json
{
  "training": {
    "gain_function": "precision",
    "gain_config": {
      "scale": 1.0,
      "clamp_min": 0.1,
      "clamp_max": 5.0,
      "renormalize": true
    },
    "layer_gain": {
      "enabled": true,
      "strength": 0.5,
      "min_scale": 0.1,
      "max_scale": 3.0,
      "exclude_layers": []
    }
  }
}
```

Notes on defaults (November 2026):

- `renormalize` (default `true`) re-centres the clamped gains on mean 1.0 every batch. The clamps bind hard at initialisation, when every token's loss is nearly identical, and without this the mean gain was measured near 2 on a fresh model. Set it to `false` to reproduce the paper's April 2026 experiments exactly.
- `exclude_layers` defaults to `[]`, matching the paper. Earlier releases of the code defaulted to `[0]`. Layer 0 dominates the divergence mean, so including or excluding it changes every other layer's scale; see [paper/CHANGES.md](paper/CHANGES.md) Section 2 for what each choice does in practice.

**Available gain functions:**
| Name | Description | Mean-normalized? | Recommended? |
|---|---|---|---|
| `"precision"` | PC-inspired: `1 + (1/var) * (loss - mean)` | Yes (pre-clamp by construction; re-centred after the clamp with `renormalize`) | **Yes** |
| `"linear"` | `loss / mean(loss)`, clamped | Yes (by construction) | Viable alternative |
| `"focal"` | `(1 - p_correct)^gamma` (Lin et al. 2017) | No | No (causes degeneration) |
| `"sigmoid"` | S-curve centered on batch mean | No (drifts) | No (unstable) |
| `"none"` | Uniform gain = 1.0 (standard CE) | N/A | Baseline control |

## Porting Checklist

If you're integrating into an existing codebase, here is the complete list of changes:

**Per-token gain (minimal, architecture-independent):**
1. Switch your CE loss to `reduction='none'` to get per-token losses
2. Mask out padding / ignored tokens (the gain function handles this via `loss > 0`)
3. Multiply per-token loss by the detached gain weights before reducing to a scalar
4. Call `.mean()` on the result. Gain is mean-normalized, so total gradient magnitude is preserved

**Per-layer divergence scaling (requires architecture-specific edits):**

5. Initialize `model._layer_divergences = []` at the start of each forward pass
6. After each transformer block, record `(x_out - x_in).norm() / (x_in.norm() + 1e-8)` under `torch.no_grad()`
7. Call `layer_scaler.scale_gradients(model)` after `loss.backward()` and after AMP unscale (if using mixed precision), but before gradient clipping and `optimizer.step()`
8. Update the layer-name prefix in `layer_gain.py` if your blocks are not named `blocks.{i}.` (search for `scale_map[f"blocks.{i}."]`). A `torch.compile` wrapper's `_orig_mod.` prefix is handled for you. After the first step, check that `layer_scaler.stats()["layer_gain/params_scaled"]` is greater than 0; if it is 0 the prefixes do not match and nothing is being scaled, while the divergence statistics still log as if it were

Steps 1–4 are a ~5-line change in your loss function. Steps 5–8 require touching your model's forward method and training loop.

## A/B Evaluation Webapp

`eval/ab_compare.py` is the blind comparison webapp used in the paper. The **batch-serving mode** works standalone with Flask:

```bash
pip install flask
python eval/ab_compare.py --batch <path_to_batch_eval.json>
# Open http://localhost:8400
```

The interactive and batch-generation modes have model-loading imports specific to CLLM and won't run outside that environment. They are included as reference for the evaluation methodology.

### Judge flow

1. `/`: judge enters a display name (or pseudonym), then completes an optional 5-question demographic survey (LLM usage frequency, background, primary language, age band, prior participation in language-model studies). All questions are optional; each can be left blank. The judging rubric they see asks them to score four axes appropriate to early-training output: relevance, coherence, diversity, and human-likeness. Verbatim text is in the paper's Appendix B.1.
2. The webapp assigns a deterministic per-judge RNG (seeded from `judge_id`) that draws the `(a_gen_idx, b_gen_idx, left_is_a)` pairing for each question. This avoids the modular-collision failure where linear `(q*k + jid) % n_gens` schemes produce identical responses for judges whose IDs differ by a multiple of `n_gens`.
3. The judge is shown 32 blind pairs side-by-side and picks Left / Right / Tie.
4. Results are stored in `ab_results.json` and demographics in `ab_demographics.json` (local JSON files, not a database).

### Admin report (`/_report`)

A dashboard auto-refreshing every 30 seconds, covering:

- **Aggregate.** Total judgments, total judges, decisive (A+B) count, A/B/tie counts, B% of decisive, two-sided binomial p-value.
- **Sensitivity.** The headline B% re-computed under multiple filters:
  - **FMs only** and **Humans only**: splits the panel to check whether the signal lives in both populations or is carried by one. Directly addresses the "foundation-model judges share training priors" critique.
  - **Exclude human speed-clickers** (median vote interval <15s; FMs exempt as fast-by-nature): removes inattentive humans.
  - **Exclude tie-biased judges** (>80% ties): removes judges who couldn't or wouldn't discriminate.
  - **Exclude partial completions** (n<32): removes judges who didn't complete, whose prompt coverage is skewed toward early questions.
  - **Exclude Author**: removes the author's own judgments to confirm the headline holds on a fully external panel.
  - **Exclude all of the above**: the strictest filter.
- **Per-judge.** One row per judge: type classification (FM/Human based on a name-marker tuple), vote counts, tie rate, B% of decisive, median seconds between votes, first/last vote timestamps. Orange highlights flag tie rate >80% or median speed <15s.
- **Demographics.** Counts for each of the 5 survey fields.
- **Per-question coverage.** 32 rows (one per prompt) showing total votes, A/B/tie breakdown, B% of decisive, and a prompt snippet. Any question below the max vote count is highlighted to surface coverage gaps.
- **Per-answer coverage.** `n_questions × n_models × n_generations` rows showing how often each specific generation was drawn into a pairing and how often it won or tied. Lets you verify that the per-judge RNG is producing adequate spread across generations and surface any generation that was never shown.
- **Recent activity.** Last 15 votes with judge, question #, and result.

### Interpreting the sensitivity rows

If the headline direction survives all filters with comparable effect magnitude, the result is not explained by low-quality judges, partial coverage, or population-specific bias. A headline that matches the signed direction of the strictest filter is a stronger claim than either row alone.

## Requirements

- Python 3.10+
- PyTorch 2.0+

No other dependencies for the core method (`src/`). The A/B evaluation webapp additionally requires Flask.

## Citation

If you use this work, please cite:

```
Corbin, T. (2026). Precision-Weighted Training for Language Models: When Loss
and Quality Diverge. Working paper. https://github.com/troycorbinz/precision-weighted-training
```

## License

MIT License. See [LICENSE](LICENSE) for details.

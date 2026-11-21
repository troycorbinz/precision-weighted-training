# Changes and status since the April 2026 release

*November 2026.* This note records what has been learned about the method since the paper and code were published, what it changes about how the April results should be read, and what will go into a v1.1 of the paper. The v1.1 itself is deliberately deferred until the ablation in Section 5 has been run: the one result that would change the paper's standing is a measurement, not more argument.

Sections 1 and 2 are corrections and new evidence. Section 3 is theory that was missing from the paper. Section 4 lists the related work the paper should have cited. Section 5 is the plan. Section 6 summarises the code changes shipped with this note.

## 1. How to read the April 2026 results

### 1.1 Phase 3 ran under a Muon scaling bug

Both Phase 3 arms (the baseline, `cllm-v1.5-025`, and the gain run, `cllm-v1.5-026`) used Muon in a configuration that rescaled each orthogonalised update to the norm of the raw gradient at a fixed, small rate outside the learning-rate schedule. A training-loop audit in November 2026 found this made hidden-matrix updates roughly 250 times smaller than Muon intends, and gave the matrix group no warmup or decay. The embeddings, norms and MoE routers, on AdamW, trained normally.

Two consequences for the paper:

- The comparison remains controlled. Identical data in identical order, identical seed, identical architecture, one configuration difference. The preference result (59.9% of decisive blind comparisons, p = 2.8 × 10⁻⁸) stands as a measurement.
- Both models were far more under-trained than "16.4% of Chinchilla-optimal" suggests. The author's current run (Section 2), a 1.6B dense model with corrected Muon scaling, reaches a macro-mean validation loss of 2.59 after 1.9B tokens; the Phase 3 pair sat near 3.9 after 3.9B tokens. The validation sets differ, so the numbers are not directly comparable, but the gap is far larger than validation-set differences explain. Whether the preference advantage transfers to a properly optimised model is untested.

### 1.2 The layer gain, as applied in Phase 3, is mostly absorbed by the optimizer

Section 4.2's paragraph on adaptive optimizers already notes that AdamW and Muon are approximately scale-invariant per parameter, and argues that the part of a pre-optimizer layer scale which survives is its temporal derivative relative to Adam's roughly 1000-step second-moment average. That estimate is right for the AdamW group and too generous for Muon. Newton–Schulz orthogonalisation of the momentum buffer is exactly scale-invariant per matrix, and the momentum window is about twenty steps, so a per-block scalar applied before the optimizer survives only through the mixing of differently scaled gradients inside that window. Every hidden matrix is in the Muon group. In Phase 3 the layer gain therefore acted mainly on each block's norm weights, through AdamW.

Consequences:

- Phase 3's effect, whatever its size, should be attributed to the token gain.
- Section 6.3's layer-specialisation findings should be read as observations of forward divergence over training, which are real and interesting, not as effects of the gradient scaling.

### 1.3 Section 6.4 is an open question

The two runs compared in Section 6.4 (`cllm-v1.5-028` with layer 0 excluded, `cllm-v1.5-029` with layer 0 included) were trained with `torch.compile` enabled. In the released code, a compiled model reports every parameter name with an `_orig_mod.` prefix, which the scaler's `blocks.{i}.` matching did not strip. From the committed code, then, the scaler scaled no parameter in either run while still logging divergence and scale statistics, and the configuration difference between the runs could not have caused the entropy gap reported there.

The author's recollection is that those runs may have carried local changes not captured in the commits, so the comparison is held as **unresolved** rather than withdrawn. It will be replaced by the deliberate ablation in Section 5. The sentence in Section 4.2 that cites Section 6.4 as evidence against strong cancellation is affected in the same way.

### 1.4 Code and paper mismatches, now fixed

- `src/layer_gain.py` defaulted `exclude_layers` to `[0]`, while Section 6.4 and the README's configuration example state the public default is `[]`. The code now defaults to `[]`.
- The token gain's mean-normalisation held only before the clamp. On a freshly initialised model every token's loss is nearly identical, the batch variance is tiny, most gains hit a bound, and a mean gain of about 2 was measured. A `renormalize` option (default on) now re-centres the clamped gains on 1.0; set it off to reproduce the April runs exactly.
- The layer scaler now strips the `_orig_mod.` prefix and reports `layer_gain/params_scaled`, the number of parameter tensors it touched. A zero there means the scaler is a no-op for your model.

## 2. New evidence: run 031 (November 2026)

The author's production run `cllm-v1.5-031` is the first time both mechanisms have run on a correctly scaled optimizer. It has no baseline arm, so it supports claims about the mechanisms' *behaviour*, not about output quality.

**Setup.** Dense Qwen3-layout transformer, 28 layers × 2048, 16 query and 8 key-value heads, SwiGLU 6144, 100K-token vocabulary, about 1.6B parameters. Muon with Moonlight scaling (update RMS 0.2·√max(m, n), one scheduler-driven learning rate for both groups) plus AdamW for embeddings and norms; warmup-stable-decay schedule peaking at 6e-4; 262,144 tokens per step; z-loss 1e-4; no label smoothing. Shuffled mix dominated by FineWeb-Edu, with web text, FineMath, Wikipedia, Reddit conversations, books and a small share of synthetic assistant data. The token gain is the precision variant with `scale` 1.0 and `renormalize` on; the layer gain uses `strength` 0.5, clamps 0.1 to 3.0, all layers in the mean.

**Token gain, steps 20 to 7,540 (about 2B tokens):**

- gain mean exactly 1.0 (renormalised); gain standard deviation 0.37 to 0.39, drifting by about +0.001 per thousand steps over the last three thousand
- gain minimum about 0.59, gain maximum 2.8 to 3.0, against clamps of 0.1 and 5.0
- the upper clamp was never reached after step 20 (0 of 377 logged rows at or above 4.99); the lower clamp was last touched at step 60
- per-token loss standard deviation 2.72 to 2.63 over the same window, 90th percentile 7.0 to 6.6, both falling slowly
- z-loss fell from 83 to 48; gradient norm stayed between about 0.55 and 0.85; all eight validation domains improved monotonically

The picture is a mechanism that tightens as the model improves rather than spreading out, consistent with the identity in Section 3.1.

**Layer gain, in learning-rate mode.** Because Muon and Adam both normalise update size, a gradient scale would cancel, so this run applies the per-layer scales as learning-rate multipliers for the step. This is the post-optimizer variant the paper's limitations section listed as untested; it is stronger than the Phase 3 implementation, not a replication of it. What it does in practice:

- layer 0's divergence rose from 5 at step 20 to about 42 by step 3,500 and then plateaued; its scale has sat at the 3.0 ceiling since step 20
- the mean divergence (1.8) is dominated by layer 0, so layers 1 to 27 settle at scales of 0.55 to 0.66, varying by about ten percent among themselves, from about step 2,000 onward
- the divergence profile falls smoothly from layer 1 to layer 25 and rises again over the last two layers

So on this optimizer the layer gain is a learning-rate profile, not a redistribution: a global factor of about 0.6 on the body of the network plus a boost on layer 0. The run is stable under it, but it is not doing what the paper describes, and the token gain alone is now the recommended starting point.

## 3. Theory notes

### 3.1 The spread of the gains is the inverse of the spread of the losses

With gain = 1 + s·(ℓ − ℓ̄)/Var(ℓ), the standard deviation of the gains across a batch is s·std(ℓ)/Var(ℓ) = s/std(ℓ). A wider loss distribution gives a narrower gain distribution. The observed values match: per-token loss standard deviation 2.6 to 2.7 and gain standard deviation 0.37 to 0.39 with s = 1.

Implications:

- The clamps bind only when std(ℓ) is small, which is the initialisation regime (every token equally wrong) rather than the trained one. Language models keep a per-token loss spread of roughly 2.5 to 3 nats throughout training because of irreducible tokens, so the gains cannot fan out late in a run.
- As the mean loss falls, the gain on an easy token, 1 − s·ℓ̄/Var(ℓ), rises toward 1. The whole distribution compresses toward 1 with training.
- The gain is computed on centred loss and so cannot tell how good the model is. It does the same job at a loss of 11 and a loss of 2; it neither converges nor diverges on its own.

### 3.2 What the gain changes, and what it cannot

- Under Muon and Adam the gain changes only the *direction* of the step, never its size. The update magnitude is fixed by the optimizer's normalisation. There is no positive feedback into step size, so divergence from the gain is impossible by construction.
- The gain never flips the sign of a token's gradient. A single observation of a token always raises that token's probability; the push *down* on an over-predicted token comes from the competing outcomes that occur in the same context. The gain sets how loud each side is: loud when far from the data, quiet when near. That is a proportional controller on a spring supplied by cross-entropy and the data's own variability.
- Cross-entropy already self-limits on easy tokens: the gradient scales with the gap between predicted and actual probability and vanishes as the model gets a token right. So the gain's down-weighting half is nearly a no-op, and its real effect lives in the up-weighting half.
- Weight is not exposure. A rare token weighted three times is one context pushed three times harder, closer to a per-token learning-rate boost than to seeing the token in more contexts. AdamW already gives rare embedding rows full-size steps whenever they receive a gradient, so the non-redundant effect of the gain is on the shared hidden matrices, where it changes which contexts shape the features.
- "Overtraining common tokens" is not a hazard the gain protects against. In single-pass training there is nothing to protect against, and repeated data is tolerable for several epochs (Muennighoff et al., 2023). Chinchilla's 20 tokens per parameter is a compute-optimal allocation, not a ceiling; training small models far beyond it is standard practice.

### 3.3 Feedback signs: thermostat versus amplifier

The token gain is negative feedback. A token class whose loss sits above the batch mean gets extra weight, gets learned, drops toward the mean, and loses its weight. The layer gain is positive feedback. A block with high divergence gets a higher rate, changes more, usually grows its contribution to the residual stream, and raises its own divergence, bounded only by the clamp and by weight decay. Layer 0 in run 031 shows that loop running and saturating. The decay phase removes its fuel, so it cannot run away, but it is not an allocation mechanism.

### 3.4 The blind spot and the proposed fix

Batch-relative surprise has two sources the gain cannot separate: tokens that are hard but learnable, and tokens that are irreducible (a serial number, which of two valid synonyms a writer chose). The first kind is the point of the method. The second kind is noise, and the gain amplifies it for the whole run because its loss never falls. Whether the tilt is net positive depends on the ratio of the two in the corpus; FineWeb-Edu, Wikipedia and FineMath are rich in the learnable kind, Reddit and general web less so.

The published fixes use a reference model (Rho-1) or a holdout model (RHO-LOSS) to subtract an estimate of each token's or example's irreducible loss. A reference-free version is a running baseline of loss per vocabulary item, updated with an exponential moving average, with the gain computed on the token's loss minus its own baseline rather than minus the batch mean. That separates "this name is hard in this context" from "this token is always hard" at the cost of one table the size of the vocabulary. It is the natural next version of the method and the one the ablation in Section 5 should include.

### 3.5 Forward divergence is mostly residual-stream geometry

In a pre-norm transformer the residual stream grows with depth because every block adds to it. The divergence ratio ‖x_out − x_in‖ / ‖x_in‖ therefore falls with depth for a fixed-size contribution, and is extreme at layer 0, whose input is the raw embedding. The profile in run 031 (42 at layer 0, 0.5 at layer 1, 0.16 by layer 23, 0.57 at layer 27) is that shape, plus the usual bump where the last layers shape the logits. A block can move the stream a lot without that movement being useful. A per-layer learning-rate policy wants a measure of learning signal, not of forward change; the ratio of gradient norm to parameter norm is one candidate, and Muon's own per-layer update equalisation is the stronger prior (compare the depth-μP line of work, which prescribes bounded per-layer function change regardless of each layer's current scale). If the layer gain is kept, excluding layer 0 from the mean and normalising by the median would at least make it do what Section 4.2 says.

## 4. Related work the paper should cite

The paper's token-weighting thread cites focal loss (Lin et al., 2017) and Helm et al. (2025). The following are closer relatives and should be positioned explicitly.

- **Rho-1 / selective language modeling** (Lin et al., NeurIPS 2024). Trains a reference model on curated data, scores every token by excess loss over the reference, and trains only on the top fraction; weights are 0 or 1. In continued pretraining of 1B and 7B models on 15B math tokens it reports over 16 points average few-shot gain on GSM8K and MATH and reaches baseline accuracy up to ten times faster. The gains come from the reference model performing the learnable-versus-irreducible split. Our method is the reference-free, soft, mean-normalised relative.
- **MiLe loss** (Su et al., NAACL Findings 2024). Weights each token by the entropy of the model's predicted distribution raised to a power, so the weight depends on the model's uncertainty rather than on the realised surprise. Trained from scratch at 468M, 1.2B and 6.7B on the Pile with modest, consistent benchmark gains over cross-entropy and focal loss. No reference model, and no mean constraint that we are aware of.
- **RHO-LOSS** (Mindermann et al., ICML 2022). Example-level selection by reducible holdout loss, the training loss minus the loss of a small model trained on held-out data. The same idea as Rho-1 one level up.
- **Loss truncation** (Kang and Hashimoto, ACL 2020). Drops the highest-loss examples on the theory that high loss is noise. The mirror image of our bet; both directions have published wins, which says the right sign depends on the corpus.
- **Importance sampling for SGD** (Katharopoulos and Fleuret, ICML 2018). Samples by an upper bound on the gradient norm but corrects by the sampling probability, leaving the objective unchanged and reducing variance. Our gain is a biased reweighting that changes the objective on purpose; the distinction belongs in the paper.
- **DoReMi** (Xie et al., 2023). Domain-level reweighting from excess loss over a reference model, with group distributionally robust optimisation. A cousin at the domain rather than token level.

What distinguishes our method from all of the above, and should be stated as the contribution: weights constrained to mean 1 so the step scale is untouched; a strength that adapts to the batch's loss variance and is therefore self-limiting (Section 3.1); no second model; and, with this note, a logged weight distribution through two billion tokens on a working optimizer, which none of the papers above report for their methods.

## 5. Plan for v1.1

1. **Paired, seeded ablation.** Four arms with identical data order and seed: no gain; token gain only; layer gain only; both. Either a few thousand steps at the 1.6B shape during a pause in production, or a smaller model (a few hundred million parameters) with the same recipe for a full short run. A fifth arm with the per-vocabulary baseline of Section 3.4 if budget allows.
2. **Metrics that can see the effect.** Mean loss is not expected to move, so measure per-domain validation loss, loss bucketed by token frequency (rare tokens are where the mechanism acts), and bits per byte against public intermediate checkpoints on the same held-out text. Blind A/B only if the loss-level metrics move.
3. **Paper v1.1** after that result: Sections 1 to 4 of this note folded in, Section 6.4 resolved or withdrawn on evidence, and the headline reframed around whatever the ablation shows.

## 6. Code changes shipped with this note

- `src/layer_gain.py`: `exclude_layers` defaults to `[]`; `torch.compile`'s `_orig_mod.` prefix is stripped before name matching; `layer_gain/params_scaled` is reported.
- `src/gain_functions.py`: `renormalize` option on the precision gain, default on; set `"renormalize": false` to reproduce the April experiments. The clamp applies before re-centring, so when the clamp has pulled the batch mean below 1.0 the re-centred gains can exceed `clamp_max` by the same factor; this only happens in the initialisation regime.

## References added

- Kang, D., and Hashimoto, T. (2020). Improved Natural Language Generation via Loss Truncation. ACL 2020.
- Katharopoulos, A., and Fleuret, F. (2018). Not All Samples Are Created Equal: Deep Learning with Importance Sampling. ICML 2018.
- Lin, Z., et al. (2024). Rho-1: Not All Tokens Are What You Need. NeurIPS 2024. arXiv:2404.07965.
- Liu, J., et al. (2025). Muon is Scalable for LLM Training (the Moonlight scaling used in run 031).
- Mindermann, S., et al. (2022). Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt. ICML 2022.
- Muennighoff, N., et al. (2023). Scaling Data-Constrained Language Models. NeurIPS 2023.
- Su, Z., et al. (2024). MiLe Loss: a New Loss for Mitigating the Bias of Learning Difficulties in Generative Language Models. Findings of NAACL 2024. arXiv:2310.19531.
- Xie, S. M., et al. (2023). DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining. NeurIPS 2023.
- Yang, G., et al. (2023). Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks; and Bordelon, B., et al. (2023). Depthwise Hyperparameter Transfer in Residual Networks (the depth-μP line referenced in Section 3.5).

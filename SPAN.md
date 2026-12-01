# Span

**Adaptive Computational Resolution for Language Model Pretraining**

> Can a transformer learn more effectively under a fixed computational budget by selectively preserving token-level resolution in information-sensitive spans and superposing tokens elsewhere?

This document specifies a proposed research implementation. It does not report completed experiments or established performance improvements.

## 1. Research problem

A decoder-only transformer normally executes its entire network for every input token and learns to predict the next token. Every sequence position therefore receives approximately the same dense feed-forward computation, even though language contains regions with very different predictability, redundancy, and sensitivity to token order.

Token Superposition Training (TST) demonstrates a useful alternative: temporarily group contiguous tokens, average their embeddings, predict the next group with a bag-level cross-entropy objective, and recover ordinary autoregressive modeling by training with singleton tokens. The deployed architecture remains unchanged [1].

Span extends this setting by making the grouping boundaries **content-dependent under an explicit computational budget**. Rather than increasing model capacity or changing the tokenizer, it redistributes the number of transformer positions allocated to different parts of the same training text.

The central question is not whether shorter sequences are cheaper to process. That is already established. It is whether **where we spend those positions matters**, after controlling for the amount of text processed, the number of positions, the training objective, and computational cost.

### Research hypotheses

- **H1 — Small-scale headroom:** Fixed-size superposition can improve the validation-loss/compute frontier relative to conventional pretraining at the chosen model scale. This is an empirical prerequisite for claiming a training-efficiency benefit, not an assumed outcome.
- **H2 — Allocation:** Information-aware boundaries yield lower ordinary next-token validation loss than fixed and randomized boundaries at matched source-token exposure and transformer positions.
- **H3 — Ordering:** Preserving finer resolution around order-sensitive content reduces degradation on syntax, arithmetic, and code-like sequences relative to equal-budget random grouping. Predictability is a candidate proxy for ordering sensitivity, not a definition of it.
- **H4 — Recovery:** The advantage, if present, persists after all methods return to ordinary next-token training. An improvement in bag prediction alone is insufficient.
- **H5 — Net efficiency:** The quality advantage survives accounting for boundary scoring, packing, padding, output projection, and recovery computation.

## 2. Related research

| Work | Relevant contribution | Relationship to Span |
|---|---|---|
| [Efficient Pre-Training with Token Superposition](https://arxiv.org/abs/2605.06546), Peng, Gigant & Quesnelle (2026) [1] | Pretraining with averaged contiguous token groups and a next-group objective, followed by standard autoregressive recovery. | Direct baseline. Span changes the allocation of group boundaries, not the underlying model or the fundamental bag objective. |
| [Efficient Transformers with Dynamic Token Pooling](https://aclanthology.org/2023.acl-long.353/), Nawrot et al. (ACL 2023) [2] | Learns variable-length token groupings within a transformer architecture, including entropy-based boundary prediction. | Very close conceptual precedent for adaptive grouping. Span instead tests temporary input superposition during pretraining, without requiring dynamic pooling in the final model. |
| [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871), Pagnoni et al. (ACL 2025) [3] | Groups bytes dynamically using predictive entropy, with local encoder/decoder modules and a global transformer operating on patches. | Motivates allocating computation by uncertainty. Span retains a fixed subword tokenizer and an ordinary decoder-only inference architecture. |
| [Better & Faster Large Language Models via Multi-token Prediction](https://proceedings.mlr.press/v235/gloeckle24a.html), Gloeckle et al. (ICML 2024) [4] | Adds supervision over multiple future tokens, using position-specific predictions. | Related training objective, but ordered multi-token prediction differs from predicting an unordered empirical token distribution. |
| [Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models](https://arxiv.org/abs/2605.09630) (2026) [5] | Uses selective scratchpad computation to improve predictions within byte-level patches. | Related adaptive compute allocation; Span does not introduce inference-time scratchpads or a hierarchical byte architecture. |
| [Patch where the text is new: a compression view of where byte-level models should spend compute](https://arxiv.org/abs/2610.22100) (2026) [6] | Investigates novelty/compression-inspired patch boundaries for byte models. | Motivates a repetition-based scoring control in addition to entropy. |

The combination of adaptive grouping and language modeling is **not itself novel**. The proposed contribution is the controlled study of information-aware resolution allocation in a temporary token-superposition pretraining objective, with exact position budgets, ordinary autoregressive recovery, and no inference-time architecture change. A broader literature audit is necessary before making a priority or novelty claim.

The TST paper reports experiments at 270M and 600M parameters, with further validation at larger scales. Its reported acceleration is not a prediction of Span's performance at 30–50M parameters. Use the paper and its [research explanation](https://nousresearch.net/token-superposition/) to reproduce the baseline as faithfully as possible; document differences in architecture, data, optimizer, and budget.

## 3. Model architecture

Implement a decoder-only transformer in PyTorch. Train the main models from random initialization; a small, separately fitted boundary scorer is allowed but must be held fixed across relevant comparisons. Do not initialize the primary transformer from pretrained weights.

| Component | Default |
|---|---|
| Vocabulary | 16,384-token byte-level BPE, trained on training text only |
| Transformer blocks | 8 |
| Residual width | 512 |
| Attention | 8 heads, head dimension 64 |
| MLP | SwiGLU, intermediate dimension 1,536 |
| Normalization | Pre-RMSNorm |
| Positional encoding | RoPE |
| Embeddings | Tied input/output weights |
| Context capacity | 1,024 original token positions, plus BOS where needed |
| Dropout | 0 by default |
| Bias | None in transformer linear projections |
| Precision | BF16 where supported; FP32 loss reductions |
| Attention implementation | PyTorch scaled dot-product attention, with supported fused kernels |
| Optimizer | AdamW |

With dense multi-head attention, the nominal parameter count is approximately 35.7M: 8.39M tied embeddings, 8 × (1.05M attention + 2.36M MLP), and a small number of normalization parameters. Print and verify the actual count programmatically.

All experimental arms use identical model dimensions, parameter initialization within seed, vocabulary, and inference architecture. Use no additional pooling network, extra inference-time decoder, permanent learned grouping module, or custom CUDA kernels in the primary method.

### Transformer API

```python
class Transformer(nn.Module):
    def forward(self, *, input_ids=None, inputs_embeds=None,
                position_ids=None, attention_mask=None):
        """Return logits [batch, positions, vocab].
        Exactly one of input_ids or inputs_embeds must be supplied.
        """
```

The grouped objective calls the model through `inputs_embeds`; ordinary training and inference call it through `input_ids`. Both paths use the same embedding matrix and backbone. The singleton embedding path must reproduce ordinary token inputs to numerical tolerance.

## 4. Token superposition objective

### 4.1 Ordinary next-token prediction

For a token sequence $x_1,\ldots,x_T$, the standard objective is

$$
\mathcal L_{\mathrm{NTP}} = -\frac{1}{T}\sum_{t=1}^{T}
\log p_\theta(x_t\mid x_{<t}).
$$

Use a beginning-of-sequence token (BOS) to predict the first content token. Never predict across unrelated documents.

### 4.2 Variable-size contiguous groups

Partition the same source tokens into $K$ nonempty contiguous groups $G_1,\ldots,G_K$ with lengths $s_j=|G_j|$:

$$
\sum_{j=1}^{K}s_j=T,\qquad 1\leq s_j\leq S_{\max}.
$$

The source-token compression ratio is $\rho=T/K$. For example, a block of 1,024 tokens with $K=256$ has an average group size of four. Group sizes may differ within that block. They do not change the original token sequence or vocabulary.

For embedding matrix $E$, compute each pooled input as

$$
e_j=\frac{1}{s_j}\sum_{x\in G_j}E[x].
$$

The mean is permutation invariant inside a group; local ordering information is intentionally discarded at this representation level. Position encoding and inter-group attention still preserve group order. Do not claim that averaging retains complete token order.

Example:

```text
Source tokens:     [The, result, of, 12, +, 7, is, 19]
Fixed groups:      [The result] [of 12] [+ 7] [is 19]
Adaptive groups:   [The result of] [12 +] [7] [is 19]
```

Both grouped examples have four transformer positions. Boundaries shown are illustrative, not measured decisions from the algorithm.

### 4.3 Predict the next group, not the input group

Let $G_0$ be a singleton BOS. Use `[BOS, G1, ..., G(K-1)]` as the model's inputs and `[G1, ..., GK]` as targets. Thus the distribution for $G_j$ is computed only from earlier groups.

Define the empirical token distribution of the target group:

$$
q_j(v)=\frac{1}{s_j}\sum_{x\in G_j}\mathbf 1[x=v].
$$

Repeated tokens contribute repeated mass. The target is not a set of unique tokens and is not a multi-label sigmoid objective.

At position $j$, a single ordinary vocabulary projection produces logits $z_j$, with $p_j=\operatorname{softmax}(z_j)$. The group cross-entropy is

$$
\ell_j=-\sum_{v=1}^{V}q_j(v)\log p_j(v)
       =-\frac{1}{s_j}\sum_{x\in G_j}\log p_j(x).
$$

Use **source-token-weighted** normalization as the primary variable-group loss:

$$
\mathcal L_{\mathrm{Span}}=\frac{\sum_j s_j\ell_j}{\sum_j s_j}
=-\frac{1}{T}\sum_j\sum_{x\in G_j}\log p_j(x).
$$

This ensures a target token has the same direct coefficient regardless of group size. It is equivalent to group averaging when all groups have equal length. Compare against an equal-group weighting ablation, $K^{-1}\sum_j\ell_j$, which deliberately weights tokens in smaller groups more heavily. For batches or accumulated microbatches, sum numerators and valid-token counts before dividing; do not equally average variable-size microbatch means.

The gradient for an individual group loss is $p_j-q_j$. The token-weighted batch loss scales it by $s_j/T$. No dense target vectors or additional output heads are needed.

**Critical interpretation:** This is cross-entropy against an unordered empirical distribution, not the likelihood of an ordered token sequence. Grouped-training losses and ordinary autoregressive perplexities are not directly comparable. All claims about language-model quality use singleton next-token evaluation.

### 4.4 Sparse implementation

```python
def group_loss(logits, target_ids, target_mask):
    # logits:      [B, K, V]
    # target_ids:  [B, K, Smax], padded with a valid safe ID
    # target_mask: [B, K, Smax], False for padding
    z = logits.float()
    log_z = torch.logsumexp(z, dim=-1, keepdim=True)
    selected = z.gather(-1, target_ids)
    nll = (log_z - selected).masked_fill(~target_mask, 0.0)
    return nll.sum(), target_mask.sum()
```

Use chunked FP32 reductions or a verified memory-efficient implementation if full FP32 logits exceed memory. Do not materialize `[B,K,Smax,V]` tensors. Repeated target IDs must be counted separately. If using DDP, normalize by global target-token count and account for DDP's gradient averaging.

Pooling can use padded group IDs and a masked mean or a segmented reduction. The input and target arrays are shifted at the **group** level, not independently shifted by one raw token. Validate all shapes and masks.

## 5. Adaptive resolution allocation

### 5.1 Primary design

The group budget $K$ and maximum size $S_{\max}$ are supplied independently of text content. The grouping policy decides only where to place the $K-1$ internal boundaries. Use a fixed source block length and the same $K$ in the adaptive, fixed, and random comparisons so the underlying source and latent sequence dimensions match exactly.

The scoring policy is frozen and deliberately inexpensive. Avoid starting with a learned end-to-end router, reinforcement learning, or Gumbel-softmax; these would introduce unnecessary confounders and training overhead.

### 5.2 Causal difficulty features

Fit a smoothed subword n-gram language model on the training corpus only. A practical implementation uses unigram and truncated/context-count bigram or trigram distributions, interpolated with a lower-order distribution. For a prefix $x_{<t}$, define the scoring distribution $r_t(v)$.

Predictive entropy:

$$
H_t=-\sum_v r_t(v)\log r_t(v).
$$

Lagged observed surprise:

$$
S_{t-1}=-\log r_{t-1}(x_{t-1}).
$$

A prefix-derived structural signal $R_t$ may indicate proximity to a newline, delimiter, or other transition already observed in the prefix. A repetition signal $N_t$ may measure how unusual the recent observed token context is under a bounded-history repetition or n-gram index.

Primary boundary score:

$$
a_t=\widehat H_t,
$$

where the hat indicates a frozen normalization calibrated on training data. Additional variants use

$$
a_t=\lambda_H\widehat H_t+\lambda_S\widehat S_{t-1}
    +\lambda_R\widehat R_t+\lambda_N\widehat N_t.
$$

Start with entropy alone, and evaluate individual signals before combining them. Any weights and thresholds are selected on development data, never on the final test. Entropy and surprise are not interchangeable: entropy is expected uncertainty before observing the token; surprise depends on the observed token. Only lagged surprise is admissible for the causal boundary decision.

For a large vocabulary, do not compute a full dense probability distribution for every token. Precompute entropy for frequently observed contexts or derive it from sparse seen-successor counts and the smoothed backoff distribution. Include the full cost of fitting and applying the scorer.

A lightweight neural scorer may be tested as a secondary variant only if the added cost is reported. Its model weights, training data, and cached predictions must be separated from the primary transformer experiments.

### 5.3 Exact-budget causal partitioning

Before consuming token $x_t$, choose whether to append it to the current group or start a new one. Scores use only $x_{<t}$, the public block length, and previously chosen boundaries. Favor a boundary before high-uncertainty tokens and after previously identified difficult positions. This is a heuristic to encourage short groups around difficult spans, not a guarantee that every high-entropy token becomes a singleton.

Let $b$ be the number of groups already started, $s$ the current group length, and $r$ the number of source tokens remaining **after** a candidate action. Given updated state $(b',s')$, the number of required future groups is $g=K-b'$. The action is feasible if

$$
0\leq g,\quad 1\leq s'\leq S_{\max},\quad
 g\leq r\leq (S_{\max}-s')+gS_{\max}.
$$

The lower bound ensures there are enough tokens to start every remaining group; the upper bound ensures the remaining groups have enough capacity. Starting a new group is permitted only if $b<K$. Appending is permitted only if $s<S_{\max}$.

```python
def partition_causal(tokens, scores, K, max_size, threshold):
    """scores[t] must depend only on tokens[:t].
    tokens excludes BOS; each returned pair is a half-open interval.
    """
    T = len(tokens)
    assert 1 <= K <= T <= K * max_size
    starts = [0]
    b, s = 1, 1  # first token is already consumed

    def feasible(b_new, s_new, remaining):
        g = K - b_new
        return (0 <= g and 1 <= s_new <= max_size
                and g <= remaining <= max_size - s_new + g * max_size)

    for t in range(1, T):
        remaining = T - t - 1
        can_append = feasible(b, s + 1, remaining)
        can_split = feasible(b + 1, 1, remaining)
        assert can_append or can_split
        # A high score on the next token or the prior token favors a boundary.
        prefer_split = max(scores[t], scores[t - 1]) >= threshold
        if can_split and (prefer_split or not can_append):
            starts.append(t)
            b, s = b + 1, 1
        else:
            s += 1
    assert len(starts) == K
    ends = starts[1:] + [T]
    return list(zip(starts, ends))
```

Calibrate the threshold so the policy naturally uses approximately the desired boundary density before feasibility enforcement. Track forced actions and their concentration near the end of blocks. As an ablation, adjust the threshold causally according to the remaining budget and remaining length; do not use future scores to choose the threshold for an individual block.

This primary partitioner requires $O(T)$ decisions after score computation and gives exactly $K$ groups. A dynamic-programming optimizer with access to the entire block could optimize a surrogate segmentation objective under an exact group budget, but would use future information. If implemented, label it as a noncausal exploratory oracle, never the primary method. Its bag objective and recovery results cannot establish that causal allocation works.

### 5.4 Leakage safeguards

Grouping is performed during pretraining, so full target sequences exist in the dataset. Nevertheless, do not let future tokens determine the representation of earlier context in the primary method.

- Boundary decisions before $x_t$ may not use $x_t$ or any later observed token.
- A completed input group can be finalized after seeing its own tokens, before seeing the next target group's contents.
- Do not supply target group length, target scores, target embeddings, or future boundaries to the model as inputs.
- Do not normalize scores within an entire block using future values; use train-fitted statistics instead.
- Use fixed source length and group count known independently of content, with EOS/document handling fixed across arms.
- Test prefix invariance: for blocks with identical prefixes and the same public length/budget, changing the unseen suffix must not change already decided boundaries or logits for completed prefix groups.

The target-group distribution is intentionally defined by the grouping rule; it is not an ordinary causal language likelihood. Standard singleton evaluation is the final safeguard against overstating gains from the auxiliary task.

### 5.5 Position IDs and pooling scale

Primary position IDs are contiguous latent positions `0..K-1`, matching ordinary grouped training. At singleton resolution they reduce to normal token positions.

A separate ablation uses original-token end positions: BOS at 0; each content group at the 1-indexed position of its last token. This preserves original distances but changes RoPE geometry; compare the same positional scheme across methods. Never use a future target group's position as an input position.

Mean pooling changes embedding magnitude with group size. Compare a normalized pooling variant, $s_j^{-1/2}\sum E[x]$, with ordinary mean pooling, while keeping the primary comparison on mean pooling. Measure embedding and gradient norms by group length. Do not introduce unreported group-size-dependent scaling that differs across methods.

## 6. Training resolution and autoregressive recovery

A bag prediction objective does not by itself train a model to produce ordered sequences. Preserve the standard autoregressive endpoint used by TST.

Define the grouping ratio as a function of consumed training budget $c=C_{\mathrm{used}}/C_{\mathrm{total}}$. The main configuration uses constant grouped resolution (mean group size 2 or 4) for the first 30% of the compute budget, and singleton resolution for the remainder. This is a model-training hyperparameter, not a project timeline. The published TST work describes its own schedule in fractions of training steps; record that distinction and include a faithful fixed-step TST reproduction in addition to the compute-fraction-controlled comparisons if those schedules differ.

All grouped methods use the same transition rule, optimizer state, and learning-rate schedule. Do not reset the optimizer for one method but not others. At singleton resolution, both inputs and targets are single tokens; the loss becomes exactly standard NTP. Use ordinary embeddings and position IDs, with no extra parameters required for generation.

Compare fixed transition points (e.g., 20%, 30%, 40% of compute) on a restricted development grid if budget permits. A smooth ratio schedule such as 4 → 2 → 1 or a mixture of grouped and ordinary batches is an optional matched ablation, not part of the primary method.

## 7. Dataset and reproducibility

Use [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) [7] as the primary corpus, taking a deterministic subset of its `sample-10BT` configuration. Do not download or process the entire corpus merely to support small-scale experiments. Choose a pinned corpus revision and deterministic shard ordering. Store train, development, and held-out test manifests with document identifiers and content hashes.

Train a 16,384-token BPE tokenizer on a fixed training-only text sample. Tokenize each split with the same tokenizer; save its vocabulary, merges, special tokens, and hash. Use one document-local source block per example, with fixed 1,024-token content length where possible. For short or trailing blocks, either bucket by length with valid group counts or use the same documented filtering rule in every arm. Report excluded text and any padding. No group may cross a document boundary. If packing multiple documents, enforce block-diagonal causal attention and mask invalid transitions; do not allow EOS to be averaged across document boundaries.

Use the same ordered data stream and deterministic sampling across paired runs. Equal-compute runs may consume different amounts of that stream; equal-exposure runs consume the same prefix. Record unique source tokens, repeated exposures, document counts, and the training tokens used to fit any scorer. Ensure validation/test data is excluded from tokenizer/scorer fitting and perform exact and near-duplicate checks across splits. If using a code or arithmetic corpus, treat it as a clearly identified secondary dataset with the same mixture proportions for every arm.

## 8. Training implementation

Suggested starting settings, subject to a shared development-only stability check:

```yaml
model:
  vocab_size: 16384
  n_layers: 8
  d_model: 512
  n_heads: 8
  d_ff: 1536
  max_context: 1025
  tie_embeddings: true
  norm: rmsnorm
  rope: true
training:
  source_block_size: 1024
  precision: bf16
  optimizer: adamw
  peak_lr: 0.0006
  betas: [0.9, 0.95]
  weight_decay: 0.1
  grad_clip: 1.0
  warmup_compute_fraction: 0.02
  lr_schedule: cosine
  min_lr_ratio: 0.1
  seeds: [0, 1, 2]
  # Example experimental scale, not an empirical performance claim:
  reference_source_tokens: 200000000
span:
  mean_group_size: 4
  max_group_size: 8
  boundary_policy: causal_ngram_entropy
  grouped_compute_fraction: 0.30
  pooling: mean
  loss_weighting: source_token
  position_mode: latent
```

The 200M-token NTP reference is a compute-conscious, undertrained small-model setting; it is not intended to establish a fully trained or competitive foundation model. Use a smaller diagnostic budget and, if supported by available compute, a higher-budget replication to test scale sensitivity. Freeze main comparison configurations before using held-out results.

Use gradient accumulation and batch sizing to achieve a consistent valid transformer-position budget per optimizer update in the primary compute-matched panel. Log source-token batch sizes, because grouping increases raw tokens per update. For exposure-controlled experiments, use a separate source-token-matched panel and report any resulting optimizer-step differences. Do not imply that all three constraints (raw tokens, latent positions, updates) are automatically satisfied across different resolutions.

Use learning-rate warmup and decay tied to the shared compute counter for the compute-matched panel. For the faithful published fixed-step reproduction, use its documented schedule and report deviations. Save model/optimizer/scaler state, data cursor, RNG states, scorer identity, and cumulative compute in every checkpoint. Ensure resumed execution preserves data ordering and exact accounting.

Training loop:

```text
Read source blocks and budget state
Choose group count from resolution configuration
Partition into fixed/random/adaptive groups, or use singletons
Construct shifted input groups and target groups
Pool input embeddings and construct position IDs
Run causal transformer once per latent position
Compute sparse next-group cross-entropy
Accumulate globally normalized gradients
Apply clipping and optimizer update
Record source tokens, executed positions, compute and runtime
Evaluate ordinary NTP at fixed compute checkpoints
```

## 9. Controlled experimental comparisons

| Arm | Group allocation | Training objective | Purpose |
|---|---|---|---|
| NTP | Singletons throughout | Standard next-token CE | Ordinary training reference |
| TST-2 | Fixed groups of two, then singletons | Group CE | Fixed-superposition baseline |
| TST-4 | Fixed groups of four, then singletons | Group CE | Main fixed baseline |
| Random-exact | Random variable-length groups, exact K and max size | Group CE | Controls for variability without content adaptation |
| Random-hist | Randomly permuted lengths drawn from an independently estimated adaptive length histogram, constrained to exact T and K | Group CE | Controls for group-length distribution, not just mean |
| Span-entropy | Causal entropy, exact K | Group CE | Primary proposed method |
| Span-surprise | Lagged surprise, exact K | Group CE | Alternative difficulty proxy |
| Span-repetition | Prefix repetition/novelty proxy, exact K | Group CE | Compression-inspired control |
| Span-shuffled | Boundary scores randomly reassigned from independent training blocks or a fixed train-derived distribution | Group CE | Tests whether content alignment matters |

For Random-hist, one practical method is to collect feasible length vectors from an independent calibration set at each `(T,K,Smax)`, choose a vector independently of the current text, and permute its lengths. For stronger matching, randomize each adaptive length vector on the same source block as a clearly labeled offline diagnostic; that variant uses information from the full block and is not a causal control. Report actual histograms and their divergence.

For TST at variable length, handle remainders consistently or use divisible fixed-size blocks; exact T and K in the primary experiment avoid remainder confounding. Run adaptive and random arms at both mean sizes 2 and 4 for the central ratio comparison if compute permits.

### Primary endpoints

1. Ordinary held-out next-token negative log-likelihood at matched total training compute.
2. Ordinary held-out next-token loss at matched raw-token exposure.
3. Total compute and measured runtime required to reach a prespecified ordinary validation-loss threshold.

The key H2 comparison is Span-entropy versus both TST-4 and Random-hist (and Random-exact), all with the same group count, source blocks, initialization, recovery rule, and optimizer updates. A win against NTP alone demonstrates neither intelligent allocation nor superiority to TST.

Use paired seeds and preferably at least three complete runs for main arms. Treat the seed as the independent training replicate. Small pilots with one seed are exploratory; do not use them to claim a reproducible advantage. Add more seeds if run-to-run variance prevents a meaningful conclusion. Avoid a full factorial sweep of all optional variants.

### Distinguishing more data from better allocation

Report three views separately:

- **IsoFLOPs:** identical total estimated training compute, including scoring cost; higher raw-token exposure is allowed.
- **Iso-data:** identical ordered source-token exposure; report achieved loss and actual compute.
- **Iso-latent:** identical source blocks, latent sequence lengths, and update count across grouped methods; compare the effect of boundary placement.

A grouped model may see more natural-language content per global position and longer original-token context at the same latent sequence length. These effects are part of the TST efficiency mechanism, not evidence for adaptive grouping. Add a raw-context-matched NTP control and explicitly distinguish it from a latent-context-matched NTP control if context lengths differ.

## 10. Computational accounting

Let $L$ be the number of layers, $d$ model width, $f$ MLP width, $V$ vocabulary size, and $K$ executed positions in a single dense sequence. Approximate forward matmul FLOPs under the convention that one multiply-add is two FLOPs:

$$
F_{\mathrm{linear}}\approx L K(8d^2+6df)+2KdV.
$$

For full dense attention, the QK and attention-value products together have approximately

$$
F_{\mathrm{attention}}\approx 4LK^2d
$$

FLOPs when full square attention is computed, or approximately half for an ideal causal triangular computation (plus lower-order terms). Actual kernels may compute padded tiles or differ from either ideal. Forward/backward matmul accounting is roughly three times forward work, but do not treat that approximation as measured hardware FLOPs. Profile representative batches, document the convention, include optimizer/activation overhead where possible, and avoid double counting embedding parameters or output projections.

Grouping reduces linear work approximately in proportion to $K$ and ideal quadratic attention work in proportion to $K^2$ for fixed source length. It does not imply a proportional speedup in end-to-end pretraining. Recovery, launch overhead, data loading, output softmax, pooling, and scoring remain real costs.

Maintain separate counters for:

- Original source tokens consumed and unique source tokens.
- Valid input/target group positions and positions actually executed, including padding.
- Target tokens supervised, optimizer steps, batch sizes, and gradient accumulation.
- Estimated backbone and output-head FLOPs, scoring/preprocessing compute, and measured accelerator time.
- Peak allocated/reserved GPU memory, input pipeline time, wall time, and tokens per second.

Exact group counts make the main grouped comparison especially clean; secondary variable-length batching must report padding overhead. Cache score arrays as compact, versioned artifacts rather than recomputing per run, but report both the one-time cost and amortized cost. Use synchronized timing for microbenchmarks, explicit warmup, repeated trials, identical hardware and precision, and an actual end-to-end throughput measurement. Report recovery cost as part of total pretraining cost.

## 11. Evaluation

### 11.1 Language modeling

Evaluate every checkpoint in ordinary autoregressive mode, independent of its training grouping policy, using the identical held-out token stream and document boundaries. Compute NLL, perplexity $\exp(\mathrm{NLL})$, and optionally bits per byte using original UTF-8 byte counts and consistent treatment of special tokens. Plot loss against FLOPs, elapsed time, and raw tokens. Never compare grouped-objective perplexity directly with NTP perplexity.

Define a validation-loss threshold before final evaluation using development information and the conventional baseline. If a run never reaches it, report that fact rather than extrapolating an unobserved crossing. Interpolation between measured checkpoints can be reported explicitly with its uncertainty.

### 11.2 Resolution sensitivity

Use held-out token-level NLL slices for frequent versus rare tokens, scorer-entropy quantiles, punctuation/delimiters, numbers, and code-like syntax. Assign slices without using the evaluated model's own predictions to define them. Report both macro and token-weighted quantities and sample counts.

Construct independent minimal-pair and synthetic diagnostics for word-order sensitivity, subject–verb agreement, bracket matching, arithmetic operator order, and identifier binding. For minimal pairs, compare normalized likelihoods under a prespecified scoring rule; for generated solutions, use deterministic exact-match or execution-based evaluators. At ~35M parameters, these are controlled diagnostic tasks rather than evidence of broad reasoning capability. Report any near-chance or floor-limited result.

A secondary order-sensitivity analysis can compare teacher-forced loss on original versus locally permuted prefixes using a frozen reference checkpoint trained on the training corpus. Preserve targets and lengths; report the counterfactual construction and acknowledge that permutation may change syntax or semantics. This diagnostic does not require using a teacher in the main Span training pipeline and is not a causal per-token truth label.

### 11.3 Grouping diagnostics

Log group-length distributions, forced-boundary rates, compression ratio, and boundary density by source category. Examine whether high-entropy regions actually receive shorter groups. Quantify how often high-score tokens are isolated, how much of the allocation comes from feasibility constraints, and whether mean pooling degrades gradient norms for long groups. Compare entropy, surprise, and repetition scores against held-out order-sensitivity diagnostics where practical.

### 11.4 Statistical reporting

Use paired seed-level comparisons with mean, standard deviation, per-seed results, and confidence intervals. Report paired absolute NLL differences and percentage changes in compute/runtime at comparable quality. Bootstrap validation examples by document or other defensible independent unit, not by treating adjacent tokens as independent training replicates. Mark exploratory ablations as such, and handle multiplicity if testing many secondary outcomes. Do not interpret a nonsignificant difference as equivalence without a predefined noninferiority/equivalence margin.

## 12. Implementation structure

```text
span/
├── README.md
├── SPAN.md
├── pyproject.toml
├── configs/
│   ├── ntp.yaml
│   ├── tst_fixed.yaml
│   ├── random.yaml
│   └── span_entropy.yaml
├── span/
│   ├── data/
│   │   ├── corpus.py
│   │   ├── tokenizer.py
│   │   ├── blocks.py
│   │   └── manifests.py
│   ├── grouping/
│   │   ├── scores.py
│   │   ├── partition.py
│   │   ├── random_controls.py
│   │   └── pooling.py
│   ├── model/
│   │   ├── transformer.py
│   │   ├── attention.py
│   │   └── rope.py
│   ├── training/
│   │   ├── objectives.py
│   │   ├── resolution.py
│   │   ├── budget.py
│   │   └── trainer.py
│   ├── evaluation/
│   │   ├── language_modeling.py
│   │   ├── diagnostics.py
│   │   └── timing.py
│   └── analysis/
│       ├── aggregate.py
│       └── plots.py
├── scripts/
│   ├── prepare_data.py
│   ├── fit_scorer.py
│   ├── train.py
│   ├── evaluate.py
│   └── reproduce.py
├── tests/
└── results/
```

Keep the codebase minimal. Use PyTorch and ordinary Python/NumPy data tooling; optionally use `datasets`, `tokenizers`, and `pyarrow` for data preparation. Use a locked dependency file and record the exact environment, PyTorch/CUDA versions, accelerator, and Git commit. Support a single GPU and standard DDP if available. A cluster submission wrapper may pass a config path and output directory without embedding experiment-specific logic in shell scripts.

Every experimental result should have a manifest containing resolved config, dataset and tokenizer hashes, scorer and grouping cache hashes, initialization seed, checkpoint hash, compute counters, job identity, timestamps, and software versions. Cache keys must include all input and policy revisions. Keep raw metrics and structured logs; regenerate summary tables and plots programmatically. Never insert manually chosen performance values into result files.

## 13. Correctness tests

| Area | Required checks |
|---|---|
| Partitioning | Exactly K nonempty contiguous groups; full coverage; no overlaps; maximum size respected; deterministic policy; K=T and K=1 edge cases when feasible |
| Causality | Future-suffix modifications cannot change prior boundary decisions or logits at completed prefix groups; test scorer prefix invariance separately |
| Pooling | Match explicit averages; correct handling of repeated IDs and masks; finite gradients; singleton equals embedding lookup |
| Loss | Match dense empirical-distribution CE; repeated tokens preserve multiplicity; padding contributes zero; singleton equals ordinary CE; verify gradient and accumulation normalization |
| Alignment | BOS predicts first group; group j predicts group j+1; no current-target tokens in its input; no future target metadata passed to transformer |
| Attention | No cross-document or future-group attention; correct masks and RoPE positions; padded positions excluded from loss |
| Recovery | Singleton forward path matches NTP; optimizer state survives transition; checkpoint/resume preserves data cursor and budget |
| Accounting | Correct raw-token, group-position, update, padding, and compute counters on hand-checkable synthetic batches |
| Reproducibility | Same configuration and seed reproduce partitions and deterministic CPU operations; document nondeterministic GPU kernels |

Run an end-to-end real-transformer smoke test on a tiny corpus that exercises both grouped and singleton training, checkpoint/resume, normal autoregressive generation, evaluation, and metric aggregation. Verify decreasing loss on a small overfit batch before launching expensive runs. Passing unit tests is not evidence of an empirical efficiency improvement.

## 14. Interpreting the possible outcomes

The implementation should support clear conclusions even if the adaptive method loses.

- **Span beats fixed and matched random controls:** evidence that content-dependent allocation adds value beyond compression and variable-length grouping.
- **Span beats fixed but not matched random:** variability or group-length distribution may be beneficial; intelligent boundaries are not established as the cause.
- **Grouped methods beat NTP but Span does not beat fixed TST:** the experiment supports superposition efficiency, not the proposed adaptive allocation advantage.
- **Grouped methods fail at this model scale:** report the small-scale limitation; inspect recovery adequacy, context and compute controls, and training stability rather than claiming TST is universally ineffective.
- **Span improves grouped loss but loses after recovery:** the auxiliary objective did not improve the final autoregressive model.
- **Span improves quality at matched positions but not total wall time:** a learning effect may exist without a practical efficiency advantage.
- **Entropy-based boundaries fail:** uncertainty may be a poor proxy for ordering sensitivity or marginal learning value. Do not assume a different scorer must succeed.

The desired deliverable is a reproducible transformer pretraining implementation and an evidence-backed characterization of how the placement of computational positions affects learning. The strongest practical result would be lower total training compute or runtime at matched final NTP quality, with the same inference architecture. No specific speedup or quality gain is guaranteed.

## References

1. Peng, B., Gigant, T., & Quesnelle, J. (2026). *Efficient Pre-Training with Token Superposition.* [arXiv:2605.06546](https://arxiv.org/abs/2605.06546). [Research explanation](https://nousresearch.net/token-superposition/).
2. Nawrot et al. (2023). *Efficient Transformers with Dynamic Token Pooling.* ACL. [ACL Anthology](https://aclanthology.org/2023.acl-long.353/).
3. Pagnoni et al. (2025). *Byte Latent Transformer: Patches Scale Better Than Tokens.* ACL. [ACL Anthology](https://aclanthology.org/2025.acl-long.453/); [arXiv:2412.09871](https://arxiv.org/abs/2412.09871).
4. Gloeckle et al. (2024). *Better & Faster Large Language Models via Multi-token Prediction.* ICML. [PMLR 235](https://proceedings.mlr.press/v235/gloeckle24a.html); [arXiv:2404.19737](https://arxiv.org/abs/2404.19737).
5. *Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models* (2026). [arXiv:2605.09630](https://arxiv.org/abs/2605.09630).
6. *Patch where the text is new: a compression view of where byte-level models should spend compute* (2026). [arXiv:2610.22100](https://arxiv.org/abs/2610.22100).
7. Hugging Face. *FineWeb-Edu dataset.* [Dataset card and configuration](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).

The primary paper's abstract and available research explanation support the description of fixed-size TST; the full paper HTML was not retrievable during preparation. Verify exact published implementation and hyperparameters against the full paper or official code before labeling a run a faithful reproduction. The adaptive algorithm, exact-budget constraints, default configuration, and evaluation protocol in this document are proposed Span design choices, not methods or results attributed to the cited papers.

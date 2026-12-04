# Span

**Adaptive Computational Resolution for Language Model Pretraining**

> Can a transformer learn more effectively under a fixed computational budget by selectively preserving token-level resolution in information-sensitive spans and superposing tokens elsewhere?

This document specifies a proposed research implementation. It does not report completed experiments or established performance improvements.

**Version 2 (frozen design).** Changes from version 1 are listed at the end.

**Status.** The sections below are the original design and are unchanged. The completed scope is smaller: the pilot runs, the gate, and the 15 core main runs (five core arms at seeds 0, 1, 2, 1B NTP-reference tokens, peak LR 2.4e-3) at commit `cdae724`, evaluated on the development split only. On development NLL, Span-entropy did not beat TST-4 in any seed. No test split was evaluated. The exploratory arms, the iso-data panel, the time-to-quality endpoint, and the Section 11.2-11.3 diagnostics were not run. Results, limits, and the full list of items not completed are in [results/README.md](results/README.md).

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
| [Beyond Next Token Prediction: Patch-Level Training for Large Language Models](https://arxiv.org/abs/2407.12665), Shao, Meng & Zhou (ICLR 2025) [8] | Fixed-size token patches with a next-patch objective for most of training, then token-level training; resets optimizer and LR schedule at the switch. | Closest prior work; the TST paper calls it algorithmically identical. Superposition, bag loss, and recovery are prior art. Span keeps TST's no-reset transition. |
| [Efficient Transformers with Dynamic Token Pooling](https://aclanthology.org/2023.acl-long.353/), Nawrot et al. (ACL 2023) [2] | Learns variable-length token groupings within a transformer architecture, including entropy-based boundary prediction. | Very close conceptual precedent for adaptive grouping. Span instead tests temporary input superposition during pretraining, without requiring dynamic pooling in the final model. |
| [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871), Pagnoni et al. (ACL 2025) [3] | Groups bytes dynamically using predictive entropy, with local encoder/decoder modules and a global transformer operating on patches. | Motivates allocating computation by uncertainty. Span retains a fixed subword tokenizer and an ordinary decoder-only inference architecture. |
| [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net)](https://arxiv.org/abs/2507.07955), Hwang, Wang & Gu (2025) [9] (citation to be checked) | Learns content-dependent chunk boundaries inside a hierarchical architecture. | Learned, permanent chunking. Span uses a frozen external scorer and only a temporary training phase. |
| [Better & Faster Large Language Models via Multi-token Prediction](https://proceedings.mlr.press/v235/gloeckle24a.html), Gloeckle et al. (ICML 2024) [4] | Adds supervision over multiple future tokens, using position-specific predictions. | Related training objective, but ordered multi-token prediction differs from predicting an unordered empirical token distribution. |
| [AdaMTP](https://arxiv.org/abs/2608.00434) (2026) [10] (citation to be checked) | Variable-length, entropy-surge-defined groups for multi-token prediction heads, evaluated by retrofitting pretrained backbones. | Entropy-defined variable groups, but for prediction heads on pretrained models, not superposition pretraining. |
| [Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models](https://arxiv.org/abs/2605.09630) (2026) [5] | Uses entropy-triggered scratchpad computation within byte-level patches, over several patchifiers. | Related adaptive compute allocation; Span does not introduce inference-time scratchpads or a hierarchical byte architecture. |
| [When the next byte's type is fixed: why entropy patching skips computed values under tight budgets](https://arxiv.org/abs/2610.22100v2) (2026, v2) [6] | Compares novelty/table-based patch rules with entropy for byte models; v2 corrects the main v1 claims and reports no rule beating entropy consistently across domains. | Weak motivation only. Span-repetition stays an exploratory arm. |

Superposition, bag-level loss, autoregressive recovery, and entropy-based boundaries are each prior art. The proposed contribution is narrower: the controlled study of content-dependent boundary placement inside a temporary token-superposition pretraining phase, with exact position budgets, ordinary autoregressive recovery, and no inference-time architecture change. A limited search found no prior content-aware TST; this is not proof of priority.

The TST paper reports models from 270M parameters upward, with gains measured on training loss and, for its speedup claims, at matched loss with more data. It reports no peer-reviewed result below 270M, and no official code was found. Its results are not a prediction of Span's performance at ~35.7M parameters; H1 is open. Use the paper and its [research explanation](https://nousresearch.com/token-superposition) to define the faithful reproduction (Section 6) and document every deviation.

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
| Context capacity | 1,024 input positions: BOS plus up to 1,023 tokens (NTP) or BOS plus $K-1$ groups (grouped) |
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

Use a beginning-of-sequence token (BOS) to predict the first content token. A block of $T$ source tokens therefore has $T$ inputs, `[BOS, x1, ..., x(T-1)]`, and $T$ targets, `[x1, ..., xT]`. Never predict across unrelated documents.

### 4.2 Variable-size contiguous groups

Partition the same source tokens into $K$ nonempty contiguous groups $G_1,\ldots,G_K$ with lengths $s_j=|G_j|$:

$$
\sum_{j=1}^{K}s_j=T,\qquad 1\leq s_j\leq S_{\max}.
$$

The source-token compression ratio is $\rho=T/K$. For example, a block of 1,024 tokens with $K=256$ has an average group size of four. Group sizes may differ within that block. They do not change the original token sequence or vocabulary.

By design choice, $S_{\max}=2\rho$: $S_{\max}=8$ at mean size 4 and $S_{\max}=4$ at mean size 2.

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

Let $G_0$ be a singleton BOS. Use `[BOS, G1, ..., G(K-1)]` as the model's inputs and `[G1, ..., GK]` as targets. Thus the distribution for $G_j$ is computed only from earlier groups. Like NTP, a grouped block supervises exactly $T$ target tokens.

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

This ensures a target token has the same direct coefficient regardless of group size. It is equivalent to group averaging when all groups have equal length, and therefore to TST's uniform mean over the next bag for fixed groups. Compare against an equal-group weighting ablation, $K^{-1}\sum_j\ell_j$, which deliberately weights tokens in smaller groups more heavily. For batches or accumulated microbatches, sum numerators and valid-token counts before dividing; do not equally average variable-size microbatch means.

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

Use chunked FP32 reductions or a verified memory-efficient implementation if full FP32 logits exceed memory. Do not materialize `[B,K,Smax,V]` tensors. Repeated target IDs must be counted separately.

**Normalization rule (single process and DDP).** Before the backward passes of an optimizer step, all-reduce the valid target-token count over all ranks and all accumulated microbatches to get `global_count`. Backpropagate, for every microbatch on every rank,

```python
loss = local_sum * world_size / global_count
```

DDP averages gradients over ranks (divides by `world_size`), so the applied gradient is exactly that of `global_sum / global_count`. With `world_size = 1` this reduces to summing microbatch sums over the step's total count. Log `all_reduce(local_sum) / global_count`. NTP and exact-K grouped blocks both contribute $T$ targets per block, so `global_count` is fixed in the main arms; the rule still applies to evaluation and any variable-length batches.

Pooling can use padded group IDs and a masked mean or a segmented reduction. The input and target arrays are shifted at the **group** level, not independently shifted by one raw token. Validate all shapes and masks.

## 5. Adaptive resolution allocation

### 5.1 Primary design

The group budget $K$ and maximum size $S_{\max}$ are supplied independently of text content. The grouping policy decides only where to place the $K-1$ internal boundaries. Use a fixed source block length and the same $K$ in the adaptive, fixed, and random comparisons so the underlying source and latent sequence dimensions match exactly.

The scoring policy is frozen and deliberately inexpensive. Avoid starting with a learned end-to-end router, reinforcement learning, or Gumbel-softmax; these would introduce unnecessary confounders and training overhead.

### 5.2 Causal difficulty features

Fit a smoothed subword n-gram language model on the **scorer shard**: a fixed set of training-split documents (100M source tokens, recorded in the manifest) that is disjoint from the transformer's training stream and from development and test data. The transformer never trains on the scorer shard. A scorer fit on the documents it later scores has seen each document's own continuation: in contexts that occur once, its distribution concentrates on the observed next token, so a low score at $t$ would encode $x_t$ and the boundary before $x_t$ would depend on $x_t$.

A practical implementation uses unigram and truncated/context-count bigram or trigram distributions, interpolated with a lower-order distribution. For a prefix $x_{<t}$, define the scoring distribution $r_t(v)$.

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

where the hat indicates a frozen normalization. Fit all normalizations and the partitioner's quantile table (Section 5.3) on a separate **calibration shard** (10M source tokens), also from the training split and disjoint from the scorer shard, the transformer stream, and development and test data. For a single signal the quantile rule is invariant to monotone normalization. Additional variants use

$$
a_t=\lambda_H\widehat H_t+\lambda_S\widehat S_{t-1}
    +\lambda_R\widehat R_t+\lambda_N\widehat N_t.
$$

Start with entropy alone, and evaluate individual signals before combining them. Any weights and thresholds are selected on development data, never on the final test. Entropy and surprise are not interchangeable: entropy is expected uncertainty before observing the token; surprise depends on the observed token. Only lagged surprise is admissible for the causal boundary decision.

For a large vocabulary, do not compute a full dense probability distribution for every token. Precompute entropy for frequently observed contexts or derive it from sparse seen-successor counts and the smoothed backoff distribution. Include the full cost of fitting and applying the scorer.

A lightweight neural scorer may be tested as a secondary variant only if the added cost is reported. Its model weights, training data, and cached predictions must be separated from the primary transformer experiments.

### 5.3 Exact-budget causal partitioning

Before consuming token $x_t$, choose whether to append it to the current group or start a new one. Decisions use only scores derived from $x_{<t}$, the public block length $T$ and budget $K$, and previously chosen boundaries. Favor a boundary before high-uncertainty tokens and after previously identified difficult positions. This is a heuristic to encourage short groups around difficult spans, not a guarantee that every high-entropy token becomes a singleton.

**Primary rule: feedback threshold.** Let $c_t=\max(a_t,a_{t-1})$ and let $Q$ be the quantile function of $c_t$ on the calibration shard. With 0-indexed tokens and $b$ groups already started, the policy still needs $K-b$ boundaries among the $T-t$ unseen tokens $x_t,\ldots,x_{T-1}$. The public schedule $b^*(t)=Kt/T$ gives the deviation $e_t=b-b^*(t)$, which uses only earlier decisions. The split rate is

$$
\pi_t=\operatorname{clip}\!\left(\frac{K-b}{T-t}\,\exp\!\left(-\gamma\,\frac{e_t}{\sqrt{K}}\right),\ p_{\min},\ 1\right),\qquad \text{prefer a split if } c_t\geq Q(1-\pi_t).
$$

The threshold rises when the policy is ahead of the schedule and falls when it is behind, so boundaries are spent across the block rather than forced at its end. $\pi_t$ depends only on $(t,b,T,K,\gamma)$, never on a score; scores enter only through $c_t$. Store $Q$ as a fixed lookup table. Ties among discrete n-gram scores are absorbed by the feedback; do not add random tie-breaking.

*Reason.* The budget rule below ($\gamma=0$) sets the voluntary rate to $(K-b)/(T-t)$ and ignores splits that $S_{\max}$ forces when a group is full. Those extra splits spend the budget early, the rate then falls, groups grow to $S_{\max}$, and feasibility forces the boundaries at the block end. On real train-block entropy (5.63M blocks, $T=1024$, $K=256$, $S_{\max}=8$) the budget rule failed the partition gate: first-half group fraction 0.579 (limit 0.55), forced rate 0.207 (limit 0.15), forced rate 0.06 in bins 1-9 and 0.81 in bin 16, boundary density 0.307 in bin 1 and 0.151 in bin 16, 42.0% of groups of size 1 and 30.7% of size 8.

*No forced-split estimate.* $e_t$ counts every earlier split, forced or voluntary, so the exponential term corrects for forced splits without a model of them, and the rate has no subtracted forced-split term ($f_t=0$). Evidence on synthetic scores ($T=1024$, $K=256$, $S_{\max}=8$, 512 blocks, table fit on a separate draw of the same process; `tests/test_partition.py::test_feedback_synthetic_gate`): with $\gamma=4$, first-half fraction 0.504 and forced rate 0.075 on iid uniform scores, 0.506 and 0.093 on Gaussian AR(1) scores with $\rho=0.9$. The budget rule on the same scores gives 0.581 and 0.199 (iid; 43.3% size 1, 31.3% size 8, close to the real failure) and 0.607 and 0.295 (AR(1)).

*Gain.* The default $\gamma=4$ is the smallest value in $\{0, 0.5, 1, 2, 4, 8, 16\}$ that gives $|\text{first-half fraction}-0.5|\le 0.03$ and forced rate $\le 0.10$ on both synthetic processes (`test_feedback_default_gain_selected`). A larger $\gamma$ holds boundaries closer to the schedule and leaves less room for content. The run value is chosen on the calibration shard (`scripts/partition_diagnostics.py --split calibration --rule feedback --gain ...`, smallest grid value that passes the gate), never on train data, and set as `span.feedback_gain`; the train-split gate is then rerun with it. $\gamma$ enters the run config hash.

*Floor.* $p_{\min}=2^{-12}$, the step of the default 4,097-level table: every rate in $(0,p_{\min}]$ selects the same level, so the floor keeps $\pi_t$ positive without changing a threshold of that table. With $\gamma=0$ the feedback rule equals the budget rule.

**Ablation: budget threshold.** $\gamma=0$: $\pi_t=(K-b)/(T-t)$.

**Ablation: fixed threshold.** Use the constant $\tau=Q(1-K/T)$ in place of $Q(1-\pi_t)$.

Span-shuffled uses the same rule and $\gamma$ as Span-entropy.

Let $s$ be the current group length and $r$ the number of source tokens remaining **after** a candidate action. Given updated state $(b',s')$, the number of required future groups is $g=K-b'$. The action is feasible if

$$
0\leq g,\quad 1\leq s'\leq S_{\max},\quad
 g\leq r\leq (S_{\max}-s')+gS_{\max}.
$$

The lower bound ensures there are enough tokens to start every remaining group; the upper bound ensures the remaining groups have enough capacity. The condition $g\geq 0$ already excludes a split when $b=K$, and $s'\leq S_{\max}$ excludes an append to a full group; no separate checks are needed.

```python
def partition_causal(tokens, scores, K, max_size, quantile, gain, p_min=2**-12):
    """scores[t] must depend only on tokens[:t].
    quantile(p) is the calibrated (1 - p)-quantile of max(scores[t], scores[t-1]).
    tokens excludes BOS; each returned pair is a half-open interval. gain = 0 is the budget rule.
    """
    T = len(tokens)
    assert 1 <= K <= T <= K * max_size
    starts, forced = [0], 0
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
        forced += not (can_append and can_split)
        base = (K - b) / (T - t)  # boundaries still needed per unseen token
        e = b - K * t / T  # groups started minus the schedule K t / T
        rate = min(max(base * math.exp(-gain * e / math.sqrt(K)), p_min), 1.0)
        prefer_split = max(scores[t], scores[t - 1]) >= quantile(rate)
        if can_split and (prefer_split or not can_append):
            starts.append(t)
            b, s = b + 1, 1
        else:
            s += 1
    assert len(starts) == K
    ends = starts[1:] + [T]
    return list(zip(starts, ends)), forced
```

**Required diagnostics** for every grouped arm: the forced-decision count and rate (decisions where only one action is feasible), overall and by block position, split into forced splits and forced appends; and mean group size and boundary density by position across the block (16 equal bins). Large forced rates or a trend in group size across the block mean that feasibility, not content, drives allocation.

This primary partitioner requires $O(T)$ decisions after score computation and gives exactly $K$ groups. A dynamic-programming optimizer with access to the entire block could optimize a surrogate segmentation objective under an exact group budget, but would use future information. If implemented, label it as a noncausal exploratory oracle, never the primary method. Its bag objective and recovery results cannot establish that causal allocation works.

### 5.4 Leakage safeguards

Grouping is performed during pretraining, so full target sequences exist in the dataset. Nevertheless, do not let future tokens determine the representation of earlier context in the primary method.

- Boundary decisions before $x_t$ may not use $x_t$ or any later observed token.
- The scorer is fit only on the scorer shard and calibrated only on the calibration shard; neither shard overlaps the transformer's training stream, development data, or test data (exact and near-duplicate checks).
- A completed input group can be finalized after seeing its own tokens, before seeing the next target group's contents.
- Do not supply target group length, target scores, target embeddings, or future boundaries to the model as inputs.
- Do not normalize scores within an entire block using future values; use calibration-shard statistics instead.
- Use fixed source length and group count known independently of content, with EOS/document handling fixed across arms.
- Test prefix invariance: for blocks with identical prefixes and the same public length/budget, changing the unseen suffix must not change already decided boundaries or logits for completed prefix groups.

The target-group distribution is intentionally defined by the grouping rule; it is not an ordinary causal language likelihood. Standard singleton evaluation is the final safeguard against overstating gains from the auxiliary task.

### 5.5 Position IDs and pooling scale

Primary position IDs are contiguous latent positions `0..K-1`, matching ordinary grouped training and the unchanged-RoPE choice the TST authors describe [1]. At singleton resolution they reduce to normal token positions.

A separate ablation uses original-token end positions: BOS at 0; each content group at the 1-indexed position of its last token. This preserves original distances but changes RoPE geometry; compare the same positional scheme across methods. Never use a future target group's position as an input position.

Mean pooling changes embedding magnitude with group size. Compare a normalized pooling variant, $s_j^{-1/2}\sum E[x]$, with ordinary mean pooling, while keeping the primary comparison on mean pooling. Measure embedding and gradient norms by group length. Do not introduce unreported group-size-dependent scaling that differs across methods.

## 6. Training resolution and autoregressive recovery

A bag prediction objective does not by itself train a model to produce ordered sequences. Preserve the standard autoregressive endpoint used by TST.

Define the grouping ratio as a function of consumed training budget $c=C_{\mathrm{used}}/C_{\mathrm{total}}$. The main configuration uses constant grouped resolution (mean group size 4; mean size 2 for TST-2) for the first 30% of the compute budget, and singleton resolution for the remainder. This is a model-training hyperparameter, not a project timeline.

All grouped methods use the same transition rule, optimizer state, and learning-rate schedule. Do not reset the optimizer for one method but not others; no arm resets it. At singleton resolution, both inputs and targets are single tokens; the loss becomes exactly standard NTP. Use ordinary embeddings and position IDs, with no extra parameters required for generation.

Compare fixed transition points (e.g., 20%, 30%, 40% of compute) on a restricted development grid if budget permits. A smooth ratio schedule such as 4 → 2 → 1 or a mixture of grouped and ordinary batches is an optional matched ablation, not part of the primary method.

### 6.1 Faithful TST reproduction

An exploratory, one-seed arm reproduces TST as published [1]:

- Fixed bags of $s=4$; input is the mean of bag embeddings (FP32 sum); loss is the uniform mean cross-entropy over the next bag with one output head; input and output both superposed.
- Latent length equal to the NTP baseline (1,024 positions, so 4,096 source tokens per sequence).
- Superposition for the first $r=0.3$ of optimizer **steps**, then recovery without optimizer reset.
- Warmup-Stable-Decay schedule: warmup, constant LR, decay over the last 10% of steps.
- Latent RoPE positions, unchanged at the switch.
- Paired with an NTP run on the same packed stream and schedule.

TST does not specify document handling. Because 4,096-token sequences require packing (Section 7), the reproduction packs documents with EOS separators and applies fixed bags to the packed stream. This is an assumption, not a published TST detail; label it as such in results.

### 6.2 Deviations of the main arms from TST

Tied embeddings (TST: untied); ~35.7M parameters (TST: 270M and larger); 16,384-token BPE (TST: Llama 3 tokenizer); FineWeb-Edu (TST: DCLM for dense models); cosine LR on the compute counter (TST: WSD on steps); grouped fraction measured in compute (TST: steps); peak LR chosen by the pilot LR check from 3e-4, 6e-4, and 1.2e-3 (TST: 2e-3 at 270M); document-local 1,024-token source blocks, so latent length is 256 at mean size 4 (TST: latent length equal to the baseline); smaller batch than TST's 2M tokens; source-token-weighted loss (identical to TST's for fixed groups).

## 7. Dataset and reproducibility

Use [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) [7] as the primary corpus, taking a deterministic subset of its `sample-10BT` configuration (`sample/10BT`, 14 parquet files) at pinned revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. The repository history is squashed, so old revisions may become unreachable; keep the downloaded files and record a SHA-256 hash per file. Do not download or process the entire corpus merely to support small-scale experiments. Use deterministic shard ordering. Split documents deterministically into scorer shard, calibration shard, training stream, development, and held-out test sets, and store manifests with document identifiers and content hashes.

Train a 16,384-token BPE tokenizer on a fixed training-only text sample. Tokenize each split with the same tokenizer; save its vocabulary, merges, special tokens, and hash.

**Blocks.** Each training example is one document-local source block of exactly $T=1{,}024$ tokens: consecutive non-overlapping windows inside one document. Document tails shorter than 1,024 tokens, and documents shorter than 1,024 tokens, are excluded. The same filter applies in every arm. Each block starts with BOS; no group, block, or attention crosses a document boundary. Report the retained fraction of documents and tokens.

The reason is document length. Dataset-viewer statistics on part of `sample-10BT` give a mean of about 1,037 GPT-2 tokens per document. TST-style sequences of 4,096 source tokens (latent 1,024 at size 4) would therefore almost always need cross-document packing, which breaks exact-$K$, document-local grouping. Document-local 1,024-token blocks keep $T$ and $K$ fixed in every block; compute matching uses more blocks per update instead of longer blocks. The cost is a training distribution biased toward long documents, so evaluation also uses an unfiltered held-out stream (Section 11.1).

Use the same ordered data stream and deterministic sampling across paired runs. Equal-compute runs consume different amounts of that stream; equal-exposure runs consume the same prefix. **No data is repeated:** at mean size 4, a compute-matched grouped run consumes about 1.9× the NTP source tokens (0.3 × 4 + 0.7), and at mean size 2 about 1.3×. Before main runs, the data-preparation jobs must confirm that the filtered training stream holds the largest required budget without repetition; if not, stop and revise the data plan. Record unique source tokens, document counts, and the tokens used to fit and calibrate the scorer. Ensure scorer, calibration, validation, and test data are excluded from transformer training, and perform exact and near-duplicate checks across all splits. If using a code or arithmetic corpus, treat it as a clearly identified secondary dataset with the same mixture proportions for every arm.

## 8. Training implementation

Starting settings, subject to a shared development-only stability check:

```yaml
model:
  vocab_size: 16384
  n_layers: 8
  d_model: 512
  n_heads: 8
  d_ff: 1536
  max_context: 1024  # BOS plus 1,023 tokens, or BOS plus K-1 groups
  tie_embeddings: true
  norm: rmsnorm
  rope: true
training:
  source_block_size: 1024
  block_filter: document_local_full_blocks
  precision: bf16
  optimizer: adamw
  peak_lr: 0.0006  # replaced per arm family by the pilot LR check
  betas: [0.9, 0.95]
  weight_decay: 0.1
  grad_clip: 1.0
  warmup_compute_fraction: 0.02
  lr_schedule: cosine  # on the shared compute counter
  min_lr_ratio: 0.1
  seeds: [0, 1, 2]
  # Experimental scale, not an empirical performance claim:
  reference_source_tokens: 1000000000  # main; pilot runs use 200000000
  repeat_data: false
span:
  mean_group_size: 4
  max_group_size: 8  # 2 x mean; mean size 2 uses 4
  boundary_policy: causal_ngram_entropy
  threshold: feedback  # budget and fixed are ablations
  feedback_gain: 4.0  # synthetic default; the run value is chosen on the calibration shard
  scorer_fit: held_apart_shard
  grouped_compute_fraction: 0.30
  pooling: mean
  loss_weighting: source_token
  position_mode: latent
```

The reference budget is the NTP source-token count: about 1B for main runs and 200M for pilot runs. Grouped arms run the same compute and consume more source tokens (Section 7). This is a compute-conscious, undertrained small-model setting; it is not intended to establish a fully trained or competitive foundation model. Freeze main comparison configurations before using held-out results.

**Pilot LR check.** At the pilot budget with seed 0, run NTP and TST-4 at peak LR 3e-4, 6e-4, and 1.2e-3. Select on development NLL only, never on test data. If one LR is best for both, or within the NTP seed-to-seed noise floor of best for both, every arm uses it. Otherwise NTP uses its best LR and every grouped arm uses TST-4's best LR.

*Captain amendment, made after the base-grid runs and before the LR selection ran:* if either arm's best LR is at an edge of the grid, extend that edge by a factor of 2 (2.4e-3 above, 1.5e-4 below) for both NTP and TST-4 at seed 0, with at most two extensions in total. Then select on the full grid with the rule above. `scripts/select_lr.py` makes no decision while a best LR is at an edge and fewer than two extensions exist.

Use gradient accumulation and batch sizing to achieve a consistent valid transformer-position budget per optimizer update in the primary compute-matched panel: in the grouped phase at mean size 4, each update holds four times as many 1,024-token blocks as an NTP update, at 256 positions each. Log source-token batch sizes, because grouping increases raw tokens per update. Do not imply that all three constraints (raw tokens, latent positions, updates) are automatically satisfied across different resolutions.

Use learning-rate warmup and decay tied to the shared compute counter for the compute-matched panel. For the faithful TST reproduction, use its documented step-based schedule (Section 6.1). Save model/optimizer/scaler state, data cursor, RNG states, scorer identity, and cumulative compute in every checkpoint. Ensure resumed execution preserves data ordering and exact accounting.

Training loop:

```text
Read source blocks and budget state
Choose group count from resolution configuration
Partition into fixed/random/adaptive groups, or use singletons
Construct shifted input groups and target groups
Pool input embeddings and construct position IDs
Run causal transformer once per latent position
Compute sparse next-group cross-entropy
Accumulate globally normalized gradients (Section 4.4)
Apply clipping and optimizer update
Record source tokens, executed positions, compute and runtime
Evaluate ordinary NTP at fixed compute checkpoints
```

## 9. Controlled experimental comparisons

| Arm | Group allocation | Training objective | Purpose | Seeds |
|---|---|---|---|---|
| NTP | Singletons throughout | Standard next-token CE | Ordinary training reference | 3 (core) |
| TST-4 | Fixed groups of four, then singletons | Group CE | Main fixed baseline | 3 (core) |
| Random-exact | Length vector drawn uniformly from all valid vectors at $(T,K,S_{\max})$, then singletons | Group CE | Controls for variability without content adaptation | 3 (core) |
| Span-shuffled | Span-entropy partitioner on the scores of a different training block | Group CE | Main length-distribution control: same scores and partitioner, no alignment with the text | 3 (core) |
| Span-entropy | Causal entropy, feedback threshold, exact K | Group CE | Primary proposed method | 3 (core) |
| TST-2 | Fixed groups of two, then singletons | Group CE | Fixed superposition at mean size 2 | 1 (exploratory) |
| Span-surprise | Lagged surprise, exact K | Group CE | Alternative difficulty proxy | 1 (exploratory) |
| Span-repetition | Prefix repetition/novelty proxy, exact K | Group CE | Compression-inspired control | 1 (exploratory) |
| Random-hist | Randomly permuted lengths drawn from an independently estimated adaptive length histogram, constrained to exact T and K | Group CE | Secondary length-histogram control | 1 (exploratory) |
| TST-faithful | Section 6.1, with its paired NTP run | Bag CE (uniform) | Faithful reproduction of published TST | 1 (exploratory) |

**Random-exact.** Let $N(n,k)$ count length vectors of $k$ parts in $[1,S_{\max}]$ summing to $n$, with $N(0,0)=1$ and $N(n,k)=\sum_{s=1}^{S_{\max}}N(n-s,k-1)$. Draw $s_1$ with probability $N(T-s_1,K-1)/N(T,K)$ and continue on the remainder. Use exact integer or log-space counts. Seed each block's draw from the run seed and block index.

**Span-shuffled.** Apply the Span-entropy partitioner (same rule and gain) and quantile table unchanged, but feed it the score sequence of another training block chosen by a fixed, seeded derangement. Its length process matches Span-entropy in distribution, so it separates content alignment from the length distribution. Report actual length histograms and their divergence from Span-entropy for Span-shuffled, Random-exact, and Random-hist.

For Random-hist, collect feasible length vectors from an independent calibration set at each `(T,K,Smax)`, choose a vector independently of the current text, and permute its lengths. A stronger offline diagnostic randomizes each adaptive length vector on the same source block; it uses information from the full block and is not a causal control.

Exact T and K in every block avoid remainder confounding for TST. Mean size 4 is the primary ratio; mean size 2 appears only in exploratory arms.

### Run plan

1. **Pilot runs** (200M NTP-reference tokens, seed 0): NTP, TST-4, Random-exact, Span-entropy, plus the LR check (Section 8) and a second NTP seed at the reference peak LR 6e-4, run with the LR check, to measure the seed-to-seed noise floor. Check throughput, stability, recovery, accounting, and the required grouping diagnostics.
2. **Gate:** TST-4 must beat NTP on held-out NLL at matched compute by more than the measured NTP noise floor, with stable recovery and correct accounting. If it does not, report the result and stop before main runs. Stable recovery means that, at the first development evaluation after the grouped phase, each grouped arm's NLL is at most 0.10 nats above NTP seed 0. This margin is a stability check chosen before any pilot data, not a tuned threshold; the gate records the margin it used.
3. **Main runs** (~1B NTP-reference tokens): the five core arms at seeds 0, 1, 2 (15 runs); the exploratory arms at seed 0; the exploratory iso-data panel below.

### Primary endpoints

1. Ordinary held-out next-token negative log-likelihood at matched total training compute.
2. Total compute and measured runtime required to reach a prespecified ordinary validation-loss threshold.
3. Secondary: ordinary held-out next-token loss at matched raw-token exposure (iso-data panel).

The key H2 comparison is Span-entropy versus TST-4, Span-shuffled, and Random-exact, all with the same group count, source blocks, initialization, recovery rule, and optimizer updates. A win against NTP alone demonstrates neither intelligent allocation nor superiority to TST.

Treat the seed as the independent training replicate and pair seeds across arms. One-seed results are exploratory; do not use them to claim a reproducible advantage. Add more seeds if run-to-run variance prevents a meaningful conclusion. Avoid a full factorial sweep of all optional variants.

### Distinguishing more data from better allocation

Report three views separately:

- **IsoFLOPs (primary):** identical estimated backbone training compute; higher raw-token exposure is allowed. Scorer cost is reported separately (Section 10).
- **Iso-latent:** identical source blocks, latent sequence lengths, and update count across grouped methods. For grouped arms with equal $T$, $K$, and schedule, the compute-matched, step-matched, and iso-latent comparisons coincide by construction, so they need no separate runs.
- **Iso-data (secondary, exploratory):** identical ordered source-token exposure. Because the cosine schedule ends at each run's budget, this panel needs its own runs: TST-4, Span-shuffled, and Span-entropy at seed 0, labeled exploratory, each consuming the main NTP run's ~1B source tokens with the same schedule rule. The main NTP run is the reference. Report achieved loss and actual compute.

A grouped model may see more natural-language content per global position. With document-local 1,024-token blocks, NTP and grouped arms see the same raw source context; only latent length differs. These effects are part of the TST efficiency mechanism, not evidence for adaptive grouping. A latent-context-matched NTP control (256-token blocks) is optional and not in the core matrix.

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

The shared compute counter that drives the LR schedule and compute matching counts backbone and output-head work only. Scorer cost (fit, calibration, and score cache) is counted separately, as a one-time cost and as an amortized cost per run, and enters the H5 net-efficiency accounting.

Maintain separate counters for:

- Original source tokens consumed and unique source tokens.
- Valid input/target group positions and positions actually executed, including padding.
- Target tokens supervised, optimizer steps, batch sizes, and gradient accumulation.
- Estimated backbone and output-head FLOPs, scoring/preprocessing compute, and measured accelerator time.
- Peak allocated/reserved GPU memory, input pipeline time, wall time, and tokens per second.

Exact group counts make the main grouped comparison especially clean; secondary variable-length batching must report padding overhead. Cache score arrays as compact, versioned artifacts rather than recomputing per run. Use synchronized timing for microbenchmarks, explicit warmup, repeated trials, identical hardware and precision, and an actual end-to-end throughput measurement. Report recovery cost as part of total pretraining cost.

## 11. Evaluation

### 11.1 Language modeling

Evaluate every checkpoint in ordinary autoregressive mode, independent of its training grouping policy, using identical held-out token streams and document boundaries. Use two test streams: filtered test blocks built with the training filter (primary), and an unfiltered stream of all test documents in document-local windows of up to 1,024 targets, including short documents and tails. Report both for every endpoint. Compute NLL, perplexity $\exp(\mathrm{NLL})$, and optionally bits per byte using original UTF-8 byte counts and consistent treatment of special tokens. Plot loss against FLOPs, elapsed time, and raw tokens. Never compare grouped-objective perplexity directly with NTP perplexity.

Define a validation-loss threshold before final evaluation using development information and the conventional baseline. If a run never reaches it, report that fact rather than extrapolating an unobserved crossing. Interpolation between measured checkpoints can be reported explicitly with its uncertainty.

### 11.2 Resolution sensitivity

Use held-out token-level NLL slices for frequent versus rare tokens, scorer-entropy quantiles, punctuation/delimiters, numbers, and code-like syntax. Assign slices without using the evaluated model's own predictions to define them. Report both macro and token-weighted quantities and sample counts.

Construct independent minimal-pair and synthetic diagnostics for word-order sensitivity, subject–verb agreement, bracket matching, arithmetic operator order, and identifier binding. For minimal pairs, compare normalized likelihoods under a prespecified scoring rule; for generated solutions, use deterministic exact-match or execution-based evaluators. At ~35M parameters, these are controlled diagnostic tasks rather than evidence of broad reasoning capability. Report any near-chance or floor-limited result.

A secondary order-sensitivity analysis can compare teacher-forced loss on original versus locally permuted prefixes using a frozen reference checkpoint trained on the training corpus. Preserve targets and lengths; report the counterfactual construction and acknowledge that permutation may change syntax or semantics. This diagnostic does not require using a teacher in the main Span training pipeline and is not a causal per-token truth label.

### 11.3 Grouping diagnostics

Log group-length distributions, compression ratio, and boundary density by source category, plus the required forced-decision rate and group-size-by-block-position diagnostics (Section 5.3). Examine whether high-entropy regions actually receive shorter groups. Quantify how often high-score tokens are isolated, how much of the allocation comes from feasibility constraints, and whether mean pooling degrades gradient norms for long groups. Compare entropy, surprise, and repetition scores against held-out order-sensitivity diagnostics where practical.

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
│   ├── random_exact.yaml
│   ├── span_shuffled.yaml
│   ├── span_entropy.yaml
│   ├── pilot/
│   │   ├── phase_lr.yaml
│   │   ├── phase_arms.yaml
│   │   └── phase_noise.yaml
│   └── main/
│       └── phase_core.yaml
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
│       ├── pilot.py
│       └── plots.py
├── scripts/
│   ├── prepare_data.py
│   ├── fit_scorer.py
│   ├── partition_diagnostics.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_matrix.py
│   ├── select_lr.py
│   ├── pilot_gate.py
│   ├── throughput.py
│   └── reproduce.py
├── tests/
└── results/
```

Keep the codebase minimal. Use PyTorch and ordinary Python/NumPy data tooling; optionally use `datasets`, `tokenizers`, and `pyarrow` for data preparation. Use a locked dependency file and record the exact environment, PyTorch/CUDA versions, accelerator, and Git commit. Support a single GPU and standard DDP if available. A cluster submission wrapper may pass a config path and output directory without embedding experiment-specific logic in shell scripts.

Every experimental result should have a manifest containing resolved config, dataset revision and file hashes, tokenizer hash, scorer and grouping cache hashes, initialization seed, checkpoint hash, compute counters, GPU type, job identity, timestamps, and software versions. Cache keys must include all input and policy revisions. Keep raw metrics and structured logs; regenerate summary tables and plots programmatically. Never insert manually chosen performance values into result files.

### 12.1 Della execution

Training runs on Princeton's Della cluster.

- Create, edit, and delete files only under `/scratch/gpfs/JORDANAT/caleb/span`: repository copy (`span/span`, written by `slurm/sync.sh`), Python environment, caches, data, score caches, checkpoints, logs, and Slurm output (`span/logs`). Write nothing at the top level of `/scratch/gpfs/JORDANAT/caleb`, which holds other projects. Do not modify home-directory dotfiles, `~/.conda`, `~/.cache`, shared modules, or other users' files. Set `HF_HOME`, `TMPDIR`, `PIP_CACHE_DIR`, `CONDA_PKGS_DIRS`, and `XDG_CACHE_HOME` (and any logger directory) to subdirectories of that folder in every job script and shell.
- Compute nodes have no internet. Download the pinned dataset files, tokenizer inputs, and Python packages on a login or visualization node, into the scratch folder only. Jobs run offline (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`).
- Run all training and evaluation as Slurm jobs, never on login nodes. Run CPU data preparation (tokenizer training, tokenization, splits and deduplication, scorer fit and calibration, score caches) in CPU-only Slurm jobs.
- Request non-MIG 80 GB GPUs with `--constraint='nomig&gpu80'`. Run all paired arms of a comparison on one GPU type, and record GPU model, node, and driver in each manifest.
- Use `gpu-test` for smoke tests and `gpu-short` for training; checkpoint so each job fits its QOS time limit and resumes exactly. QOS limits and node counts can change; check `sinfo`, `shownodes`, and `checkquota` before submission.
- Scratch is not backed up. Every artifact must be reproducible from the Git commit, pinned inputs, and manifests.

## 13. Correctness tests

| Area | Required checks |
|---|---|
| Partitioning | Exactly K nonempty contiguous groups; full coverage; no overlaps; maximum size respected; deterministic policy; K=T and K=1 edge cases; exhaustive small cases (all T≤12, K≤6, Smax≤5) and random large cases for the feedback, budget, and fixed rules; forced-decision counter matches a brute-force count; feedback rule equals a scalar reference of its formula, equals the budget rule at gain 0, and on synthetic iid and AR(1) scores keeps the first-half group fraction within 0.50 ± 0.03 and the forced rate ≤ 0.10 where the budget rule does not; calibrated split rate at K/T matches K/T |
| Controls | Random-exact sampler matches the uniform distribution over enumerated valid length vectors on small cases; Span-shuffled never uses the current block's scores |
| Causality | Future-suffix modifications cannot change prior boundary decisions or logits at completed prefix groups; test scorer prefix invariance separately |
| Leakage | Scorer shard, calibration shard, training stream, development, and test sets are disjoint by document ID, content hash, and near-duplicate check; changing training-stream documents before fitting leaves the scorer artifact bit-identical; positive control: a scorer fit with the scored block included gives lower entropy at that block's once-seen contexts, so the test detects the leak it guards against |
| Pooling | Match explicit averages; correct handling of repeated IDs and masks; finite gradients; singleton equals embedding lookup |
| Loss | Match dense empirical-distribution CE; repeated tokens preserve multiplicity; padding contributes zero; singleton equals ordinary CE; NTP and grouped blocks supply T targets each; simulated DDP with 1, 2, and 4 ranks and gradient accumulation gives the same gradient as a single-process global mean |
| Alignment | BOS predicts first group; group j predicts group j+1; no current-target tokens in its input; no future target metadata passed to transformer |
| Attention | No cross-document or future-group attention; correct masks and RoPE positions; padded positions excluded from loss |
| Recovery | Singleton forward path matches NTP; optimizer state survives transition; checkpoint/resume preserves data cursor and budget |
| Accounting | Correct raw-token, group-position, update, padding, and compute counters on hand-checkable synthetic batches; scorer cost kept out of the shared compute counter |
| Reproducibility | Same configuration and seed reproduce partitions and deterministic CPU operations; document nondeterministic GPU kernels |

Run an end-to-end real-transformer smoke test on a tiny corpus that exercises both grouped and singleton training, checkpoint/resume, normal autoregressive generation, evaluation, and metric aggregation. Verify decreasing loss on a small overfit batch before launching expensive runs. Passing unit tests is not evidence of an empirical efficiency improvement.

## 14. Interpreting the possible outcomes

The implementation should support clear conclusions even if the adaptive method loses.

- **Span-entropy beats TST-4, Span-shuffled, and Random-exact:** evidence that content-dependent allocation adds value beyond compression and variable-length grouping.
- **Span-entropy beats TST-4 but not Span-shuffled:** variability or group-length distribution may be beneficial; intelligent boundaries are not established as the cause.
- **Grouped methods beat NTP but Span does not beat fixed TST:** the experiment supports superposition efficiency, not the proposed adaptive allocation advantage.
- **Grouped methods fail at this model scale:** report the small-scale limitation; inspect recovery adequacy, context and compute controls, and training stability rather than claiming TST is universally ineffective.
- **Span improves grouped loss but loses after recovery:** the auxiliary objective did not improve the final autoregressive model.
- **Span improves quality at matched positions but not total wall time:** a learning effect may exist without a practical efficiency advantage.
- **Entropy-based boundaries fail:** uncertainty may be a poor proxy for ordering sensitivity or marginal learning value. Do not assume a different scorer must succeed.

The desired deliverable is a reproducible transformer pretraining implementation and an evidence-backed characterization of how the placement of computational positions affects learning. The strongest practical result would be lower total training compute or runtime at matched final NTP quality, with the same inference architecture. No specific speedup or quality gain is guaranteed.

## References

1. Peng, B., Gigant, T., & Quesnelle, J. (2026). *Efficient Pre-Training with Token Superposition.* [arXiv:2605.06546](https://arxiv.org/abs/2605.06546). [Research explanation](https://nousresearch.com/token-superposition).
2. Nawrot et al. (2023). *Efficient Transformers with Dynamic Token Pooling.* ACL. [ACL Anthology](https://aclanthology.org/2023.acl-long.353/); [arXiv:2211.09761](https://arxiv.org/abs/2211.09761).
3. Pagnoni et al. (2025). *Byte Latent Transformer: Patches Scale Better Than Tokens.* ACL. [ACL Anthology](https://aclanthology.org/2025.acl-long.453/); [arXiv:2412.09871](https://arxiv.org/abs/2412.09871).
4. Gloeckle et al. (2024). *Better & Faster Large Language Models via Multi-token Prediction.* ICML. [PMLR 235](https://proceedings.mlr.press/v235/gloeckle24a.html); [arXiv:2404.19737](https://arxiv.org/abs/2404.19737).
5. *Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models* (2026). [arXiv:2605.09630](https://arxiv.org/abs/2605.09630).
6. *When the next byte's type is fixed: why entropy patching skips computed values under tight budgets* (2026, v2; v1 had a different title and claims). [arXiv:2610.22100v2](https://arxiv.org/abs/2610.22100v2).
7. Hugging Face. *FineWeb-Edu dataset*, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. [Dataset card and configuration](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
8. Shao, C., Meng, F., & Zhou, J. (2025). *Beyond Next Token Prediction: Patch-Level Training for Large Language Models.* ICLR. [arXiv:2407.12665](https://arxiv.org/abs/2407.12665); [code](https://github.com/shaochenze/PatchTrain).
9. Hwang, S., Wang, B., & Gu, A. (2025). *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling.* [arXiv:2507.07955](https://arxiv.org/abs/2507.07955). Bibliographic details not yet checked against the source.
10. *AdaMTP* (2026). [arXiv:2608.00434](https://arxiv.org/abs/2608.00434). Authors and full title not yet checked against the source.

The TST description in this document is checked against the paper PDF (code listings in Appendix A; hyperparameters in Section 4 and Appendix B) and the research explanation; the paper does not state position IDs, weight decay, or gradient clipping. No official TST code was found. The adaptive algorithm, exact-budget constraints, default configuration, and evaluation protocol in this document are proposed Span design choices, not methods or results attributed to the cited papers.

## Changes from v1

- Partitioning: budget-aware causal quantile threshold is the primary rule; the fixed threshold is an ablation; the redundant $b<K$ clause is removed; forced-decision rate and group size by block position are required diagnostics.
- Scorer: fit on a held-apart scorer shard and calibrated on a separate held-apart calibration shard (100M and 10M tokens); leakage safeguard and leakage test added.
- Loss: explicit DDP normalization rule; NTP and grouped blocks both have $T$ targets; `max_context` 1025 → 1024.
- Budget: main runs ~1B NTP-reference source tokens (was 200M); pilot runs 200M; no repeated data; grouped arms consume ~1.9× (size 4) or ~1.3× (size 2) the NTP source tokens.
- Arms: five core arms × 3 seeds; TST-2, Span-surprise, Span-repetition, Random-hist, and TST-faithful (with its paired NTP run) at 1 seed; Random-exact defined as uniform via DP counting; Span-shuffled defined and made the main length-distribution control; $S_{\max}=2\times$ mean size.
- Run plan: pilot LR check with a per-arm-family selection rule, second NTP pilot seed for the noise floor, explicit H1 gate.
- Panels: IsoFLOPs uses backbone compute with scorer cost separate; compute, step, and iso-latent panels coincide for grouped arms; iso-data is a secondary, exploratory panel with its own runs (TST-4, Span-shuffled, Span-entropy, seed 0).
- Data: document-local full 1,024-token blocks with one filter for all arms, justified by FineWeb-Edu document length; unfiltered held-out evaluation; dataset revision pinned.
- TST: faithful reproduction defined (Section 6.1), with its paired NTP run and EOS-separated packing labeled as an assumption; deviations listed (Section 6.2).
- Related work: added Patch-Level Training, H-Net, and AdaMTP (the last two marked for a bibliographic check); 2610.22100 updated to v2 with a weaker role; Nous URL changed to `.com`; the note that the full paper was not retrievable is removed.
- Della execution section added (Section 12.1); correctness tests extended for controls, leakage, and DDP.
- Partitioning: the feedback threshold replaces the budget-aware threshold as the primary rule, because the budget rule spends its budget early when $S_{\max}$ forces splits (real-score gate failed: first-half group fraction 0.579, forced rate 0.207); the budget and fixed thresholds are ablations; Span-shuffled uses the same rule and gain; forced-decision counts by position, split into forced splits and appends, are required diagnostics.

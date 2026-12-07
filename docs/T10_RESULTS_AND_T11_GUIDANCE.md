# T10 results and T11 guidance — a learned tie-break for the late-stage regulator

> **Revised 2026-12-07 after discussion with the user.** T11 is now the learned tie-break (§3 onward). The depletion-ceiling basis of the first version of this document and the exact post-pick LP bound are both dropped.

> **Date:** 2026-12-07 · **Guide:** Claude · **Executor:** Codex · **Decision owner:** the user
>
> **Upstream:** [T10_LATE_STAGE_REGULATION.md](T10_LATE_STAGE_REGULATION.md) (design and gates), [T10_LATE_STAGE_EXECUTION.md](T10_LATE_STAGE_EXECUTION.md) (Codex's implementation, commit `23409f5`).
>
> **Standing constraints (unchanged):** one greedy trajectory at inference; seed 1234; checkpoints selected on synthetic validation only; Chu never used to choose anything; no ranking supervision, no lookahead teacher, no exact-solver guidance, no new exact computation; `results/`, `runs/`, `checkpoints/`, `cache/` stay out of git; Python is `D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe`; docs and code in separate commits.

Evidence grades: A = read from source or raw results, B = offline analysis without a controlled run, C = hypothesis.

---

## 0. Summary

1. **The switch works and is free.** The late stage is 12–17 steps in every class, and replacing the controller by K\* before it changes nothing. Training takes 8.9 h instead of 19.3 h.
2. **The certified loss-to-go signal is not measurably effective.** It fails the pre-registered gates G2 and G3. Its selection-free validation plateau is identical to the control signal (0.570 against 0.572).
3. **Three different learning signals now converge to the same policy and the same plateau.** The learning signal is not the binding constraint on this interface.
4. **The binding constraint is what the regulator can act on.** At 77% of the known wrong picks the five bases report zero certified cost for the chosen item, and the scores of the top candidates are tied to within 0.003 item profits while a wrong pick costs 0.09.
5. **T11 lets the network itself discriminate among the near-tied candidates.** In the tight regime only, an attention head gives each item a bounded preference that can reorder items whose certified scores lie within 0.02 item profits of the leader. Outside that band the certificates decide. No new basis, no extra LP work, no labels. One training run, three evaluations.

---

## 1. T10 results

Sources: `results/t10_switch_check/`, `results/t10_late_cert_best/`, `results/t10_late_cert_last/`, `results/t10_late_pg_best/`, `runs/t10_late_cert_s1234/`, `runs/t10_late_pg_s1234/`. One greedy trajectory, seed 1234. Grade A.

### 1.1 Gap to best known (%)

| Class | K\* | T9-A | T9-A + switch | T10-pg | **T10-cert** | T10-cert last | A (v6) | B (v6) | L_v6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chu M5 (90) | 0.457 | 0.228 | 0.228 | 0.195 | 0.209 | 0.207 | 0.296 | 0.299 | 0.254 |
| Chu M10 (90) | 0.621 | 0.461 | 0.461 | 0.479 | 0.448 | 0.487 | 0.422 | 0.431 | 0.365 |
| Chu M30 (90) | 1.001 | 0.766 | 0.765 | 0.757 | 0.691 | 0.687 | 0.594 | 0.548 | n/a |
| **Chu 270** | 0.693 | 0.485 | 0.485 | 0.477 | **0.449** | 0.460 | 0.437 | 0.426 | n/a |
| Chu 180 | 0.539 | 0.345 | 0.345 | 0.337 | 0.329 | 0.347 | 0.359 | 0.365 | 0.310 |
| Synthetic 128 | 0.983 | 0.558 | 0.558 | 0.516 | 0.527 | 0.557 | 0.524 | 0.505 | 0.480 |
| Worst Chu instance | 5.13 | 6.26 | 6.26 | 2.98 | 2.56 | 3.72 | 2.16 | 2.37 | — |

Checkpoints are "best" unless marked. Synthetic 128 is the selection set, so its best-checkpoint entries are selected minima.

- T10-cert is statistically tied with the rich-dictionary arm A on Chu 270 (+0.012 pp, p = 0.88) and with L_v6 on its 180 (+0.019 pp, p = 0.66).
- The 6.26% outlier of T9-A (Chu id 185) is 2.0% in both T10 arms.
- Inference on Chu 270: 2.02 s per instance (T9-A 2.65 s, A 7.42 s).

### 1.2 Contributions, separated

| Step | What changes | Chu 270 (pp) | Wins / ties / losses | p | Synthetic (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Switch at inference (T9-A → T9-A + switch) | K\* before the last ~14 steps, same weights | −0.0004 | 20 / 235 / 15 | 0.74 | 0.000 (128 ties) |
| Late-only training (T9-A + switch → T10-pg) | Samples and gradient only in the late stage | −0.008 | 107 / 84 / 79 | 0.22 | −0.042 (p = 0.24) |
| Certified credit (T10-pg → T10-cert) | Per-step LP-bound loss-to-go instead of late return | −0.028 | 105 / 80 / 85 | 0.16 | +0.010 (p = 0.65) |
| **Total (T9-A → T10-cert), best checkpoints** | | **−0.036** | 105 / 97 / 68 | 0.005 | −0.031 (p = 0.27) |
| Total, last checkpoints | | −0.015 | 99 / 84 / 87 | 0.60 | −0.030 (p = 0.10) |

Noise floor for these comparisons: two checkpoints of the *same* run differ by 0.010 pp on Chu 270 with a standard error of 0.013–0.015 (T10-cert best against last; T9-A best against last). Differences below about 0.04 pp cannot be resolved by one seed and one checkpoint.

Selection-free comparison (mean validation gap over the 31 evaluations at updates 1000–2500):

| Run | Plateau mean | SE | Selected minimum |
| --- | ---: | ---: | ---: |
| T10-cert | 0.570 | 0.006 | 0.527 |
| T10-pg | 0.572 | 0.005 | 0.516 |
| T9-A (7 evaluations, batch 32) | 0.647 | — | 0.558 |

Verdicts against the gates fixed in the T10 guidance:

| Gate | Requirement | Result | Verdict |
| --- | --- | --- | --- |
| G1 | Late length p10 ≥ 10, median ≤ 24; switch costs ≤ 0.05 pp | 12–17 steps in all 11 classes; 0.000 pp | Passed |
| G2 | T10-cert beats T9-A by ≥ 0.05 pp, p < 0.05 | −0.036 pp, p = 0.005 | Not met (size) |
| G3 | T10-cert beats T10-pg by ≥ 0.03 pp, p < 0.05 | −0.028 pp, p = 0.16 | Not met |

Reading:

- **Regime switch:** neutral on quality, a clear gain in cost. Training: 8.9 h at batch 64 throughout with 2.56 M trajectories, against 19.3 h at batch 32 with 1.41 M. The validation plateau is lower and steadier than T9-A's, which reached 0.80 and 0.77 late in training; T9-A has too few evaluations for a test.
- **Learning signal:** no measurable effect. The Chu difference to the control is inside the checkpoint noise, the synthetic difference has the opposite sign, and the plateaus coincide.
- **Total:** a small improvement over T9-A (0.036 pp on best checkpoints, not confirmed on last checkpoints), most of it on M = 30.

### 1.3 What the regulator learned

Both T10 runs end with nearly the same training-time weights as T9-A: (sur, reg, blk, fill, pair) ≈ (0.52, 0.32, 0.000, 0.05, 0.11), the temperature at its lower bound from update 150, sampled loss-to-go falling from 1.09 to 0.74 item profits.

Mean weights by steps from the end (Chu 270):

| Steps from end | T9-A + switch: π_sur / π_fill / π_pair | T10-pg | T10-cert |
| --- | ---: | ---: | ---: |
| 6–15 | 0.56 / 0.02 / 0.14 | 0.56 / 0.03 / 0.11 | 0.53 / 0.02 / 0.10 |
| 3–5 | 0.56 / 0.02 / 0.14 | 0.55 / 0.04 / 0.12 | 0.53 / 0.02 / 0.11 |
| 1–2 | 0.54 / 0.08 / 0.13 | 0.42 / 0.14 / 0.18 | 0.46 / 0.09 / 0.14 |
| 0 (last pick) | 0.48 / 0.20 / 0.12 | 0.28 / 0.30 / 0.23 | 0.34 / 0.24 / 0.17 |

Loss against the LP bound by steps from the end (Chu 270, % of reference):

| Steps from end | T9-A + switch | T10-pg | T10-cert |
| --- | ---: | ---: | ---: |
| 0 | 0.359 | 0.293 | 0.325 |
| 1–2 | 0.514 | 0.535 | 0.502 |
| 3–5 | 0.100 | 0.119 | 0.100 |
| 6–15 | 0.034 | 0.053 | 0.045 |
| Total | 1.008 | 1.000 | 0.973 |

The regulator learned one thing: a schedule on the remaining horizon that moves from reduced cost toward profit and best partner in the last one to three picks. That is the terminal rule the family provably contains (P3). Late training made the swing larger, and the whole gain is at the last pick. **From 1 to 15 steps before the end, where about 95% of the exactly measured wrong-pick regret sits (T10-0 census), the loss did not change** (0.648 before, 0.647 after for T10-cert), and from 3 steps before the end backward θ is constant.

---

## 2. Why three signals reach the same plateau

Full-episode return (T9-A), late-stage return (T10-pg) and per-step certified loss-to-go (T10-cert) differ in variance and in credit assignment. They give the same weights, the same schedule and the same plateau. T8 already showed the same for PPO + GAE + ranking against plain PG on the rich dictionary. So the signal is not what limits the result.

The following is an offline analysis of the 230 instances whose late states were labelled exactly during T10-0 (`results/t10_census_retry_300s/`: 127 synthetic, 103 Chu, almost all N = 100). No new exact computation was done. T9-A trajectories were replayed and its scores recomputed (2,907 of 2,909 picks reproduced): 709 wrong picks with a known set of optimal items, 2,160 picks known to be optimal. Grade B.

**(a) The certificate is blind at the wrong picks.** For 544 of 709 wrong picks (77%) the chosen item has `reg = 0` and `blk = 0`: the same-dual bound (I2) says the pick costs nothing. The loss appears only when the duals are re-solved after the pick. No weighting of terms that are all zero can avoid it.

**(b) The top candidates are tied.** The median margin between the best and second-best score is 0.003 item profits. At a wrong pick the best optimal item is 0.004 behind. The regret of a wrong pick is 0.09. The decisions that matter are made on differences thirty times smaller than their consequences.

**(c) Therefore θ can only "point", and pointing is not valuation.** Adding pure noise to the score with a small weight changes 26–49% of the picks and "fixes" 18–27% of the regret by chance. This is the control for everything below, and it corrects a statement in the T10 guidance: the figure "83–86% of wrong picks are fixable by some θ" measured this pointing power, not learnability. The T9 dictionary decision had already found that such ceilings measure the dimension of the family.

**(d) What separates wrong from right picks.** The wrongly chosen item, compared with the best-scored optimal item in the same state, has a larger LP surplus (+1.36 within-state SD, t = 9.3) and a larger load on the remaining capacity (+0.33 SD, t = 6.5). It is an LP-attractive, heavy item. This matches the T10 finding that the optimum ends with less priced slack by skipping LP-attractive items.

**(e) Which transparent quantity carries that information.** Each candidate quantity was added to the T9-A score with a constant weight μ. Entries are *share of wrong-pick regret fixed / share of known-optimal picks changed*. A changed optimal pick is not necessarily a worse pick, since several items are usually optimal; the noise row shows what chance alone gives.

| Quantity added to the score | μ = 0.02 | μ = 0.05 | μ = 0.1 | μ = 0.2 |
| --- | ---: | ---: | ---: | ---: |
| Noise of the same spread (control) | 18 / 26 | 26 / 47 | 28 / 64 | 26 / 78 |
| Same-dual bound, −reg − blk (already in the dictionary) | 0 / 0 | 1 / 1 | 2 / 1 | 3 / 1 |
| LP duals priced higher, −fill | 27 / 32 | 36 / 55 | 33 / 72 | 28 / 86 |
| Post-pick ceiling with the current LP duals as surrogate multipliers | 3 / 1 | 3 / 2 | 5 / 2 | 6 / 3 |
| **Post-pick ceiling with depletion prices (LP-free)** | 16 / 10 | 31 / 21 | 38 / 32 | 45 / 45 |
| Exact residual LP bound after the pick (top 8 candidates only) | 12 / 2 | 21 / 3 | 23 / 5 | 28 / 7 |

The last row re-ranks only the top 8 candidates; the matching noise control for that restriction is 9 / 13, 20 / 25, 25 / 39, 31 / 54.

By number of resources, depletion-priced ceiling against noise:

| M | Wrong picks | μ = 0.05: ceiling | noise | μ = 0.1: ceiling | noise |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 361 | 27 / 26 | 23 / 50 | 33 / 38 | 26 / 65 |
| 10 | 310 | 33 / 17 | 26 / 46 | 38 / 28 | 25 / 65 |
| 30 | 38 | 38 / 8 | 39 / 34 | 60 / 15 | 52 / 52 |

- Anything built on the **current LP duals** is uninformative: pricing them higher equals noise, and a tighter ceiling computed with them fixes nothing. Tightness of the bound is not what matters.
- What matters is **pricing every resource by its scarcity after the pick**. Per changed pick, the LP-free ceiling fixes about twice as much regret as noise at M = 5 and three to four times as much at M = 10 and 30.
- This fits the state of the duals: the share of resources with a non-zero LP price in late states is 92–100% for M = 5, 96–98% for M = 10 (70% in the last three steps) and 55–65% for M = 30 (32% in the last three steps). Where the LP prices few resources, it cannot see which one becomes the next bottleneck. T7 named this "the bottleneck moves during construction".
- The exact LP bound after the pick is the most precise quantity (seven to nine times its noise control per changed pick). It is one-step lookahead by LP re-solve, which is the step-by-step LP reasoning the user does not want. Neither ceiling is used in T11.

Limits of this analysis: N = 100 almost throughout, only 38 wrong picks for M = 30, T9-A trajectories, a constant weight chosen in hindsight, and no measurement of harm at the changed picks. It shows that the information needed to separate the candidates lies in what happens to the remaining capacity after the pick. It does not predict the size of any gain.

**(f) How wide a near-tie is.** At the wrong picks, the gap between the certificate's leader and the best-scored optimal item, and what a band of that width around the leader contains (about 60 items are feasible):

| Band below the leader (item profits) | Wrong-pick regret with an optimal item inside: Chu / synthetic | Items inside, median (p90): Chu / synthetic | Optimal items inside at a wrong pick, mean |
| ---: | ---: | ---: | ---: |
| 0.005 | 60% / 56% | 2 (5) / 2 (4) | 1.2 / 0.9 |
| 0.01 | 84% / 74% | 4 (11) / 3 (8) | 2.6 / 2.0 |
| **0.02** | **94% / 88%** | **8 (22) / 6 (16)** | **4.5 / 3.6** |
| 0.04 | 98% / 96% | 21 (41) / 17 (26) | 6.1 / 5.5 |

The gap itself: median 0.003 / 0.005, p90 0.015 / 0.020, p95 0.022 / 0.029. So a wrong pick is typically a choice among six to eight contenders of which about four would have been right, and the leader is not one of them. The certificates cannot tell these apart. Which of them pack well with what is left is a question about item combinations, which is what item-to-item attention is for.

---

## 3. Decisions taken with the user on 2026-12-07

1. **The rule "no item-level learned output" is relaxed.** In the tight regime the network may express a preference among items. T11 uses the bounded, tie-break-only form below so that one mechanism is tested alone. The user allows removing the bound later; that is a follow-up, not part of T11.
2. **No depletion-ceiling basis and no post-pick LP bound.** The dictionary stays at five bases. The amount of LP work per step does not change.
3. **The model must learn the discrimination itself**, from its own sampled late-stage trajectories, without labels, ranking losses, lookahead teachers or solvers.

What the method claims after this change: *LP certificates decide wherever they can separate the candidates; in the last dozen steps a learned item-level policy arbitrates among candidates the certificates leave within a stated band.* The research-programme documents that state the old rule (I-2, B-2) are the user's to update; Codex does not edit them.

**Relation to NNDREA** (Tian et al., IEEE TEVC 29(6), 2025; `Papers/`). That method maps each item's own features through one shared network with a single hidden layer of four neurons to its binary variable, and searches the few dozen weights per instance with an evolutionary algorithm, without training. It supports the premise that most binary decisions follow from a low-dimensional shared function of per-item features, which is what K\* does here for all but the last dozen steps. It also states the limit of that premise: where the optimal value is not determined by an item's own features the outputs degrade, and items with equal features cannot be separated, which the authors resolve by random perturbation. The paper argues against attention for its own setting (millions of variables, per-instance search, comparison with evolutionary algorithms). It is therefore support for the low-dimensional part of this project, not for the attention part. The attention part has to earn its place where NNDREA uses a random perturbation: in the ties. T11 tests exactly that.

---

## 4. T11 design

One change relative to T10-cert, which is the control: a tie-break head in the tight regime. Switch (H = 16), prefix constant K\*, the five bases, the five-weight θ and its temperature, signal `late_cert`, optimiser, data, budget and validation protocol are unchanged.

### 4.1 The tie-break

In a tight state $s$ with feasible set $\mathcal F$:

| Symbol | Definition |
| --- | --- |
| $S_i$ | Certified score of item $i$: the five bases weighted by the controller's θ, exactly as in T10 |
| $m_i = \max_{k\in\mathcal F} S_k - S_i$ | Margin of $i$ behind the certificate's leader |
| $\varepsilon = 0.02$ | Band width in item profits (config); $\beta = \varepsilon/2$ |
| $\mathcal C(s) = \lbrace i\in\mathcal F : m_i < \varepsilon\rbrace$ | Contenders |
| $g_i\in\mathbb R$ | Output of the tie-break head for item $i$ (§4.2) |
| $\delta_i = \beta\tanh(g_i)$ | Learned preference, bounded by $\beta$ |

$$
\Pr(i\mid s)=\underset{i\in\mathcal F(s)}{\operatorname{softmax}}\Bigl(\frac{S_i+\delta_i}{\tau}\Bigr).
$$

In the loose regime nothing changes: K\*, no head, no δ.

| Property | Statement |
| --- | --- |
| T1 (certificates decide outside the band) | The greedy pick is always a contender. For $m_i \ge \varepsilon$: $S_i+\delta_i < S_{\max}-\beta < S_{\text{leader}}+\delta_{\text{leader}}$. |
| T2 (start) | The last layer of the head is zero-initialised, so δ = 0 and an untrained model is exactly K\*; a T10 model with a zero head is exactly T10. |
| T3 (size) | The head is shared across items and reads tokens of any N and M. θ remains five weights and a temperature. |
| T4 (cost) | No LP solve, no new basis. One attention layer and one small MLP per late step. |

Why 0.02: on the labelled late states a band of 0.02 holds an optimal item for 88% (synthetic) and 94% (Chu) of the wrong-pick regret and contains a median of six to eight items (§2 f). The value is the round number supported by the synthetic figure; it is fixed here and not tuned on any gap. For scale, the regret of one wrong pick is about 0.09.

### 4.2 The head

Inputs, all from the forward pass that already produces θ:

- item tokens $x\in\mathbb R^{B\times N\times d}$ and the context $ctx\in\mathbb R^{B\times d}$ returned by `StrategyController.representation`;
- two certificate features per item, detached: $\min(m_i/\varepsilon, 2)/2$ and the contender flag $[m_i<\varepsilon]$ (zero for infeasible items).

Computation:

```python
u = x + self.mark(features)                       # Linear(2, d)
keys = band | ~band.any(1, keepdim=True)          # never a fully masked row
u = u + self.attn(self.ln(u), self.ln(u), keys[:, None, None, :])   # MultiHeadAttention(d, num_heads)
g = self.out(torch.cat((u, ctx[:, None].expand(-1, u.shape[1], -1)), -1)).squeeze(-1)
# self.out = Linear(2d, d) -> GELU -> Linear(d, 1); last layer weight and bias zero
```

- Every item reads the contenders only. The tokens already carry item-to-item and item-to-resource context from the controller blocks; what they cannot know is who the contenders are, because that depends on θ, which the same pass produces. The features and the attention over contenders supply it.
- Run the head in float32 with autocast disabled, as `read_head` does.
- About 0.1 M parameters next to an 8 M model.

### 4.3 Training

Unchanged recipe: one K\* greedy pass to each instance's switch state, 16 sampled continuations from it, `late_cert` advantage, entropy coefficient 0.01, AdamW 1e-4, clip 1.0, 2,500 updates, batch 64, validation every 50 updates, seed 1234. The sampling policy is the softmax above, so the head is explored and trained by the same REINFORCE loop as θ. Gradient reaches the head, the tokens and the encoder through δ, and θ through $S$; the margin features are detached.

### 4.4 Evidence for and against (stated so the result can be read against it)

- For: the band contains a right item for about 90% of the late regret, and about a third of sampled continuations already beat the greedy one during T10 training, so better late choices exist in the samples and the five-weight policy cannot absorb them.
- Against: an unbounded item-level residual in the earlier project changed greedy by −0.013 pp (not significant). That residual acted over the whole episode and was trained on full-episode return.
- No effect size is predicted.

---

## 5. Code changes

Everything is behind `ModelConfig.cert_tie_break` (default `False`). With the flag off, all T9 and T10 paths, tests and checkpoints behave as now.

### 5.1 `mkp_config.py`

- `ModelConfig.cert_tie_break: bool = False`
- `ModelConfig.cert_tie_band: float = 0.02` (ε; must be positive).

### 5.2 `mkp_cert_model.py`

**(a) `TieBreakHead(nn.Module)`** as in §4.2, with `forward(x, ctx, margin, band) -> g` of shape `[B, N]`. `margin` is the raw margin; the head scales and clips it.

**(b) `CertActor`.** `core` additionally returns the item tokens and the context from `self.controller.representation` (four outputs through `checkpoint`). `forward(state, tokens=False)` returns `CertTheta` as now, or `(CertTheta, x, ctx)` when `tokens=True`.

**(c) `CertPolicy`.**

- `__init__`: if `cert_tie_break`, require `cert_late_horizon > 0` (raise otherwise), create `self.tie = TieBreakHead(cfg.model)` and `self.tie_enabled = True`.
- New helper used by both rollout paths:

```python
def assemble(self, state, theta, x, ctx, apply):       # apply: [B] bool, rows where the tie-break acts
    base = self.decoder(state, theta)                   # unchanged CertDecoder
    if not (self.cfg.model.cert_tie_break and self.tie_enabled and bool(apply.any())):
        return base
    owners, items, scores = base.owners, base.items, base.score_terms['score']
    dense = scores.new_full(state.profits.shape, float('-inf')); dense[owners, items] = scores
    margin = (dense.amax(-1, keepdim=True) - dense).masked_fill(~state.feasible, 0.)
    eps = self.cfg.model.cert_tie_band
    band = state.feasible & (margin < eps)
    g = self.tie(x, ctx, margin.detach(), band)
    delta = 0.5 * eps * torch.tanh(g[owners, items]) * apply[owners]
    return CandidatePolicy(owners, items, (scores + delta) / theta.temperature[owners], len(state.profits),
                           score_terms={**base.score_terms, 'delta': delta, 'margin': margin[owners, items],
                                        'band': band[owners, items]})
```

- `policy(state)`: flag on → `theta, x, ctx = self.actor(state, tokens=True)` and `assemble(..., apply=all rows)`; flag off → as now.
- Switched `episode`: when some row is tight, take `learned, x, ctx` from the actor, mix θ with `torch.where` as now, and build the policy with `assemble(state, theta, x, ctx, apply=tight)`. When no row is tight, the decoder alone as now.
- `late_rollouts` already goes through `policy(state)`.
- Per-step diagnostics without gradient, in both paths, for rows where the tie-break acts: `override` = [greedy pick of the assembled policy ≠ greedy pick of `base`], `band_size` = number of contenders, `delta_abs` = mean of $\lvert\delta\rvert/\beta$ over contenders. Return their means over active late steps as `tie_override`, `tie_band_size`, `tie_delta` (floats); in `episode` with `return_trace`, add `override`, `band_size` and the picked item's `delta/β` to each trace entry.

### 5.3 `mkp_t8_train.py`

- Log `tie_override`, `tie_band_size`, `tie_delta` from the rollout output with the same fraction weighting as the other statistics.
- The `recipe` entry of `meta.json` records `tie_break: true` and the band.
- Checkpoint schema unchanged (`LATE_SCHEMA`); the config carries the flag.

### 5.4 `scripts/run_t10.py`

- New flag `--tie_break`: `cfg.model.cert_tie_break = True`, run name `t11_tie_<signal>_s1234`, config file named after it.

### 5.5 `scripts/eval_t10.py`, `scripts/t9_report.py`, `scripts/t11_summary.py`

- `--control_rows PATH --control_arm NAME` (optional): load the rows of arm NAME from a previous `eval_t10.py` output with the same checks as `historical_rows` (complete, same tag, same reference and calibration hashes, full coverage); append them to the baselines and NAME to the controls.
- `--no_tie_break`: set `model.executor_engine.tie_enabled = False` after loading. Same checkpoint, certificates only.
- Trace rows carry `override`, `band_size`, `delta_pick` when present.
- Three more tables for the learned arm, by dataset, M (and all) and steps from the end in buckets 0, 1–2, 3–5, 6–10, 11+: `late_theta.csv` (mean weights over tight steps), `late_loss.csv` (own regret, blocked regret, dual re-optimisation gain and their sum, % of reference, mean per instance), `late_tie.csv` (override rate, mean band size, mean `delta_pick`).
- `scripts/t11_summary.py` (new, read-only): prints the readings of §7 from the evaluation directories and the two training logs.
- `t9_report.plot_training`: also plot `tie_override` and `tie_delta` when the log has them.

---

## 6. Tests

One new file, two cases, small `cert` model as in `tests/test_t10_late.py`, with the horizon small enough that the fixture has both regimes.

1. **Start.** Flag on, fresh model: δ is identically zero; the switched greedy solution equals the one with `theta_override='fixed'`.
2. **Band and consistency.** After `normal_` on the last layer of the tie head and on the cert head weight, on a batch of at least two instances with different switch steps:
   - every late greedy pick has margin < ε, and $\lvert\delta\rvert\le\beta$ everywhere;
   - `late_start` + greedy `late_rollouts` reproduce the switched greedy `episode` (profit, sequence, late and prefix steps);
   - with `tie_enabled = False` every late pick is the certificate's leader;
   - from a zero-initialised head, one sampled `late_rollouts` + `late_loss` backward gives a finite, non-zero gradient on the head's last-layer weight.

Run the existing suites once.

---

## 7. Runs and reading

Codex: the two tests, the existing suites, and one timing check (two updates at M = 10, N = 100, batch 64, with and without `--tie_break`; report the ratio; if above 1.5, report before the user starts).

User, from the project root (output directories must not exist):

```powershell
$py = 'D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe'

# 1. Train (T10-cert took 8.9 h; the budget rule at update 250 is unchanged).
& $py scripts/run_t10.py --train --decision cert --signal late_cert --tie_break `
    --accept-void-ceiling docs/T9_DICTIONARY_DECISION.md --lp_backend cuda_graph --cuda_device 0 `
    --dictionary results/t9_dictionary --measure results/t9_measure --output results/t11_configs

# 2. Best and last checkpoints against the matching T10-cert checkpoints.
& $py scripts/eval_t10.py --checkpoint checkpoints/t11_tie_late_cert_s1234/best.pt --tag best --label T11-tie `
    --control_rows results/t10_late_cert_best/rows.jsonl --control_arm T10-cert `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t11_tie_best
& $py scripts/eval_t10.py --checkpoint checkpoints/t11_tie_late_cert_s1234/last.pt --tag last --label T11-tie `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --control_rows results/t10_late_cert_last/rows.jsonl --control_arm T10-cert `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t11_tie_last

# 3. Same best checkpoint with the tie-break switched off (inference only).
& $py scripts/eval_t10.py --checkpoint checkpoints/t11_tie_late_cert_s1234/best.pt --tag best --label T11-tie-off `
    --no_tie_break --arms learned `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t11_tie_off_best

# 4. Curves and readings.
& $py scripts/t9_report.py --run runs/t11_tie_late_cert_s1234 --output results/t11_training_curves
& $py scripts/t11_summary.py
```

Readings, fixed now. R1 and R2 are chosen to depend less on checkpoint selection than a best-against-best comparison.

| Reading | Definition | T10-cert | Met if |
| --- | --- | ---: | --- |
| R1 (validation plateau) | Mean validation gap over the 31 evaluations at updates 1000–2500 | 0.570 (SE 0.006) | ≤ 0.540 |
| R2 (Chu 270) | Per instance, the mean of the best- and last-checkpoint gaps, paired against the same quantity for T10-cert | 0.455 | Lower by ≥ 0.03 pp, Wilcoxon p < 0.05 |
| R3 (attribution) | T11-tie against T11-tie-off on Chu 270, same checkpoint, paired | — | T11-tie lower, p < 0.05 |

| Outcome | Reading | Next |
| --- | --- | --- |
| R1, R2 and R3 met | The network discriminates among certified near-ties and the gain is the tie-break's | The tie-break is adopted. Follow-ups for the user to order: widen or remove the band; M = 30 in training; the head without attention as a control |
| R1 and R2 met, R3 not | The gain came through θ or the encoder, not through item-level preference | Report. The claim about discrimination is not supported |
| One of R1, R2 met | Indeterminate at one seed | Report with `late_tie.csv` and `late_loss.csv`. No extra run before the user decides |
| Neither, override rate ≥ 5% of late steps | The head acts but does not pick better: late REINFORCE does not find the right contender | Negative result for this signal on an item-level head. Report the override rate by steps from the end |
| Neither, override rate < 1% | The head stayed near zero | Report `tie_delta` and its curve. No change of recipe without the user |

Also report, without thresholds: the override rate and band size by steps from the end; the loss against the LP bound 1–5 steps before the end (T10-cert: 0.60 of the 0.973 total); Chu M = 5 / 10 / 30 means; the worst instance; the update-0 validation gap (must equal K\*, 0.9825).

---

## 8. Not part of T11

| Item | Status |
| --- | --- |
| Depletion-ceiling basis, post-pick LP bound, any new basis or LP solve | Dropped (§3). |
| Unbounded item-level output, wider band | Allowed by the user as a follow-up; kept out so that T11 tests one thing. |
| Ranking losses, counterfactual continuations, lookahead teachers, exact labels | Excluded by the user. |
| Further learning-signal variants on the five weights alone | Stopped (§1.2, §2). |
| M = 30 in the training distribution | The user's decision; not changed here. It holds 0.23 of T10-cert's 0.449. |
| The head without attention (tokens → MLP only) as a control | After T11, only if R1–R3 are met. It answers whether attention is needed for the tie-break. |
| Additional measurement runs | None. §2 used stored results. |

The 0.1% target: every arm of both projects lies between 0.43 and 0.49 on Chu 270. T11 is the first arm that can, in principle, act on the decisions that hold the remaining loss. No result yet says how much of it a policy-gradient signal recovers.

---

## 9. Report back

1. Files changed and commit hashes, docs and code separately.
2. The two new tests and the existing suites.
3. The timing ratio with and without `--tie_break`.
4. Deviations from this document, anything not verified, anything surprising.

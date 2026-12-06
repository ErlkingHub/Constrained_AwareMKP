# T10 guidance (revised) — a late-stage regulator trained on certified loss-to-go

> **Date:** 2026-12-06 · **Guide:** Claude · **Executor:** Codex · **Decision owner:** the user
>
> **Replaces** the reverted T10 plan of 2026-12-01 (core gate + counterfactual item regret + exact census). Nothing from that plan is to be re-implemented except where this document says so.
>
> **User decisions that bind this document (2026-12-06):**
> 1. No further exact computation. No residual MILP, no exact census, no exact-θ ceiling.
> 2. No ranking supervision and no exact-solver guidance in training. This includes forced-candidate continuations, pairwise or listwise labels, and lookahead teachers.
> 3. The dictionary stays as it is. No new LP features in the encoder.
>
> **Standing constraints (unchanged):** one greedy trajectory at inference; seed 1234; checkpoints selected on synthetic validation only; Chu never used to choose anything; `results/`, `runs/`, `checkpoints/`, `cache/` stay out of git; Python is `D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe`; docs and code in separate commits; the uncommitted change in `scripts/run_t9.py` and `tests/test_t9_gate_override.py` is kept.

Evidence grades: A = read from source or raw results, B = implemented without a controlled comparison, C = hypothesis.

---

## 0. Decisions

1. **Direction 2 (late-stage regulation) is selected.** Direction 1 (global foresight from the first step) is not pursued. The measurements already on disk put 96% of the gap after the point where the LP stops being decisive, and replacing the learned controller by a constant before that point changes nothing (§2).
2. **The switch is a remaining-horizon test, not a utilisation threshold.** The policy enters the tight regime when the residual LP expects at most H = 16 more items. A 70% utilisation threshold gives a late stage of 4 to 114 steps depending on N (§1.3).
3. **The regulator is the existing controller, consulted only in the tight regime.** Before the switch θ is the calibrated constant K\*. No new parameters, no new features.
4. **Training happens only in the tight regime**, on K sampled continuations that share the switch state, with a per-step advantage equal to the negative *certified loss-to-go*: the residual LP bound at the state minus the profit actually collected from it. The LP bound is already computed at every step, so the signal needs no critic, no extra LP solve, no solver and no counterfactual rollout (§3.4).
5. **Expected per-update cost is lower than T9-A**, because gradient steps fall from the episode length to about 16. This is an estimate until the profile is run.

---

## 1. Facts

### 1.1 T9-A (recorded here because the earlier T10 documents were removed)

`results/t9_best_270_fast/`, `results/t9_last_270_fast/`, `runs/t9_a_cert_s1234/`. One greedy trajectory, seed 1234. Grade A.

| Set | K\* (constant) | T9-A best | T9-A last | A (T8, v6) | B (T8, v6) | L_v6 (40_lp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chu 270 | 0.693 | 0.485 | 0.475 | 0.437 | 0.426 | n/a |
| Chu 180 (M5, M10) | 0.539 | 0.345 | 0.325 | 0.359 | 0.365 | 0.310 |
| Chu M30 (90) | 1.001 | 0.766 | 0.777 | 0.594 | 0.548 | n/a |
| Synthetic N100 (128) | 0.983 | 0.558 | 0.586 | 0.524 | 0.505 | 0.480 |

- The trained `cert` model scores 0.485 on Chu 270. The figure 0.437 belongs to arm A (v6 executor).
- T9-A against L_v6 on the matched 180: +0.035 pp, p = 0.21. Against A on Chu 270: +0.048 pp, p = 0.072.
- Training: temperature at its lower bound from update 150; `π_blk` → 0.0002; standard deviation of the four live weights over all evaluated states ≤ 0.02; validation gap swings between 0.56 and 0.80 across adjacent evaluations, with only 11 evaluations to select from.
- T8: full-episode PPO + GAE + critic + LP-potential shaping + continuation ranking (arm B) equals plain policy gradient (arm A) on Chu 270, p = 0.87.

### 1.2 T10-0 measurements made before the revert

`results/t10_measure/` and `results/t10_census_retry_300s/` (2026-12-01 to 12-05). These used exact solves that will not be repeated; the numbers are kept as evidence. "Gate" below is the old LP-certainty gate: the controller is replaced by a constant while some feasible item has `x_LP ≥ 0.99` and `r̃/p̃ ≥ δ`. Grade A.

**(a) A constant before the switch loses nothing.** T9-A (best) with the gate, against ungated T9-A:

| Prefix constant, δ | Chu 270 (pp) | Wins / ties / losses | Synthetic 128 (pp) | Wins / ties / losses | Median late length, Chu |
| --- | ---: | ---: | ---: | ---: | ---: |
| K\*, 0.05 | +0.006 | 21 / 224 / 25 | +0.032 | 4 / 104 / 20 | 15 |
| K\*, 0.1 | −0.0003 | 4 / 262 / 4 | +0.018 | 1 / 116 / 11 | 30 |
| T9-A mean prefix weights, 0.05 | −0.0001 | 1 / 268 / 1 | +0.013 | 0 / 127 / 1 | 17 |

State dependence earlier than about 15 steps before the end is worth nothing. The small synthetic cost of K\* is a difference between two constants. Inference time on Chu falls from 2.95 s to 2.25 s per instance (δ = 0.1) because the controller is skipped.

**(b) In the tight regime, state dependence is where the learned gain is.** Replacing T9-A's controller after the switch by its own mean weights costs 0.185 pp on synthetic (68 / 38 / 22, p = 9e-6) and 0.103 pp on Chu 270 (0.588 against 0.485). A weight movement of standard deviation ≤ 0.02 carries that.

**(c) Exact census of wrong picks** (instances whose residual problems solved exactly: 103 of 270 Chu, almost all N = 100 and M5 N250; 127 of 128 synthetic):

| Quantity | Chu (103) | Synthetic (127) |
| --- | ---: | ---: |
| Loss before the switch, % of reference | 0.020 | 0.011 |
| Loss after the switch, % of reference | 0.449 | 0.559 |
| Share after the switch | 95.8% | 98.2% |
| Wrong picks per instance | 3.3 | 3.0 |
| Mean regret of one wrong pick, in item profits | 0.093 | 0.094 |
| Regret within the last 5 / 7 / 11 / 15 steps | 73% / 85% / 96% / 99.5% | 71% / 88% / 97% / 99.4% |
| Regret in states where three or more items still fit together | 95.5% | 95.0% |
| Wrong picks where some θ on the simplex selects an optimal item | 83% | 86% |
| Optimal item is among the top 2 / top 8 by current score | 77% / 99% | 79% / 99.7% |

- About three decisions per instance are wrong, each by a tenth of an item, almost all within the last dozen steps.
- In five cases out of six the five bases can express the right pick. The controller does not find the weights.
- The losses are not in trivially terminal states, so no fixed terminal rule (K-profit, K-pair) removes them.

**(d) The LP-certainty gate is an unreliable switch.** In 27 of the 230 exactly solved instances (8 Chu, 19 synthetic) it fired within 5 steps of the end. Those instances hold almost all of the "loss before the switch" (share before the switch: 87% and 76% there, against at most 11% in every other group). The seven exactly solved instances with N = 500, or with N = 250 and M ≥ 10, have mean late lengths of 1 to 5.5 steps by class, so they are mostly of this kind. What looked like prefix loss is, for the most part, late loss in a tight regime the gate did not detect.

**(e) Upper reference for per-state θ** (best item reachable by 2,048 sampled θ, judged by exact values; a sampled figure cannot exclude better unsampled θ): synthetic 0.222 against 0.576 for gated T9-A; Chu M5 N100 0.170 against 0.404; Chu M10 N100 0.266 against 0.775.

Coverage caveat: the exact census is almost entirely N = 100. For larger N the evidence is the LP bookkeeping of §1.3 and the gate neutrality of (a), both on all 270.

### 1.3 Where a switch criterion would fire

From the stored T9-A traces (`results/t9_best_270_fast/traces.jsonl`, all 270 + 128 instances). "Loss" is the per-step loss against the LP bound (own regret + blocked regret + dual re-optimisation gain), which sums to root LP bound minus profit. Grade A.

- The last 3 / 6 / 11 steps hold 86% / 96.5% / 99.7% of that loss on Chu 270. The window widens with M (M5: 98% in the last 3; M30: 80% in the last 3, 99.4% in the last 11). Steps more than 20 from the end hold 0.01% across all 270 instances, so this holds at N = 500 as well.
- Steps remaining when **mean** capacity utilisation first reaches a threshold (the trace stores the mean over resources; a single-resource maximum reaches the threshold earlier, so these are lower bounds for the user's "70% in one dimension"):

| Threshold | Chu: min / median / max steps left | Synthetic N100: min / median / max | Chu loss booked before it |
| ---: | ---: | ---: | ---: |
| 0.6 | 6 / 48 / 153 | 8 / 19 / 32 | 0.4% |
| 0.7 | 4 / 35 / 114 | 5 / 14 / 24 | 1.8% |
| 0.8 | 1 / 22 / 76 | 3 / 9 / 16 | 6.9% |
| 0.9 | 0 / 10 / 39 | 0 / 4 / 8 | 30% |

At 0.7 the median late stage is 12–14 steps for N = 100, 35–36 for N = 250 and 72–75 for N = 500. A utilisation threshold scales with the number of picks. The errors do not: they sit in the last dozen steps at every N.

---

## 2. Evaluation of the two directions

### Direction 1 — long-term value guidance from the first step

What it needs to be true: the late errors are inherited from early decisions made without foresight.

| Test | Result | Reading |
| --- | --- | --- |
| Is the optimum still reachable when the late stage begins? | Loss before the switch is 2–4% of the gap; the rest is lost afterwards (§1.2 c). Most of that 2–4% sits in instances where the old gate fired within 5 steps of the end (§1.2 d). | The early decisions leave an almost optimal completion available. There is little to inherit. |
| Does a learned, state-dependent θ help early? | Replacing it by a constant changes Chu 270 by −0.0003 pp, 262 of 270 instances identical (§1.2 a). | There is no early foresight in the trained model, and none is missed. |
| Does the trajectory lose anything early? | 0.01% of the LP-bound loss lies more than 20 steps from the end (§1.3). | In the loose regime the residual LP already is the global view: it prices all resources against all remaining items, and following it is lossless. |
| Has a long-horizon value signal been tried? | T8 arm B: full-episode critic, GAE and an LP-bound potential. Equal to plain PG, p = 0.87. T9-A itself is trained on the full-episode terminal return. | Both are forms of Direction 1. They produced the error profile we are trying to remove. |
| Risk | Any early deviation from an LP-certain item costs its reduced cost against the bound (identity I1), with only the integrality gap (0.1–0.8 item) available to win back. | The risk the user named is real and is paid on every instance; the possible gain is bounded by the 2–4% above. |

Upper bound on what Direction 1 can deliver, if it were perfect: about 0.02 pp of 0.485.

### Direction 2 — dedicated late-stage regulation

| Test | Result | Reading |
| --- | --- | --- |
| Is the loss in the late stage? | 96–98% after the switch; 99.5% of wrong-pick regret within 15 steps of the end (§1.2 c). | Yes. |
| Does per-step control matter there? | Freezing T9-A's θ to its mean after the switch costs 0.10–0.19 pp (§1.2 b). | Yes, and the present controller exploits only a small part of it. |
| Can the interface express the corrections? | 83–86% of wrong picks are fixable by some θ; sampled per-state θ reaches 0.22% on synthetic against 0.58% (§1.2 c, e). | Mostly yes. The limit is learning, not the five bases. |
| Why has learning not found them? | The T9-A gradient multiplies one terminal return by the log-likelihood of 25–250 steps, of which about a dozen matter. Validation swings by the size of the whole gain (§1.1). | A signal-to-noise problem located in the late stage. |

**Selected: Direction 2.** It addresses the part of the trajectory that holds the loss, on the evidence that the interface can express most corrections and that the learning signal is what fails. Direction 1 addresses a part that holds almost none of it.

Limits of this judgment:

1. The split before / after the switch is measured exactly only for N = 100 (and part of M5 N250). For N ≥ 250 it rests on the LP bookkeeping and on gate neutrality.
2. Nothing here predicts how much of the 0.58 → 0.22 headroom a policy-gradient signal can recover. That is what the run measures.

---

## 3. Design

Every new behaviour is behind a config field whose default reproduces T9.

### 3.1 Regime switch

At a state $s$ with its residual LP relaxation (already solved once per step), let

$$
n_{\mathrm{LP}}(s)=\sum_{i\in\mathcal F(s)} x_i^{\mathrm{LP}}(s),
$$

the number of further items the LP expects to take (`lp.primal.sum(-1)`; `lp.primal` is zero for infeasible items). A row enters the **tight regime** at the first state with $n_{\mathrm{LP}}(s)\le H$ and stays in it to the end (latched). $H = 16$.

- Why this criterion: it measures the remaining horizon directly, so the late stage has about the same length for every N and M, which is how the errors are distributed (§1.3). It costs nothing and uses no quantity the decoder does not already compute.
- Why 16: 99.5% of wrong-pick regret and 99.7% of LP-bound loss lie within the last 15 and 11 steps.
- Not validated yet: that $n_{\mathrm{LP}}$ tracks the true number of remaining picks closely, especially for M = 30 where up to M variables are fractional. Run 1 in §6 checks it before any training.
- H is fixed here. It is not tuned on any gap.

### 3.2 The two regimes

| Regime | θ used by the decoder | Network call |
| --- | --- | --- |
| Loose ($n_{\mathrm{LP}} > H$, not yet latched) | The constant `default_theta` = calibrated K\* (`cfg.model.cert_weights`, `cert_temperature`) | none |
| Tight (latched) | The controller's output at the current state, every step | one per step |

- The decoder, the bases, the LP solver and all controller inputs are unchanged. The decoder scores every step in both regimes.
- The controller is never evaluated or trained on loose states, so its whole capacity serves the late stage. That is the "dedicated regulator"; it needs no new parameters.
- A zero-initialised head emits K\*, so an untrained model with the switch on is exactly K\*, as in T9.
- Temperature handling is unchanged from T9-A (learned, bounded), so that the only differences from T9-A are the switch and the signal.

### 3.3 Late-stage episodes for training

Because the loose regime uses a constant, the switch state of an instance does not depend on the model. Per update:

1. **Start states.** One K\* greedy trajectory per instance, without gradient and without the network, until every row has latched. Snapshot each row's remaining capacity, selected set, collected profit and `lp.scale` at its latch.
2. **Continuations.** From each switch state, K = 16 sampled continuations with the controller, with gradient. All K rows of an instance start from the same state at late step $t = 0$.

Only late steps carry log-probabilities. The number of steps with a gradient graph falls from the episode length (about 12–110 at the training sizes) to at most about 16. An instance whose whole episode is shorter than H switches at step 0.

### 3.4 Signal `late_cert` — certified loss-to-go (main)

For row $r=(b,k)$ at late step $t$, while the row is active:

| Symbol | Definition | Source |
| --- | --- | --- |
| $g_{r,t}$ | Profit collected from step $t$ to the end of the episode | reverse cumulative sum of picked profits |
| $U_{r,t}$ | Residual LP upper bound at the state **before** the pick at $t$ | `lp.bound`, float64, already computed |
| $\sigma_b$ | Mean feasible profit at the switch state | `lp.scale` at the latch |
| $\ell_{r,t}=(U_{r,t}-g_{r,t})/\sigma_b$ | **Certified loss-to-go**, in item profits. Non-negative by weak duality. | — |

Advantage, with $\mathcal A_{b,t}$ the set of rows of instance $b$ still active at $t$:

$$
A_{r,t}=-\Bigl(\ell_{r,t}-\frac{1}{\lvert\mathcal A_{b,t}\rvert-1}\sum_{j\in\mathcal A_{b,t},\,j\ne r}\ell_{j,t}\Bigr)\quad\text{if }\lvert\mathcal A_{b,t}\rvert\ge 2,\qquad A_{r,t}=0\ \text{otherwise.}
$$

Loss for a chunk of $B_c$ instances:

$$
L=-\frac{1}{B_cK}\sum_{r}\sum_{t}\hat A_{r,t}\,\log\pi(a_{r,t}\mid s_{r,t})\;-\;c_H\,\bar H,\qquad \hat A=\frac{A}{\operatorname{std}(A)+10^{-8}},
$$

where the standard deviation is taken over the entries with $\lvert\mathcal A_{b,t}\rvert\ge 2$ in the chunk (only when `adv_normalize` is on, as in T9-A), $\hat A$ is detached, $c_H = 0.01$, and $\bar H$ is the mean over rows of the per-row mean entropy over its active late steps.

What this is, in RL terms:

- A Monte-Carlo policy gradient with reward-to-go and a state-dependent baseline. The baseline is the LP bound of the state plus a leave-one-out mean over the other samples. Neither depends on the row's own action, so the estimator is unbiased for the expected late-stage profit.
- Equivalently, potential-based reward shaping with the residual LP bound as potential (policy-invariant; Ng, Harada and Russell 1999), summed to the end of the episode. Up to the clamp of the bound by the feasible profit mass, the shaped step reward is the negative of own regret + blocked regret + dual re-optimisation gain, the three terms of identity (I2).
- The LP bound plays the part of a critic that is exact as an upper bound, free, and needs no training. T8-B's learned critic contributed nothing.

Why it is finer than the T9-A signal:

- A decision at step $t$ is charged only with what is lost from $t$ onward, not with profit differences that arose before it.
- At the last pick $\ell = (U - p_a)/\sigma$: the advantage is the exact profit difference between items.
- Differences between states are removed by $U$, so what remains is the loss, of the order of one item, instead of the return, of the order of ten.

Difference from T8-B, which also used the LP bound as a potential: there it was combined with a learned critic and λ = 0.95 over the whole episode, so a bound drop that the LP shows only at the end was discounted before it reached the decision that caused it. Here λ = 1 and the horizon is 16 steps.

### 3.5 Signal `late_pg` — control

Same episodes, same rows, T9-A's advantage restricted to the late stage:

$$
A_r=\frac{g_{r,0}}{\sigma_b}-\frac1K\sum_{k'}\frac{g_{(b,k'),0}}{\sigma_b},\qquad L=-\frac{1}{B_cK}\sum_r \hat A_r\sum_t\log\pi(a_{r,t}\mid s_{r,t})-c_H\bar H .
$$

It separates the effect of the regime (switch + shared start state) from the effect of the per-step certified credit.

### 3.6 Unchanged

Encoder, controller, six-output head and its zero initialisation, controller inputs, `cert_basis`, `CertDecoder`, LP solver and backend option, data generator and training distribution, AdamW at 1e-4 with clip 1.0, K = 16, batch 64, 2,500 updates, entropy coefficient 0.01, seed 1234, validation set and references, the budget rule at update 250, Chu 270 and synthetic 128.

One protocol change, recorded in `meta.json`: validation every 50 updates instead of 250 (`epochs = 50`, `steps_per_epoch = 50`; the total stays 2,500). `best.pt` is the minimum over the 51 evaluations, ties keep the earlier; `last.pt` is reported separately. Reason: §1.1, last bullet.

### 3.7 Excluded

| Item | Status |
| --- | --- |
| Forced-candidate continuations, counterfactual item regret, ranking losses, lookahead teacher | Excluded by user decision. Not implemented in any form. |
| Exact residual optima as labels or diagnostics | Excluded by user decision. |
| Learned critic, GAE with λ < 1 | Tested in T8-B without effect. |
| New bases, new encoder features, extra LP solves | Excluded by user decision. |
| Utilisation-threshold switch | Horizon varies from 4 to 114 steps (§1.3). |
| LP-certainty gate of the old plan | Fires within 5 steps of the end in 12% of instances (§1.2 d). |
| Letting the LP take items directly in the loose regime (`prefix_episode`) | Not used. The decoder scores every step. |

---

## 4. Code changes

Keep the repository's style. Names below are binding where they appear in commands or config; internal helper names are suggestions.

### 4.1 `mkp_config.py`

- `ModelConfig.cert_late_horizon: int = 0`. `0` means T9 behaviour (controller at every step).
- Extend the comment of `TrainConfig.signal` with `late_pg | late_cert`.

### 4.2 `mkp_cert_model.py`

**(a) `CertPolicy.episode` — switched greedy path.** Active only when `cfg.model.cert_late_horizon > 0` **and** `override is None`. With an override (`'fixed'` or an injected θ) or with horizon 0 the function must behave exactly as now.

- Raise `ValueError` if the horizon is on and `prefix_delta` is given, or if the horizon is on, `override is None` and `decode == 'sample'` (training samples come from `late_rollouts`).
- Keep `tight = zeros(rows, bool)`. At every step, after `current = lp_relaxation(state, self.exec_cfg)`: `tight |= current.primal.sum(-1) <= H`.
- θ for the step: start from `self.default_theta(state)`. If `(tight & active).any()`, call `self.actor(state)` once and take its weights and temperature on the tight rows (`torch.where`). If no active row is tight, do not call the actor.
- `theta_statistics` and `observations` count only rows with `tight & active`.
- Add to the returned dict: `late_steps` (per row, number of steps taken while `tight & active`) and `prefix_steps` (per row, number of steps taken before the latch).
- `return_trace` keeps working unchanged; each trace entry gains `'tight'` (per-row bool list).

**(b) `CertPolicy.late_start(inst)`** — `@torch.no_grad()`, one row per instance.

1. Build `MKPEnv(p, w, c)` from the instance in float64 exactly as `episode` does; `root = lp_relaxation(state, self.exec_cfg)`; `state._root = (root.dual, root.bound)`.
2. Loop for at most `inst.N + 1` iterations: `lp = lp_relaxation(state, self.exec_cfg)`; `new = ((lp.primal.sum(-1) <= H) | ~state.active) & ~tight`; for the `new` rows snapshot `state.remaining`, `state.selected`, `env.objective`, `lp.scale` and the step index; `tight |= new`; stop when `tight.all()`.
3. Otherwise `action = self.decoder(state, self.default_theta(state)).choose(False)`; record the action with `-1` for rows already latched; `env.step(action)`.
4. Return the snapshots: an `MKPState(p, w, c, remaining_e, selected_e)` with `_root = (root.dual, root.bound)`, plus `root_bound`, `collected`, `scale`, `prefix_steps`, and the prefix action matrix `[B, T_pre]`.

Rows already latched keep being stepped by K\* until the last row latches. That is intended: their snapshots are already taken.

**(c) `CertPolicy.late_rollouts(start, lo, hi, num_samples, decode)`** — continuations for instances `lo:hi`.

1. `idx = arange(lo, hi).repeat_interleave(num_samples)`; `env = MKPEnv.from_state(start.state.index(idx, with_features=False))`.
2. Loop while any row is active: `lp = lp_relaxation(state, self.exec_cfg)`; `policy, theta, _ = self.policy(state)`; `action = policy.choose(decode == 'sample')`; append per-step tensors `policy.log_prob(action) * active`, `policy.entropy() * active`, `active`, the picked profit `state.profits[row, action.clamp_min(0)] * active` (float64) and `lp.bound * active` (float64); accumulate `theta.statistics()` over active rows; `env.step(action)`.
3. Return: `log_prob_steps`, `entropy_steps`, `active_steps`, `gain_steps`, `bound_steps` (each `[T, rows]`; empty `[0, rows]` if no row had a late step), `scale = start.scale[idx]`, `profit = env.objective`, `reward = (profit / start.root_bound[idx].clamp_min(1e-8)).float()`, `ub`, `solution`, `late_steps = active_steps.sum(0)`, `prefix_steps`, `theta_statistics`, and `sequence`.
4. `sequence`: concatenate the prefix actions of each row with its late actions, then move every `-1` to the right while keeping the order of the others (stable sort on `seq < 0`), and drop columns that are entirely `-1`.

The latch test, the constant θ and the decoder call in (b) must be the same expressions as in (a), so that a greedy `late_rollouts` reproduces the switched greedy `episode`.

### 4.3 `mkp_late_stage.py` (new, training only)

Two pure functions, no model access:

- `certified_advantage(gain_steps, bound_steps, active_steps, scale, num_samples)` → `(advantage [T, rows] float64, valid [T, rows] bool, loss_to_go [T, rows] float64)`, implementing §3.4 exactly. Rows are grouped as consecutive blocks of `num_samples`. `valid` marks active entries whose group has at least two active rows at that step; `advantage` is zero elsewhere.
- `late_loss(out, num_samples, signal, adv_normalize, entropy_coef)` → `(loss, info)`, implementing §3.4 for `late_cert` and §3.5 for `late_pg`. `info` holds floats: `entropy`, `sample_reward` (mean of `out['reward']`), `late_steps` (mean), `prefix_steps` (mean), `loss_to_go` (mean of ℓ at $t=0$ over rows), `adv_entries` (number of valid entries). Raise `FloatingPointError` on a non-finite loss. If a chunk has no valid entry, return the entropy term alone. If it has fewer than two, skip the normalisation.

### 4.4 `mkp_t8_train.py`

- Accept `signal in ("late_pg", "late_cert")` for `executor == "cert"` in the three checks of `T8Trainer.__init__`. Require `cfg.model.cert_late_horizon > 0` for these two signals and `== 0` for `item_pg`; raise otherwise.
- `update`: new branch for the two signals. `self.model.train()`; `zero_grad`; `engine = self.model.executor_engine`; `start = engine.late_start(inst)` once for the whole batch; then for chunks of `per_chunk = max(1, tc.max_rollouts_per_chunk // k)` instances: `out = engine.late_rollouts(start, lo, hi, k, "sample")`, `loss, info = late_loss(...)`, `(loss * fraction).backward()`, aggregate `loss`, `info` and `out["theta_statistics"]` with the same fraction weighting as the `item_pg` branch. Then clip, step, and `self.primary_trajectories += b * k`.
- Diagnostics every `log_every`, as in the `item_pg` branch: under `no_grad` and `eval()`, `center = self.model(MKPEnv(self.cfg.env), sub, decode="greedy")["reward"]`; `R_mean` and `frac_better` from `out["reward"]` against `center`.
- `fit`: the `recipe` entry of `meta.json` must describe the actual signal (signal name, horizon, baseline "residual LP bound + leave-one-out mean over K at the same late step" or "shared mean over K", reward "late-stage profit / mean feasible profit at the switch"). The budget rule at update 250 applies to the two new signals as it does to `item_pg`.
- `checkpoint`: schema `"weak_decoder_t10_late_v1"` when `cert_late_horizon > 0`.

### 4.5 `scripts/run_t10.py` (new)

Copy of `scripts/run_t9.py` including its gate checks and `--accept-void-ceiling`, with these differences:

- `--signal`, choices `late_cert`, `late_pg`, required.
- Config: `cert_config()` with the calibration applied as in `run_t9.py`, then `model.cert_late_horizon = 16`, `train.signal = <signal>`, `train.epochs = 50`, `train.steps_per_epoch = 50`, `train.run_name = f"t10_{signal}_s1234"`.
- Default `--output results/t10_configs`; config file `t10_<signal>_s1234.json`.

### 4.6 `scripts/eval_t10.py` (new) and `scripts/t9_report.py`

`eval_t10.py` is a copy of `scripts/eval_t9.py` with these differences:

- `--arms` choices `K*` and `learned` (default both). `--label` (default `T10`) names the checkpoint arm in every output.
- `--checkpoint` required; accept both the T9 and the T10 schema. `--late_horizon` (int, optional): when given, set `cfg.model.cert_late_horizon` after loading the checkpoint config and before `build_model`.
- `--t9_rows` (default `results/t9_best_270_fast/rows.jsonl`): append its rows with `arm == 'T9-A'` to the baselines.
- Each row gains `late_steps` and `prefix_steps`. Write `late_length.csv`: per dataset, M, N (and all): count, min, p10, median, p90, max of `late_steps` for the learned arm.
- Call the report with the learned label and controls `('K*', 'T9-A', 'A', 'B', 'L_v6')`.

`t9_report.evaluation_report` gains two keyword arguments, `learned='T9-A'` and `controls=('K*', 'A', 'L_v6')`, used in place of the hard-coded names. Defaults keep T9 output identical. `t9_report.plot_training` additionally plots `loss_to_go` and `late_steps` when the log has them.

### 4.7 `scripts/profile_t9.py`

Two optional arguments, `--signal` (default `item_pg`) and `--late_horizon` (default 0), applied to the config before the trainer is built. Defaults keep the existing behaviour.

---

## 5. Tests

One new file, `tests/test_t10_late.py`, three cases. Use a small `cert` model as in `tests/test_t9_cert.py::test_initialization_and_compatibility`, with `cert_late_horizon` small enough that the fixture has both regimes.

1. **Untrained switch equals K\*.** With the zero-initialised head and the horizon on, the greedy `solution` equals the one with `theta_override='fixed'`.
2. **The two paths agree.** After `torch.nn.init.normal_` on the head weight (so the regulator differs from K\*), `late_start` + greedy `late_rollouts(start, 0, B, 1, 'greedy')` gives the same `profit`, `sequence`, `late_steps` and `prefix_steps` as the switched greedy `episode`, on a batch of at least two instances with different switch steps.
3. **Certified advantage.** On hand-written tensors (one instance, three samples, three steps, one step with a single active row), `certified_advantage` returns the values computed by hand from §3.4, with zeros where fewer than two rows are active. On a real sampled rollout, every active `loss_to_go` is ≥ −1e-6.

Run the existing suites once; the default paths must be untouched.

---

## 6. Runs

All from the project root; output directories must not exist beforehand. Codex runs the tests and a `--limit 2` smoke of run 1; the user runs the rest.

```powershell
$py = 'D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe'

# 1. Switch check (inference only): T9-A with the H = 16 switch, against ungated T9-A.
& $py scripts/eval_t10.py --checkpoint checkpoints/t9_a_cert_s1234/best.pt --tag best `
    --late_horizon 16 --label T9-A-H16 --lp_backend cuda_graph --device cuda:0 `
    --dictionary results/t9_dictionary --output results/t10_switch_check

# 2. Profile both signals on the six training shapes.
& $py scripts/profile_t9.py --signal late_cert --late_horizon 16 --lp_backend cuda_graph --device cuda:0 `
    --calibration results/t9_dictionary/calibration.json --output results/t10_profile_late_cert
& $py scripts/profile_t9.py --signal late_pg --late_horizon 16 --lp_backend cuda_graph --device cuda:0 `
    --calibration results/t9_dictionary/calibration.json --output results/t10_profile_late_pg

# 3. Main run.
& $py scripts/run_t10.py --train --decision cert --signal late_cert `
    --accept-void-ceiling docs/T9_DICTIONARY_DECISION.md --lp_backend cuda_graph --cuda_device 0 `
    --dictionary results/t9_dictionary --measure results/t9_measure --output results/t10_configs

# 4. Evaluate best and last.
& $py scripts/eval_t10.py --checkpoint checkpoints/t10_late_cert_s1234/best.pt --tag best --label T10-cert `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t10_late_cert_best
& $py scripts/eval_t10.py --checkpoint checkpoints/t10_late_cert_s1234/last.pt --tag last --label T10-cert `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t10_late_cert_last

# 5. Control run and its evaluation (only if gate G2 says so).
& $py scripts/run_t10.py --train --decision cert --signal late_pg `
    --accept-void-ceiling docs/T9_DICTIONARY_DECISION.md --lp_backend cuda_graph --cuda_device 0 `
    --dictionary results/t9_dictionary --measure results/t9_measure --output results/t10_configs_pg
& $py scripts/eval_t10.py --checkpoint checkpoints/t10_late_pg_s1234/best.pt --tag best --label T10-pg `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t10_late_pg_best

# Curves.
& $py scripts/t9_report.py --run runs/t10_late_cert_s1234 --output results/t10_training_curves
```

Time: T9-A took 19.3 h with batch 32 after update 250. The new update has about a third of the gradient steps at N = 100, so the full run is expected to be shorter at batch 64. That is an estimate; run 2 replaces it with a measurement, and Codex reports the projected hours before the user starts run 3.

---

## 7. Gates

Thresholds are fixed now. Claude reads the results; Chu takes no part in any choice.

| After | Outcome | Next |
| --- | --- | --- |
| **G1** run 1 | Late length (`late_length.csv`): p10 ≥ 10 and median ≤ 24 on synthetic for both M and in every Chu class; **and** T9-A-H16 minus T9-A ≤ +0.05 pp on synthetic 128 | Proceed to run 3 |
| | Late length out of range | $n_{\mathrm{LP}}$ does not track the remaining horizon. Stop and report the distribution by class. Do not retune H |
| | Gap worse by more than 0.05 pp on synthetic | State dependence matters earlier than 16 steps, or K\* is too weak a constant. Stop and report |
| **G2** runs 3–4 | T10-cert beats T9-A on Chu 270 by ≥ 0.05 pp (paired, p < 0.05), best against best, and beats K\* | The late-stage mechanism advances. Run 5 to attribute the gain between regime and signal |
| | Within ±0.05 pp of T9-A | No measurable advance. Skip run 5. Report with the training curves (`loss_to_go`, `frac_better`, the five weights) |
| | Worse than T9-A by more than 0.05 pp | First check for a training failure (π at a vertex, late length drifting, entropy collapsed). Report |
| **G3** run 5 | T10-cert beats T10-pg by ≥ 0.03 pp on Chu 270 (p < 0.05) | The certified per-step credit carries gain beyond the regime restriction |
| | Otherwise | The gain, if any, comes from restricting training to the late stage |

A claim that learning helps is made against K\* on the same decoder with the same inference procedure.

---

## 8. What this can and cannot reach

- No effect size is predicted. The mechanism is supported by where the loss is and by what the interface can express, not by a measured gain.
- The reference of §1.2 (e) puts the best per-state θ at about 0.17–0.27% for the N = 100 classes, against 0.40–0.78% now. If that reference is close to the true limit, the 0.1% target is beyond this dictionary under any learning signal, and the realistic range for a successful T10 on Chu 270 is between the current 0.485 and roughly 0.2–0.3. The reference is sampled, so it does not prove the limit.
- M = 30 holds 0.26 of the 0.485 and is outside the training distribution of every arm. Whether to train on it remains the user's decision and is not part of this change.

Milestones on Chu 270, one greedy trajectory, paired statistics each time:

| Milestone | Meaning |
| --- | --- |
| ≤ 0.43 | Five weights match the best rich-dictionary arm of this project |
| ≤ 0.40 | Matches the quoted 40_lp figure |
| ≤ 0.30 | Below every single-trajectory result of either project |

Generalisation (Chu M = 30 and N = 250, 500 are already zero-shot inside Chu 270; the other families in `MKP_dataset/` and shifted synthetic sets) is evaluated after G2 passes, with a separate short instruction.

---

## 9. Boundaries

- Inference is one greedy trajectory of the unchanged decoder. The switch only decides whether θ is the constant or the controller's output.
- Training uses sampled trajectories of the policy and LP bounds that the decoder already computes. No solver, no forced actions, no labels.
- No exact computation of any kind is added. The exact results quoted in §1.2 are historical.
- No change to the dictionary, bases, decoder, encoder inputs or LP solver. Defaults of every existing path stay bit-identical; T9 artefacts are not modified.
- H, K\*, the signal definitions and all thresholds are fixed in this document.
- If a measurement contradicts a premise here, stop that line and report.

## 10. Report back

1. Files changed and commit hashes, docs and code separately.
2. The three new tests and the existing suites.
3. Run 1 smoke output; projected hours from run 2.
4. Exact commands if they differ from §6, and why.
5. Deviations, anything not verified, anything surprising.

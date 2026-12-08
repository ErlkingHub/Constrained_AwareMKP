# T11 results and T12 guidance — free choice inside the certified band, and M = 30 in training

> **Date:** 2026-12-08 · **Guide:** Claude · **Executor:** Codex · **Decision owner:** the user
>
> **Upstream:** [T10_RESULTS_AND_T11_GUIDANCE.md](T10_RESULTS_AND_T11_GUIDANCE.md) (T11 design and readings R1–R3), [T11_EXECUTION.md](T11_EXECUTION.md) (Codex's implementation, commit `7b7ba62`).
>
> **Standing constraints (unchanged):** one greedy trajectory at inference; seed 1234; checkpoints selected on the frozen synthetic validation set only; Chu never used to choose anything; no ranking supervision, no lookahead teacher, no exact-solver guidance, no new exact computation; `results/`, `runs/`, `checkpoints/`, `cache/` stay out of git; Python is `D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe`; docs and code in separate commits.

All T11 numbers below are read from stored results and logs (`results/t11_tie_*`, `runs/t11_tie_late_cert_s1234`). Nothing in §1–§2 comes from a new run.

---

## 0. Summary

1. **T11 met R1, R2 and R3.** The bounded tie-break lowers Chu 270 from 0.449 (T10-cert) to 0.360, and the gain is the head's.
2. **The remaining gap is about 0.34 item profits per instance, almost independent of N, growing with M.** The 0.1% target on Chu 270 corresponds to about 0.09.
3. **The head is at its bound.** Mean $\lvert\delta\rvert/\beta$ is 0.82 at the end of training. It acts as a boost/suppress switch.
4. **T12 makes two changes, each with its own run:**
   - **T12-free:** inside the band the network's logit is unbounded and the policy's support is the band. Same data and budget as T11, so T11 is the control.
   - **T12:** T12-free plus M = 30 in the training distribution. T12-free is the control.
5. The 0.1% target on Chu 270 stays. No effect size is predicted for either change.

---

## 1. T11 results

### 1.1 Readings

| Reading | T10-cert | T11 | Result |
| --- | ---: | ---: | --- |
| R1: validation plateau, updates 1000–2500 (31 evaluations) | 0.570 | 0.470 (SE 0.005) | Met (threshold 0.540) |
| R2: Chu 270, mean of best and last checkpoint, paired | 0.455 | 0.361 | Met: −0.094 pp, W/T/L 173/15/82, p = 1e-10 |
| R3: Chu 270, head on against off, same best checkpoint | 0.489 (off) | 0.360 (on) | Met: −0.128 pp, 157/28/85, p = 1.7e-8 |

Training took 9.6 h (13.5 s per update, no batch reduction). Validation at update 0 was 0.9825, equal to K\*.

### 1.2 Chu 270 by class (best checkpoint, one greedy trajectory)

| Class | K\* | T9-A | T10-cert | T11 | T11 − T10-cert |
| --- | ---: | ---: | ---: | ---: | --- |
| Chu 270 | 0.693 | 0.485 | 0.449 | **0.360** | −0.089 (p = 5e-8) |
| M = 5 | 0.457 | 0.228 | 0.209 | 0.202 | −0.007 (p = 0.56) |
| M = 10 | 0.621 | 0.461 | 0.448 | 0.377 | −0.071 (p = 0.009) |
| M = 30 | 1.001 | 0.766 | 0.691 | 0.502 | −0.189 (p = 4e-7) |

- Last checkpoint: 0.361. Synthetic 128: 0.428 (best), 0.458 (last); T10-cert 0.527.
- Chu 180 (M = 5, 10): 0.290 against 0.310 for the old per-M prototype L_v6 (−0.020, p = 0.005). T11 is the first arm below it.
- 90th percentile 0.805, worst instance 1.99 (T10-cert 2.56).
- With the head off the same checkpoint scores 0.489, about T9-A. The controller's θ has adapted to the head, so −0.128 overstates the net gain; −0.089 against T10-cert is the cleaner figure.

### 1.3 The remaining gap in item profits

Loss = (reference − objective) / mean item profit of the instance. The allowance is what 0.1% equals in the same unit.

| Class | Gap % | T10-cert loss | T11 loss | 0.1% allowance | Instances ≤ 0.1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 N100 | 0.324 | 0.175 | 0.165 | 0.057 | |
| M5 N250 | 0.193 | 0.231 | 0.231 | 0.143 | |
| M5 N500 | 0.089 | 0.206 | 0.208 | 0.288 | |
| M10 N100 | 0.649 | 0.357 | 0.308 | 0.056 | |
| M10 N250 | 0.312 | 0.432 | 0.347 | 0.142 | |
| M10 N500 | 0.170 | 0.431 | 0.380 | 0.285 | |
| M30 N100 | 0.774 | 0.529 | 0.345 | 0.055 | |
| M30 N250 | 0.494 | 0.669 | 0.544 | 0.140 | |
| M30 N500 | 0.237 | 0.744 | 0.548 | 0.283 | |
| N = 100 | 0.58 | 0.354 | 0.273 | | 7% |
| N = 250 | 0.33 | 0.444 | 0.374 | | 11% |
| N = 500 | 0.17 | 0.460 | 0.379 | | 41% |
| Chu 270 | 0.360 | | 0.342 | about 0.09 | 20% |

- The loss is a roughly constant number of items, so the percentage gap is mostly a function of N.
- The lowest single-trajectory figure measured in this project is 0.227, from the historical one-step lookahead teacher with exact information. Nothing measured yet shows 0.1% is reachable.

### 1.4 What the head does (Chu 270, best checkpoint)

| Steps from the end | Override rate | Mean band size | LP-bound loss, T10-cert | LP-bound loss, T11 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 1.3 | 0.325 | 0.338 |
| 1–2 | 0.27 | 7.6 | 0.502 | 0.472 |
| 3–5 | 0.59 | 20.4 | 0.100 | 0.057 |
| 6–10 | 0.56 | 22.4 | 0.045 (6–15) | 0.016 |
| 11+ | 0.45 | 20.5 | | 0.001 |

- Loss against the LP bound is in % of reference and includes the integrality gap.
- At the last pick the band holds one item in 80% of cases, so the head cannot act there.
- $\lvert\delta\rvert/\beta$ averages 0.82 over updates 2001–2500. Three to five steps from the end, 68% of picks carry more than $+0.9\beta$.
- M = 5 does not gain although its bands hold 16–18 items.

### 1.5 Training and evaluation

- Sampled and greedy returns on the same batches are equal (0.98172 against 0.98187).
- The temperature sits on its floor (0.0039). 17% of samples beat greedy (T10-cert: 30%).
- Validation is still falling: 0.501, 0.481, 0.476, 0.450 over the four 500-update windows from update 500. The best checkpoint is update 2050.
- The gain transfers from synthetic to Chu (−0.099 against −0.089 pp). Training bands hold 3–10 items, Chu bands 8–28.
- M = 30 is never trained on and has the largest gap.

---

## 2. Decisions taken with the user on 2026-12-08

1. **In-band relaxation is the T12 mechanism.** Certificates define the candidate set in the tight regime; the network chooses among the candidates without a bound.
2. **M = 30 enters the training distribution.**
3. **The 0.1% average gap on Chu 270 remains the goal.**
4. **Deferred, not part of T12.** If later evidence shows this framework cannot bring small instances such as N = 100 below 0.1%, the objective will be restated as "train on a limited set of small instances and generalise strongly to large ones". The N = 100 gap would then no longer be pursued, and very large instances (N = 1000, N = 10000) would be added. This is revisited after the policy-learning mechanism has been explored. T12 only reports the figures by N that this decision will need (§7.3).

---

## 3. T12 design

### 3.1 Free choice inside the band

In a tight state $s$, with $S_i$, $m_i$, $\varepsilon = 0.02$, $\mathcal C(s)$, $\tau$ and the head output $g_i$ exactly as in T11:

$$
\Pr(i\mid s)=\underset{i\in\mathcal C(s)}{\operatorname{softmax}}\Bigl(\frac{S_i}{\tau}+g_i\Bigr),\qquad \Pr(i\mid s)=0\ \text{for}\ i\notin\mathcal C(s).
$$

The greedy pick is the arg max of the same logits over $\mathcal C(s)$. In the loose regime nothing changes.

| | T11 (`bounded`) | T12 (`free`) |
| --- | --- | --- |
| Logit | $(S_i+\beta\tanh g_i)/\tau$ | $S_i/\tau+g_i$ |
| Sampling support | All feasible items | The band |
| Greedy support | The band | The band |
| Reach of the head | $\pm\beta/\tau\approx\pm2.6$ logits at the temperature floor | Unbounded |

| Property | Statement |
| --- | --- |
| F1 (certificates decide membership) | An item outside the band is never sampled and never picked. Training and inference have the same support. |
| F2 (start) | The head's last layer is zero-initialised, so $g = 0$: the greedy pick is the certificate's leader and an untrained model is exactly K\*. |
| F3 (free inside) | Any contender can become the greedy pick, whatever its certified score. |
| F4 (unchanged) | The head architecture, the five bases, θ, the switch (H = 16), the band width, the signal `late_cert` and the LP work per step. |

- The certified score stays in the logit as the starting point, not as a limit. A head that outputs logits alone would start from a uniform choice in the band and would not equal K\* at update 0.
- Inside a band the certified scores span at most $\varepsilon/\tau\approx 5.1$ logits at the temperature floor. The head overrides them by producing differences of that size.
- θ now receives gradient only through the ordering inside the band; band membership has no gradient. The mass T11 placed outside the band was small (at most $e^{-5.1}$ per item relative to the leader before the head acts).
- The band width is not changed. On stored labelled states the 0.02 band held an optimal item for 88–94% of the wrong-pick regret.

### 3.2 M = 30 in training

| | T12-free | T12 |
| --- | --- | --- |
| `train_dims` | 5, 10 | 5, 10, 30 |
| `train_sizes` | 50, 100, 150 | 50, 100, 150 |
| Updates | 2,500 | 3,750 |
| Control | T11 | T12-free |

- M and N are drawn independently per update, so the rule is 1,250 updates per trained M in expectation. M = 5 and M = 10 receive the same exposure in both runs.
- T12 therefore differs from T12-free in data and in total updates. That is what "adding M = 30" is taken to mean here.
- **Checkpoint selection stays on the frozen synthetic 128 (M = 5, 10).** Their MILP references are cached; none exist for M = 30 and none may be computed.
- **A probe set for M = 30** is logged in both runs and never used for selection: 64 synthetic instances, N = 100, M = 30, scored against the root LP bound. It shows what training on M = 30 buys on its own distribution, without Chu. Its values include the integrality gap and are not comparable with `validation_gap`.

### 3.3 Training recipe

Unchanged from T11: K\* greedy pass to each switch state, 16 sampled continuations, `late_cert` advantage, entropy coefficient 0.01, AdamW 1e-4, clip 1.0, batch 64, validation every 50 updates, seed 1234, fresh start. The budget rule at update 250 is unchanged.

---

## 4. Code changes

Defaults reproduce T11 exactly. T10 and T11 checkpoints, tests and commands behave as now.

### 4.1 `mkp_config.py`

- `ModelConfig.cert_tie_mode: str = 'bounded'` — `'bounded'` (T11) or `'free'` (T12).
- `TrainConfig.probe_dims: List[int] = []` — values of M for the logged-only probe.

### 4.2 `mkp_cert_model.py`

**(a) `CertPolicy.__init__`.** Raise `ValueError` unless `cert_tie_mode` is `'bounded'` or `'free'`, and if it is `'free'` without `cert_tie_break`.

**(b) `CertPolicy.assemble`.** Everything up to `contenders` is unchanged. Compute `original_pick` before the branch. Then:

```python
if self.cfg.model.cert_tie_mode == 'free':
    keep = contenders | ~apply[owners]            # the band where the head acts, all feasible items elsewhere
    lift = g[owners, items] * apply[owners]
    logits = scores / theta.temperature[owners] + lift
    return CandidatePolicy(owners[keep], items[keep], logits[keep], len(state.profits),
        score_terms={'score': scores[keep], 'basis': base.score_terms['basis'][keep],
                     'delta': lift[keep], 'margin': margin[owners, items][keep],
                     'band': contenders[keep], 'base_pick': original_pick})
# 'bounded': the existing T11 return, unchanged (tanh, all feasible items, greedy_mask)
```

No `greedy_mask` in the free branch: the support is already the band.

**(c) `CertPolicy.tie_step`.** Return a fifth value and make `delta` mode-aware:

- `bounded`: `delta / (0.5 * eps)` as now.
- `free`: `delta − (mean of delta over the row's contenders)`, in logits. The softmax ignores a common shift, so only the centred value is meaningful.
- `mean_abs` and `delta_pick` are computed from that `delta` as now.
- New `margin_pick`: the picked item's `margin / eps`, in [0, 1). Both modes.

**(d) Callers of `tie_step`** (`episode`, `late_rollouts`). Accumulate four means instead of three; `tie_means` returns `tie_override`, `tie_band_size`, `tie_delta`, `tie_margin`. With `return_trace`, each tight trace entry also carries `margin_pick`.

`tie_margin` is the reading for the band itself: picks piling up near 1 would mean the band edge binds.

### 4.3 `mkp_lp_runtime.py`

- `MAX_GRAPHS = 32`. T11 used 14 cached graphs. With M = 30 the shapes are 9 (rollouts) + 9 (diagnostic greedy) + 2 (validation) + 1 (probe) = 21, which would overflow 16 and cause repeated re-capture. Execution only; no numerical change.

### 4.4 `mkp_t8_train.py`

- Log `tie_margin` with the other three tie statistics.
- `recipe` in `meta.json` records `tie_mode`.
- **Probe.** When `tc.probe_dims` is non-empty (late signals only):
  - In `fit`, for each `m`: `generate_instances(tc.val_instances, 100, m, <same tightness, weight_max, profit_noise>, generator=torch.Generator().manual_seed(tc.val_seed + 1000 + m))`. No reference is loaded or solved. Record `M` and `data_sha256` in `meta['probe']`.
  - New method `probe()`: one greedy trajectory per instance in chunks of 8, as `validate` does; returns `{f'probe_lp_gap_M{m}': mean of 100 * (1 - profit / ub)}`, with `ub` the root LP bound the episode already returns.
  - Call it wherever `validate()` is called (update 0 and every 50 updates) and write the values into the same log row. Add its trajectories to `validation_trajectories`.
  - `validate()`, `self.best` and checkpoint saving are not touched.

### 4.5 `scripts/run_t10.py`

- `--tie_mode {bounded,free}`, default `bounded`; `free` requires `--tie_break`.
- `--train_dims`, `nargs='+'`, int, default `5 10`. Accept exactly `[5, 10]` or `[5, 10, 30]`; anything else is an error.
- `--probe_dims`, `nargs='*'`, int, default empty.
- Updates are derived, not passed: `cfg.train.steps_per_epoch = 50` and `cfg.train.epochs = 25 * len(train_dims)` (2,500 or 3,750).
- Run name = base + (`_m30` if `train_dims == [5, 10, 30]`) + `_<signal>_s1234`, where base is `t12_free` for `free`, `t11_tie` for `bounded` with `--tie_break`, `t10` otherwise. The two T12 names are `t12_free_late_cert_s1234` and `t12_free_m30_late_cert_s1234`.

### 4.6 `scripts/profile_t9.py`, `scripts/eval_t10.py`, `scripts/t9_report.py`

- `profile_t9.py`: `--tie_mode` passed to the config, for the timing check in §6.
- `eval_t10.py`: trace rows carry `margin_pick` when present. No other change; `--control_rows/--control_arm` and `--no_tie_break` work as now.
- `t9_report.late_tables`: `late_tie.csv` gains `mean_margin_pick` when the traces have it.
- `t9_report.plot_training`: also plot `probe_lp_gap_M*` when the log has it.

### 4.7 `scripts/t12_summary.py` (new, read-only)

Loads the evaluation directories and training logs named in §6 with the same completeness checks as `t11_summary.py`, and prints as JSON:

- P1–P4 of §7.1 with paired statistics (`paired_statistics`, as in `t11_summary.py`).
- For T11, T12-free and T12, best and last: Chu 270 mean; means by M, by N and by tightness; the (M, N) table of §1.3 with loss in item profits (mean of the instance's item profits as the unit; instances via `scripts.t9_common.context`); share of instances at or below 0.1%, overall and by N; 90th percentile and worst instance; synthetic 128.
- From the logs: validation means over 500-update windows; `probe_lp_gap_M30` at update 0 and its mean over the last 1,500 updates for both runs; the last-500-update means of `tie_override`, `tie_band_size`, `tie_delta`, `tie_margin`, `temperature`, `frac_better`; hours, `reductions`, and `LP_runtime` (including `evictions`).
- From `late_tie.csv` and `late_loss.csv`: the table of §1.4 for each T12 arm.

---

## 5. Tests

One new file, `tests/test_t12_free_band.py`, two cases, with the fixture of `tests/test_t11_tie_break.py` plus `cert_tie_mode = 'free'`.

1. **Start.** Fresh model:
   - the switched greedy solution equals the one with `theta_override='fixed'`, and `tie_override` is 0;
   - at the switch state every candidate of the policy has margin < ε, and its log-probabilities equal the softmax of $S_i/\tau$ over the band.
2. **Free choice and consistency.** After `normal_` on the cert head weight (std 0.05) and on the tie head's last layer with a large std (3.0):
   - over 64 sampled actions per late state, every sampled item has margin < ε;
   - at least one late greedy pick differs from the certificate's leader and has margin < ε;
   - `late_start` + greedy `late_rollouts` reproduce the switched greedy `episode` (profit, sequence, late and prefix steps);
   - with `tie_enabled = False` every late pick is the certificate's leader;
   - from a fresh model, one sampled `late_rollouts` + `late_loss` backward gives a finite, non-zero gradient on the head's last-layer weight.

Run the existing suites once. `tests/test_t11_tie_break.py` must pass unmodified.

---

## 6. Runs

**Codex:** the two tests, the existing suites, and one timing check: one update each at M = 30 with N = 50, 100, 150, batch 64, `late_cert`, horizon 16, `--tie_break --tie_mode free`. Report the three times and the projected hours for run B:

- Projection = 3,750 × mean over nine shapes, using T11's measured medians for M = 5 (10.3, 12.0, 14.8 s) and M = 10 (10.7, 13.0, 16.3 s).
- The budget rule halves the batch at update 250 if the projection exceeds 24 h, that is if the mean update exceeds 23.0 s. With the T11 figures this needs M = 30 updates above about 43 s on average.
- If the projection exceeds 24 h, report before the user starts run B. A halved batch would make run B differ from run A in one more respect.

**User,** from the project root. Output directories must not exist. Runs A and B are independent and can be started in either order.

```powershell
$py = 'D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe'
$gate = @('--train','--decision','cert','--signal','late_cert','--tie_break','--tie_mode','free','--probe_dims','30',
          '--accept-void-ceiling','docs/T9_DICTIONARY_DECISION.md','--lp_backend','cuda_graph','--cuda_device','0',
          '--dictionary','results/t9_dictionary','--measure','results/t9_measure','--output','results/t12_configs')
$eval = @('--lp_backend','cuda_graph','--device','cuda:0','--dictionary','results/t9_dictionary')

# A. T12-free: the mechanism alone (T11 took 9.6 h).
& $py scripts/run_t10.py @gate

# B. T12: the mechanism with M = 30 in training.
& $py scripts/run_t10.py @gate --train_dims 5 10 30

# A, best and last, against the matching T11 checkpoints.
& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_late_cert_s1234/best.pt --tag best --label T12-free `
    --control_rows results/t11_tie_best/rows.jsonl --control_arm T11-tie @eval --output results/t12_free_best
& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_late_cert_s1234/last.pt --tag last --label T12-free `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --control_rows results/t11_tie_last/rows.jsonl --control_arm T11-tie @eval --output results/t12_free_last

# B, best and last, against the matching T12-free checkpoints.
& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_m30_late_cert_s1234/best.pt --tag best --label T12 `
    --control_rows results/t12_free_best/rows.jsonl --control_arm T12-free @eval --output results/t12_m30_best
& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_m30_late_cert_s1234/last.pt --tag last --label T12 `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --control_rows results/t12_free_last/rows.jsonl --control_arm T12-free @eval --output results/t12_m30_last

# Curves and readings.
& $py scripts/t9_report.py --run runs/t12_free_late_cert_s1234 --output results/t12_free_training_curves
& $py scripts/t9_report.py --run runs/t12_free_m30_late_cert_s1234 --output results/t12_m30_training_curves
& $py scripts/t12_summary.py
```

Check at update 0 of both runs that `validation_gap` is 0.9825. After each run, `meta.json` must show `status=complete`, the expected `actual_updates`, and no `evictions` in `LP_runtime`.

There is no head-off evaluation in T12. R3 already established the attribution.

---

## 7. Reading

### 7.1 Readings, fixed now

As in T11, Chu comparisons use the per-instance mean of the best and last checkpoints, which depends less on checkpoint selection. Checkpoint noise within one run is about 0.010 pp.

| Reading | Question | Definition | Reference | Met if |
| --- | --- | --- | ---: | --- |
| P1 | Mechanism, validation | T12-free mean validation gap over the 31 evaluations at updates 1000–2500 | T11 0.470 (SE 0.005) | ≤ 0.450 |
| P2 | Mechanism, Chu 270 | T12-free against T11, paired | T11 0.361 | Lower by ≥ 0.03 pp, Wilcoxon p < 0.05 |
| P3 | M = 30 in training, on M = 30 | T12 against T12-free on the 90 Chu M = 30 instances, paired | T12-free | Lower, p < 0.05 |
| P4 | M = 30 in training, cost on M = 5, 10 | T12 against T12-free on Chu 180, paired | T12-free | Mean difference ≤ +0.02 pp |

Where the thresholds come from: 0.450 is 0.02 below T11, about three standard errors of the difference between two plateau means; 0.03 pp is three times the checkpoint noise, as in R2; 0.02 pp is twice it.

### 7.2 Outcomes

| Outcome | Reading | Next |
| --- | --- | --- |
| P1 and P2 met | The bound was limiting; free choice in the band is adopted | T12 is the method arm if P3 and P4 are met |
| P1, P2 not met, T12-free within ±0.03 pp of T11 | The saturation in T11 was not a capacity limit | Report `tie_margin` and `tie_delta` by steps from the end. The next lever is then the signal or exploration, not the head's freedom |
| T12-free higher than T11 by ≥ 0.03 pp, p < 0.05 | The bound was acting as a useful constraint | Report. The method arm reverts to `bounded`; run B still answers P3 and P4 |
| P3 met, P4 met | Training on M = 30 helps M = 30 without cost elsewhere | M = 30 stays in the distribution |
| P3 met, P4 not | A trade-off between M classes | Report by M; the user decides |
| P3 not met | The M = 30 gap is not a coverage problem | Report the probe curves of both runs |
| One of P1, P2 met | Indeterminate at one seed | Report; no extra run before the user decides |

### 7.3 Reported without thresholds

- Chu 270 mean for T12-free and T12, best and last, and the distance to 0.1%.
- The (M, N) table of §1.3 for both arms: gap, loss in item profits, share of instances at or below 0.1% by N. These are the figures for the deferred decision of §2.4.
- The table of §1.4 for both arms, with `mean_margin_pick`.
- `probe_lp_gap_M30` at update 0 and at the end, for both runs.
- Validation by 500-update window; whether it is still falling at the end of each run.
- `temperature`, `frac_better`, sampled against greedy return.
- Hours, batch reductions, graph evictions.

---

## 8. Not part of T12

| Item | Status |
| --- | --- |
| Restating the objective, dropping the N = 100 gap, N = 1000 / 10000 datasets | Deferred by the user (§2.4). |
| Wider or narrower band | Not changed. `tie_margin` will show whether the edge binds. |
| A mechanism for the last two picks, where the band holds one to five items | Open. T12 does not address it. |
| Exploration changes (temperature floor, entropy coefficient) | Not changed, so that each run changes one thing. |
| Longer training on the T11 distribution | Not run. T12's validation windows show whether the curve is still falling. |
| M = 20, larger N in training | Not requested. |
| The head without attention as a control; head-off evaluation; more seeds | Not in T12. |
| Ranking losses, lookahead teachers, exact labels, new exact solves, new LP work per step | Excluded by the user. |

---

## 9. Report back

1. Files changed and commit hashes, docs and code separately.
2. The two new tests and the existing suites.
3. The three M = 30 update times and the projected hours for run B.
4. Deviations from this document, anything not verified, anything surprising.

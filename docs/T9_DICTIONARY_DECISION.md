# T9 dictionary decision and the command to finish T9

> **Date:** 2026-11-15 · Decision by Claude, for Codex to execute · Basis: `results/t9_dictionary/`, `results/t9_measure/`, `docs/WEAK_DECODER_T9_EXECUTION.md`, `docs/RESEARCH_HANDOFF_TO_CODEX.md` §5.
>
> The user has read the T9-2 results and asked for a basic certificate dictionary and a decision between training `cert` and `v6c`.

## 1. Selected basic dictionary: `cert-basic`

| Field | Value | Source |
| --- | --- | --- |
| Weights $\pi$ over (sur, reg, blk, fill, pair) | (0.30, 0.40, 0.10, 1e-8, 0.20) | `calibration.json` `weights` (two-fold cross-fit, final refit on all 64) |
| Temperature $\tau$ | 0.015625 | `calibration.json` |
| $\tau$ range | [0.00390625, 0.0625] | `calibration.json` |
| Extensions | none | `random_control.csv`, §3 below |
| Training recipe | T8-A item-PG, unchanged | `WEAK_DECODER_T9_EXECUTION.md` §4 |

**Reading of the weights.** Because $\texttt{sur}-\texttt{reg}=\tilde r$ and $\texttt{sur}-\texttt{reg}+\texttt{fill}=\tilde p$, the calibrated family is *asymmetric reduced cost + blocked regret + best partner*. The profit basis (`fill`) is set to zero, which is consistent with the collinearity: profit preference enters through `sur`/`reg`. `blk` carries the I2 term. `pair` carries an achievable lower bound. These are exactly the three directions the T8-A controller moved in the endgame (`theta_step_changes.csv`: blocking 0.123, scarcity 0.095, reduced cost 0.065, profit 0.020), so the compact dictionary keeps an analogue of every channel that was actually active.

**Caveat (recorded, not blocking).** The two cross-fit folds disagree on the `pair` weight (0.50 versus 0.30) and their held-out rewards differ by 0.0014 (0.99014 versus 0.98872). The constant return is a flat function of $\pi$ on this simplex. The chosen value is therefore a plateau point, not an identified optimum; the learned controller, not the constant, is what T9-3 tests.

## 2. The gate is not "failed"; its ceiling criterion is void

`gate.json` reports `base_cert_eligible: false`, driven by `ceiling_condition: false` (cert 0.611/0.596 against E_full 0.332/0.261 plus 0.05). The other criterion passes: `Kstar_minus_G_pp = +0.0253` against the pre-registered bound of 0.10 pp.

The random-basis controls in `random_control.csv` show why the ceiling criterion cannot be used:

| Family | Dims | Ceiling proven / incumbent |
| --- | ---: | ---: |
| cert | 5 | 0.611 / 0.596 |
| cert + 2 random | 7 | 0.052 / 0.162 |
| cert + 8 random | 13 | 0.000 / 0.000 |
| E_min | 4 | 0.428 / 0.463 |
| E_min + 2 random | 6 | 0.117 / 0.077 |
| E_full | 76 | 0.332 / 0.261 |

Two or eight free per-item directions with signed weights make almost any target item reachable, so the oracle ceiling measures the **dimension of the scoring family, not the semantics of its bases**. Consequences, which must be written into the next stage report:

1. T7's reading "E_full's low ceiling is controllability, E_min's is not" is a dimension effect. The "control handles" argument for keeping the rich dictionary (T7 item 5) is withdrawn.
2. The random-control rule as written in the handoff (a real term must beat one random basis by 2×) was applied to certificates that each add one dimension; the random controls add two. No semantic extension could pass, and none did. The rule is recorded as miscalibrated.
3. Dictionary choice therefore rests on what the ceiling cannot measure: constant-arm quality on matched instances, semantic content, and training cost.

Under that criterion:

| Arm | Numbers | Chu180 matched | Chu270 |
| --- | ---: | ---: | ---: |
| K* (cert-basic constant) | 5 | 0.539 | 0.693 |
| D_port (v6 untrained defaults) | 31 / 76 | 0.571 | 0.680 |
| G_port (v6 constant) | 31 / 76 | 0.514 | n/a |
| v6c-G (v6, four groups frozen) | 9 | 0.507 | n/a |
| A (trained) | 31 / 76 | 0.359 | 0.437 |

cert-basic sits 0.025 pp behind G and 0.032 pp ahead of D_port on the same 180 instances, with five numbers against 31. On M = 30 it loses ground at N = 100 and 250 (1.756 vs 1.486 and 0.837 vs 0.785) and gains at N = 500 (0.410 vs 0.422); that stratum is kept in the report.

## 3. Decision: train `cert`, not `v6c`

**Reasons.**

1. It is the dictionary the research question names. The T9 question is whether five certified bases carry the closed-loop control that the rich dictionary needed, once prices are computed rather than learned. `v6c` can only show that deleting four groups costs little; that is a compaction result, not an answer about the interface.
2. `cert` is wired end to end with a calibrated prior, and the cost estimate exists (18–23 h on the cuda_graph backend). `v6c` has no training path: `run_t9.py` accepts only `--decision cert`, and to keep `v6c`'s prior it would also need G's constants injected as the head's initial bias. That is new code and a new route for a run whose expected information is lower.
3. `v6c` contradicts the user's standing instruction (new training is cert-only, no v6/v6c retraining). Reopening it is a separate decision that should be made on evidence, not in advance.
4. The measured cost of compression is small: 0.025 pp behind G at constant, while A itself recovers 0.155 pp over G. If `cert` keeps most of the learning gain, the compact-interface claim holds with a 5-number θ; if it does not, that is a real negative result about whether exact bases can be learned, which `v6c` would only obscure.

**Noted risk.** The trained `cert` must improve on its own constant by about 0.18 pp to match A. The v6 family achieved 0.155 pp from a stronger prior with 31 directions. A landing point of 0.40–0.45 on Chu270 is the realistic success case; matching A is the strong case.

**Gate override.** Training is started with the measurement gates in force (LP p95 0.0023 items, `LP_gate_passed`, no price contradiction, A/B P1 retention 1.059/1.064 recorded) and the ceiling criterion explicitly waived, with this document as the reason. `gate.json` and every measurement artefact stay unmodified.

## 4. Code change Codex must make first

`scripts/run_t9.py` currently aborts on `not gate['base_cert_eligible']`. Add:

```python
p.add_argument('--accept-void-ceiling', metavar='DECISION_DOC',
               help='Required to train when the only failed gate criterion is ceiling_condition')
```

and, where the gate is checked:

```python
ceiling_only = (not gate['base_cert_eligible'] and gate['ceiling_condition'] is False
                and gate['Kstar_minus_G_pp'] <= 0.10)
override = None
if ceiling_only and a.accept_void_ceiling:
    doc = Path(resolve_path(a.accept_void_ceiling))
    if not doc.is_file():
        raise ValueError('Decision document not found')
    override = {'reason': 'ceiling criterion void under random-basis controls',
                'decision_doc': str(doc), 'decision_doc_sha256': sha256_file(doc),
                'Kstar_minus_G_pp': gate['Kstar_minus_G_pp']}
if a.decision != 'cert' or gate['smoke_only'] or (not gate['base_cert_eligible'] and override is None):
    raise ValueError('Training blocked: require reviewed formal cert gate and explicit --decision cert')
```

Pass `override` into `trainer.gate_provenance` so `meta.json` records that the ceiling criterion was waived and by which document. Everything else in the entry point stays as it is: the measurement checks are not relaxed, and no evidence file is edited.

Tests: one new case in `tests/` asserting that a gate with `base_cert_eligible: false, ceiling_condition: false, Kstar_minus_G_pp: 0.05` raises without the flag and proceeds with it, and that a gate with `Kstar_minus_G_pp: 0.2` raises either way.

## 5. Commands to finish T9 (Windows, project root)

```powershell
$py = 'D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe'

# 1. Train cert-basic (2500 updates, seed 1234; ~18-23 h on the laptop 5090).
& $py scripts/run_t9.py --train --decision cert `
    --accept-void-ceiling docs/T9_DICTIONARY_DECISION.md `
    --lp_backend cuda_graph --cuda_device 0 `
    --dictionary results/t9_dictionary --measure results/t9_measure `
    --output results/t9_configs_fast

# 2. Evaluate best: D_cert, K*, T9-A on Chu270 + synthetic128, one greedy each.
& $py scripts/eval_t9.py --lp_backend cuda_graph --dictionary results/t9_dictionary `
    --device cuda:0 --output results/t9_best_270_fast

# 3. Last checkpoint, reported separately.
& $py scripts/eval_t9.py --lp_backend cuda_graph --dictionary results/t9_dictionary `
    --checkpoint checkpoints/t9_a_cert_s1234/last.pt --tag last `
    --device cuda:0 --output results/t9_last_270_fast

# 4. Training curves and theta dynamics.
& $py scripts/t9_report.py --run runs/t9_a_cert_s1234 --output results/t9_training_curves

# 5. T9-4 core-prefix diagnostic on the existing A/B checkpoints (inference only).
& $py scripts/run_t9_measure.py --tasks prefix --device cuda:0 --output results/t9_prefix
```

Output directories must not exist beforehand. Step 1 refuses to start if `results/t9_dictionary` or `results/t9_measure` is incomplete, or if `calibration.json` changed after the dictionary gate.

## 6. Decision rule once T9-A results are in

Judged on Chu180 matched (where G and L_v6 exist), with the paired statistics from `eval_t9.py`, then checked on Chu270.

| T9-A result | Reading | Next |
| --- | --- | --- |
| Beats K* by ≥ 0.10 pp (p < 0.05), within-trajectory θ variance dominates, and is within 0.03 pp of A | Five certified numbers carry the closed-loop gain | cert-basic becomes the main dictionary; the postponed ablation matrix runs on it |
| Beats K* by ≥ 0.10 pp but trails A by more than 0.05 pp | Compression costs performance; report the size of the trade | User decides between compactness and performance |
| Within 0.03 pp of K* | The 5-dim families do not learn state dependence | Negative result on the compact interface. If the user wants a compaction result anyway, wire and train v6c as a separate, explicitly approved arm |
| Worse than K* | Check first for a training failure (temperature at a bound, π collapsed to a vertex) before reading it as a dictionary result | Report; no v6c fallback without user approval |

Every arm keeps the (I1) gap decomposition from `eval_t9.py`, so a negative result can say whether the loss is taken regret, skipped regret or priced slack.

## 7. What this decision does not do

- It does not claim `cert` passes the dictionary gate. It records that the gate's ceiling criterion is void and that the remaining criterion passes.
- It does not authorise `v6c` training, multi-seed runs, PPO, search or T9-5.
- It does not modify `gate.json`, `calibration.json`, `random_control.csv`, `oracle_summary.csv` or any other T9-2 artefact.

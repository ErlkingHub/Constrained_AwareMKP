"""Read the completed T10/T11 artifacts and report the registered T11 readings."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mkp_artifacts import sha256_file
from scripts.t5_report import paired_statistics, read_jsonl
from scripts.t9_common import instance_key


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def load_evaluation(root, arm, tag):
    meta = json.loads((root/'meta.json').read_text(encoding='utf-8'))
    path = root/'rows.jsonl'
    if (meta['status'] != 'complete' or meta['smoke_only']
            or meta['arguments']['tag'] != tag or meta['rows_sha256'] != sha256_file(path)):
        raise ValueError(f'Expected completed {tag} evaluation: {root}')
    rows = [r for r in read_jsonl(path) if r['arm'] == arm and r['dataset'] == 'chu']
    by_case = {instance_key(r): r for r in rows}
    if len(rows) != 270 or len(by_case) != 270:
        raise ValueError(f'Require Chu270 for {arm}: {root}')
    return by_case, meta


def matched(reference, cases):
    if reference.keys() != cases.keys():
        raise ValueError('Evaluation case keys differ')
    for key, row in reference.items():
        if any(row[field] != cases[key][field] for field in ('data_sha256','reference','M','N')):
            raise ValueError(f'Unmatched instance/reference: {key}')


def training_reading(root, tie):
    meta = json.loads((root/'meta.json').read_text(encoding='utf-8'))
    if (meta['status'] != 'complete' or meta['actual_updates'] != 2500
            or meta['recipe']['signal'] != 'late_cert' or bool(meta['recipe'].get('tie_break')) != tie):
        raise ValueError(f'Expected a complete 2,500-step late_cert run: {root}')
    rows = csv_rows(root/'train_log.csv')
    numbered = {int(r['update']): r for r in rows if r['validation_gap'] != ''}
    plateau = [float(numbered[step]['validation_gap']) for step in range(1000, 2501, 50)]
    if not np.isfinite(plateau).all():
        raise ValueError(f'Nonfinite validation gap: {root}')
    result = dict(initial_gap_pct=float(numbered[0]['validation_gap']),
                  plateau_mean_pct=float(np.mean(plateau)), plateau_count=len(plateau),
                  plateau_se_pp=float(np.std(plateau, ddof=1)/np.sqrt(len(plateau))))
    if tie:
        result['last_update_tie'] = {k:float(rows[-1][k]) for k in ('tie_override','tie_band_size','tie_delta')}
    return result


def endpoint_statistics(root, arm, rows):
    worst = max(rows.values(), key=lambda r:r['gap_pct'])
    traces = read_jsonl(root/'traces.jsonl')
    loss = 0.
    for trace in traces:
        if trace['arm'] != arm or trace['dataset'] != 'chu':
            continue
        row = rows[instance_key(trace)]
        remaining = row['steps'] - trace['step'] - 1
        if 1 <= remaining <= 5:
            loss += 100 * sum(trace[key] for key in
                ('own_regret','blocked_regret','dual_reoptimization_gain')) / row['reference']
    return dict(mean_gap_pct=float(np.mean([r['gap_pct'] for r in rows.values()])),
                mean_by_m={m:float(np.mean([r['gap_pct'] for r in rows.values() if r['M']==m]))
                           for m in (5,10,30)},
                worst={k:worst[k] for k in ('id','M','N','gap_pct')},
                loss_1_to_5_pct=loss/len(rows))


def tie_reading(root):
    rows = [r for r in csv_rows(root/'late_tie.csv') if r['dataset']=='chu' and r['M']=='all']
    steps = sum(int(r['steps']) for r in rows)
    if not steps:
        raise ValueError(f'Missing tie diagnostics on Chu270: {root}')
    return dict(override_rate=sum(float(r['override_rate'])*int(r['steps']) for r in rows)/steps,
                by_remaining_picks=[dict(bucket=r['bucket'], steps=int(r['steps']),
                    **{key:float(r[key]) for key in ('override_rate','mean_band_size','mean_delta_pick')}) for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg, path in (
        ('t11_run','runs/t11_tie_late_cert_s1234'), ('t10_run','runs/t10_late_cert_s1234'),
        ('t11_best','results/t11_tie_best'), ('t11_last','results/t11_tie_last'),
        ('t11_off','results/t11_tie_off_best'), ('t10_best','results/t10_late_cert_best'),
        ('t10_last','results/t10_late_cert_last'),
    ):
        p.add_argument('--'+arg, default=Path(path), type=Path)
    args = p.parse_args()
    sources = [
        (args.t11_best,'T11-tie','best'), (args.t11_last,'T11-tie','last'),
        (args.t11_off,'T11-tie-off','best'), (args.t10_best,'T10-cert','best'),
        (args.t10_last,'T10-cert','last'),
    ]
    loaded = [load_evaluation(*source) for source in sources]
    (best, best_meta), (last, last_meta), (off, off_meta), (t10_best, t10_best_meta), (t10_last, t10_last_meta) = loaded
    for cases, meta in loaded[1:]:
        matched(best, cases)
        for field in ('calibration_sha256','reference_rows_sha256'):
            if best_meta[field] != meta[field]:
                raise ValueError(f'Reference or calibration changed: {field}')
    for meta, control in ((best_meta,t10_best_meta), (last_meta,t10_last_meta)):
        if (meta.get('control_rows_sha256') != control['rows_sha256']
                or meta['arguments'].get('no_tie_break', False)
                or not meta['models']['T11-tie']['model']['cert_tie_break']):
            raise ValueError('T11 evaluation must use the head and the matching T10 control')
    if (best_meta['checkpoint_sha256'] != off_meta['checkpoint_sha256']
            or not off_meta['arguments'].get('no_tie_break', False)):
        raise ValueError('R3 requires the same best checkpoint with the head switched off')
    t10_train = training_reading(args.t10_run, False)
    t11_train = training_reading(args.t11_run, True)
    r1 = t11_train['plateau_mean_pct'] <= .540
    r2 = paired_statistics([((best[k]['gap_pct']+last[k]['gap_pct'])
                             -(t10_best[k]['gap_pct']+t10_last[k]['gap_pct']))/2 for k in best])
    r2['T11_mean_gap_pct'] = float(np.mean([(best[k]['gap_pct']+last[k]['gap_pct'])/2 for k in best]))
    r2['T10_cert_mean_gap_pct'] = float(np.mean([(t10_best[k]['gap_pct']+t10_last[k]['gap_pct'])/2 for k in best]))
    r2['met'] = r2['mean_gap_delta_pp'] <= -.03 and r2['wilcoxon_two_sided_p'] < .05
    r3 = paired_statistics([best[k]['gap_pct']-off[k]['gap_pct'] for k in best])
    r3['met'] = r3['mean_gap_delta_pp'] < 0 and r3['wilcoxon_two_sided_p'] < .05
    tie = {tag:tie_reading(path) for tag,path in (('best',args.t11_best), ('last',args.t11_last))}
    rate = tie['best']['override_rate']
    if r1 and r2['met']:
        reading = ('All three readings met' if r3['met'] else
                   'R1/R2 met; same-checkpoint ablation does not support item-level attribution')
    elif r1 or r2['met']:
        reading = 'One of R1/R2 met; indeterminate at seed 1234'
    elif rate >= .05:
        reading = 'R1/R2 not met despite at least 5% late overrides'
    elif rate < .01:
        reading = 'R1/R2 not met; fewer than 1% of late picks changed'
    else:
        reading = 'R1/R2 not met; late override rate between 1% and 5%'
    result = dict(R1=dict(T10_cert=t10_train,T11=t11_train,met=r1,
                          initial_matches_kstar=round(t11_train['initial_gap_pct'],4)==.9825
                          and abs(t11_train['initial_gap_pct']-t10_train['initial_gap_pct']) <= 1e-6),
                  R2=r2,R3=r3,reading=reading,tie_diagnostics=tie,
                  endpoints={str(root):endpoint_statistics(root,arm,rows)
                             for (root,arm,_),(rows,_) in zip(sources,loaded)})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

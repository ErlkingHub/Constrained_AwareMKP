"""Read completed T11/T12 artifacts and print the registered T12 readings as JSON."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.t5_report import paired_statistics, read_jsonl
from scripts.t8_data import MATCH_FIELDS
from scripts.t9_common import context, instance_key
from scripts.t11_summary import csv_rows, load_evaluation, matched, training_reading


def load_endpoint(root, arm, tag, canonical):
    chu, meta = load_evaluation(root, arm, tag)
    rows = [row for row in read_jsonl(root/'rows.jsonl') if row['arm'] == arm]
    by_case = {instance_key(row): row for row in rows}
    if len(rows) != len(canonical) or by_case.keys() != canonical.keys():
        raise ValueError(f'Expected complete Chu270 and synthetic128 for {arm}: {root}')
    for key, info in canonical.items():
        if any(by_case[key][field] != info[field] for field in MATCH_FIELDS):
            raise ValueError(f'Mismatched data or reference for {key}: {root}')
    model = meta['models'][arm]['model']
    mode = 'bounded' if arm == 'T11-tie' else 'free'
    if (not model['cert_tie_break'] or model.get('cert_tie_mode', 'bounded') != mode
            or meta['arguments'].get('no_tie_break', False)):
        raise ValueError(f'Expected tie mode {mode} with the head on: {root}')
    synthetic = [row for key, row in by_case.items() if key[0] == 'synthetic_N100']
    return chu, synthetic, meta


def mean_field(rows, field):
    return float(np.mean([float(row[field]) for row in rows]))


def share_at_target(rows):
    return float(np.mean([row['gap_pct'] <= .1 for row in rows]))


def endpoint_statistics(chu, synthetic, mean_item_profit):
    rows = list(chu.values())
    grouped = {field: defaultdict(list) for field in ('M', 'N', 'tightness')}
    shapes = defaultdict(list)
    for key, row in chu.items():
        unit = mean_item_profit[key]
        item_metrics = dict(gap_pct=row['gap_pct'], loss_items=(row['reference']-row['objective'])/unit,
                            allowance_items=.001*row['reference']/unit)
        for field in grouped:
            grouped[field][row[field]].append(item_metrics)
        shapes[row['M'], row['N']].append(item_metrics)
    gap = mean_field(rows, 'gap_pct')
    worst = max(rows, key=lambda row: row['gap_pct'])
    item_metrics = [row for group in shapes.values() for row in group]
    return dict(
        chu270_mean_gap_pct=gap, distance_to_target_pp=gap-.1,
        **{f'mean_gap_pct_by_{field}': {value: mean_field(group, 'gap_pct')
                                      for value, group in sorted(groups.items())}
           for field, groups in grouped.items()},
        by_M_N=[dict(M=m, N=n, count=len(group), mean_gap_pct=mean_field(group, 'gap_pct'),
                     mean_loss_items=mean_field(group, 'loss_items'),
                     mean_allowance_items=mean_field(group, 'allowance_items'),
                     share_at_or_below_0_1_pct=share_at_target(group))
                for (m, n), group in sorted(shapes.items())],
        mean_loss_items=mean_field(item_metrics, 'loss_items'),
        mean_allowance_items=mean_field(item_metrics, 'allowance_items'),
        mean_loss_items_by_N={n: mean_field(group, 'loss_items') for n, group in sorted(grouped['N'].items())},
        share_at_or_below_0_1_pct=share_at_target(rows),
        share_at_or_below_0_1_pct_by_N={n: share_at_target(group)
                                      for n, group in sorted(grouped['N'].items())},
        p90_gap_pct=float(np.quantile([row['gap_pct'] for row in rows], .9)),
        worst={k: worst[k] for k in ('id', 'M', 'N', 'tightness', 'gap_pct')},
        synthetic128_mean_gap_pct=mean_field(synthetic, 'gap_pct'))


def t12_training(root, dims):
    meta = json.loads((root/'meta.json').read_text(encoding='utf-8'))
    updates = 1250*len(dims)
    conf = meta['config']
    validation = conf['train']
    recipe = meta['recipe']
    if (meta['status'] != 'complete' or meta['actual_updates'] != updates
            or meta['validation_every_updates'] != 50 or recipe['signal'] != 'late_cert'
            or not recipe['tie_break'] or recipe['tie_mode'] != 'free' or recipe['horizon'] != 16
            or conf['env']['train_dims'] != dims or validation['val_instances'] != 64
            or validation['val_dims'] != [5, 10] or validation['probe_dims'] != [30]
            or [entry['M'] for entry in meta['probe']] != [30]):
        raise ValueError(f'Expected complete T12 run on M={dims}: {root}')
    rows = csv_rows(root/'train_log.csv')
    if [int(row['update']) for row in rows] != list(range(updates+1)):
        raise ValueError(f'Incomplete update log: {root}')
    val = {int(row['update']): row for row in rows if row['validation_gap']}
    if list(val) != list(range(0, updates+1, 50)):
        raise ValueError(f'Incomplete 50-update validation log: {root}')
    windows = []
    for start in range(0, updates, 500):
        end = min(start+500, updates)
        group = [val[step] for step in range(start+50, end+1, 50)]
        windows.append(dict(first_update=start+50, last_update=end, count=len(group),
                            validation_gap_pct=mean_field(group, 'validation_gap')))
    late = rows[-500:]
    diagnostic = [row for row in late if row['R_mean']]
    probe_key = 'probe_lp_gap_M30'
    probe = dict(initial_pct=float(val[0][probe_key]), final_pct=float(val[updates][probe_key]),
                 last_1500_mean_pct=mean_field([val[step] for step in range(updates-1450, updates+1, 50)],
                                               probe_key), last_1500_count=30)
    initial = float(val[0]['validation_gap'])
    report = dict(initial_gap_pct=initial, initial_matches_kstar=round(initial, 4)==.9825,
                  validation_windows=windows,
                  final_window_below_previous=windows[-1]['validation_gap_pct'] < windows[-2]['validation_gap_pct'],
                  probe_lp_gap_M30=probe,
                  last_500_update_means={field: mean_field(late, field) for field in
                        ('tie_override', 'tie_band_size', 'tie_delta', 'tie_margin', 'temperature')},
                  last_500_matched_diagnostics=dict(count=len(diagnostic),
                        **{field: mean_field(diagnostic, field) for field in ('sample_reward', 'R_mean', 'frac_better')}),
                  elapsed_hours=meta['elapsed_hours'], GPU_hours=meta['GPU_hours'], reductions=meta['reductions'],
                  LP_runtime={'evictions': 0, **meta['LP_runtime']})
    return report, val, meta


def late_diagnostics(root, arm):
    table = {}
    for name, fields in (
        ('late_tie', ('steps', 'override_rate', 'mean_band_size', 'mean_delta_pick', 'mean_margin_pick')),
        ('late_loss', ('count', 'own_regret', 'blocked_regret', 'dual_reoptimization_gain', 'total')),
    ):
        rows = [row for row in csv_rows(root/(name+'.csv')) if row['arm'] == arm and row['dataset'] == 'chu']
        if not rows:
            raise ValueError(f'Missing Chu diagnostics in {root}/{name}.csv')
        table[name] = [dict(M=row['M'], bucket=row['bucket'],
                            **{field: (int if field in ('steps', 'count') else float)(row[field])
                               for field in fields}) for row in rows]
    return table


def paired_check(learned, control, keys):
    # Compute each case's best/last mean before the paired test.
    def means(endpoints):
        return [(endpoints['best'][0][key]['gap_pct']+endpoints['last'][0][key]['gap_pct'])/2 for key in keys]

    a, b = np.asarray(means(learned)), np.asarray(means(control))
    return dict(learned_mean_gap_pct=float(a.mean()), control_mean_gap_pct=float(b.mean()),
                **paired_statistics(a-b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/t8_best_270')
    parser.add_argument('--instances_dir', default='results/t5_v6')
    parser.set_defaults(limit=0)
    groups = {'t11': ('T11-tie', 't11_tie'), 'free': ('T12-free', 't12_free'), 'm30': ('T12', 't12_m30')}
    for name, (_, stem) in groups.items():
        for tag in ('best', 'last'):
            parser.add_argument(f'--{name}_{tag}', type=Path, default=Path(f'results/{stem}_{tag}'))
    for name, stem in (('t11', 't11_tie'), ('free', 't12_free'), ('m30', 't12_free_m30')):
        parser.add_argument(f'--{name}_run', type=Path, default=Path(f'runs/{stem}_late_cert_s1234'))
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        records, _, _ = context(args)
    canonical = {instance_key(info): info for info, _, _, _ in records}
    units = {instance_key(info): float(np.mean(profits)) for info, profits, _, _ in records}
    evaluations, endpoints = {}, {}
    for name, (arm, _) in groups.items():
        evaluations[name], endpoints[arm] = {}, {}
        for tag in ('best', 'last'):
            path = getattr(args, f'{name}_{tag}')
            cases, syn, meta = load_endpoint(path, arm, tag, canonical)
            evaluations[name][tag] = cases, syn, meta
            report = endpoint_statistics(cases, syn, units)
            if name != 't11':
                report['late_diagnostics'] = late_diagnostics(path, arm)
            endpoints[arm][tag] = report
    reference, _, reference_meta = evaluations['t11']['best']
    for name, group in evaluations.items():
        for tag, (cases, _, meta) in group.items():
            matched(reference, cases)
            if any(meta[field] != reference_meta[field] for field in ('calibration_sha256', 'reference_rows_sha256')):
                raise ValueError(f'Mismatched calibration or reference: {name} {tag}')
            if name != 't11':
                control = evaluations['t11' if name == 'free' else 'free'][tag][2]
                if meta['control_rows_sha256'] != control['rows_sha256']:
                    raise ValueError(f'Mismatched evaluation control: {name} {tag}')
    free, validation, free_meta = t12_training(args.free_run, [5, 10])
    m30, _, m30_meta = t12_training(args.m30_run, [5, 10, 30])
    if free_meta['probe'] != m30_meta['probe'] or free_meta['validation'] != m30_meta['validation']:
        raise ValueError('The two T12 runs require identical validation and probe populations')
    t11 = training_reading(args.t11_run, True)
    plateau = [float(validation[step]['validation_gap']) for step in range(1000, 2501, 50)]
    p1 = dict(T11_mean_gap_pct=t11['plateau_mean_pct'], T12_free_mean_gap_pct=float(np.mean(plateau)),
              count=len(plateau), T12_free_se_pp=float(np.std(plateau, ddof=1)/np.sqrt(len(plateau))))
    p1['met'] = p1['T12_free_mean_gap_pct'] <= .450
    p2 = paired_check(evaluations['free'], evaluations['t11'], list(reference))
    p2['met'] = p2['mean_gap_delta_pp'] <= -.03 and p2['wilcoxon_two_sided_p'] < .05
    m30_keys = [key for key, row in reference.items() if row['M'] == 30]
    chu180_keys = [key for key, row in reference.items() if row['M'] in (5, 10)]
    p3 = paired_check(evaluations['m30'], evaluations['free'], m30_keys)
    p3['met'] = p3['mean_gap_delta_pp'] < 0 and p3['wilcoxon_two_sided_p'] < .05
    p4 = paired_check(evaluations['m30'], evaluations['free'], chu180_keys)
    p4['met'] = p4['mean_gap_delta_pp'] <= .02
    print(json.dumps(dict(P1=p1, P2=p2, P3=p3, P4=p4,
                          training={'T11-tie': t11, 'T12-free': free, 'T12': m30}, endpoints=endpoints),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

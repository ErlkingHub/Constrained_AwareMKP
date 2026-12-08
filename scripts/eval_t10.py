"""Evaluate a late regulator on one greedy trajectory for Chu270 and synthetic128."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mkp_artifacts import sha256_file, write_json
from mkp_config import config_from_dict, resolve_path
from mkp_Model import build_model
from mkp_t8_train import CERT_SCHEMA, LATE_SCHEMA
import mkp_lp_runtime
from scripts.eval_t8 import Timings
from scripts.profile_t9 import cert_config
from scripts.t5_report import read_jsonl, write_csv
from scripts.t9_common import context, fresh, instance_key, outcome, paired, parser, tensors
from scripts.t9_report import evaluation_report, late_tables

CONTROLS = ('K*', 'T9-A', 'A', 'B', 'L_v6')


def historical_rows(path, tag, records, source, calibration, arm='T9-A'):
    meta = json.loads((path.parent/'meta.json').read_text(encoding='utf-8'))
    if (meta['status'] != 'complete' or meta['smoke_only']
            or meta['arguments']['tag'] != tag or meta['rows_sha256'] != sha256_file(path)
            or meta['reference_rows_sha256'] != sha256_file(source/'rows.jsonl')
            or meta['calibration_sha256'] != sha256_file(calibration)):
        raise ValueError(f'Use complete {arm} rows with matching tag, reference and calibration')
    canonical = {instance_key(r[0]): r[0] for r in records}
    full = [r for r in read_jsonl(path) if r['arm'] == arm]
    if (len(full) != 398 or len(set(map(instance_key, full))) != 398
            or sum(r['dataset'] == 'chu' for r in full) != 270
            or sum(r['dataset'] == 'synthetic_N100' for r in full) != 128):
        raise ValueError(f'{arm} must have a full Chu270 and synthetic128 evaluation')
    rows = [r for r in full if instance_key(r) in canonical]
    if len(rows) != len(canonical) or set(map(instance_key, rows)) != set(canonical):
        raise ValueError(f'Incomplete or duplicate {arm} rows')
    for row in rows:
        info = canonical[instance_key(row)]
        if any(row[k] != info[k] for k in ('data_sha256', 'reference', 'M', 'N', 'tightness', 'reference_proven')):
            raise ValueError(f'{arm} row differs from the frozen evaluation instance/reference')
    return rows, meta['checkpoint_sha256']


def late_lengths(rows, label):
    groups = defaultdict(list)
    for row in rows:
        if row['arm'] != label:
            continue
        for m, n in (('all', 'all'), (row['M'], row['N'])):
            groups[row['dataset'], m, n].append(row['late_steps'])
    return [dict(dataset=d, arm=label, M=m, N=n, count=len(v), min=min(v),
                 p10=float(np.quantile(v, .1)), median=float(np.median(v)),
                 p90=float(np.quantile(v, .9)), max=max(v))
            for (d, m, n), v in groups.items()]


def switch_check(rows, lengths, baseline, label, smoke):
    _, stats = paired(rows + baseline, [(label, 'T9-A')])
    syn = next((r for r in stats if r['dataset'] == 'synthetic_N100' and r['M'] == r['N'] == 'all'), None)
    classes = [r for r in lengths if r['M'] != 'all']
    failures = [r for r in classes if r['p10'] < 10 or r['median'] > 24]
    return dict(smoke_only=smoke, passed=bool(not smoke and len(classes) == 11 and not failures
                                             and syn and syn['count'] == 128
                                             and syn['mean_gap_delta_pp'] <= .05),
                synthetic_paired=syn, length_failures=failures)


def main():
    p = parser(__doc__, 'results/t10_eval')
    p.add_argument('--dictionary', default='results/t9_dictionary')
    p.add_argument('--arms', nargs='+', choices=('K*', 'learned'), default=['K*', 'learned'])
    p.add_argument('--label', default='T10')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--tag', choices=('best', 'last'), default='best')
    p.add_argument('--late_horizon', type=int)
    p.add_argument('--t9_rows', default='results/t9_best_270_fast/rows.jsonl')
    p.add_argument('--control_rows')
    p.add_argument('--control_arm')
    p.add_argument('--no_tie_break', action='store_true')
    p.add_argument('--lp_backend', choices=('eager', 'cuda_graph'), default='eager')
    args = p.parse_args()
    if len(args.arms) != len(set(args.arms)) or args.label in (*CONTROLS, 'D_port', 'G_port'):
        p.error('Use unique arms and a label distinct from the baselines')
    if args.late_horizon is not None and args.late_horizon < 0:
        p.error('Late horizon must be nonnegative')
    if bool(args.control_rows) != bool(args.control_arm):
        p.error('Provide both --control_rows and --control_arm')
    if args.control_arm in (*CONTROLS, 'D_port', 'G_port', args.label):
        p.error('Control arm must be distinct from the evaluated and builtin arms')
    device = torch.device(args.device)
    torch.set_num_threads(2)
    mkp_lp_runtime.set_backend(args.lp_backend)
    records, baselines, root = context(args)
    calibration = Path(resolve_path(args.dictionary))/'calibration.json'
    if json.loads(calibration.read_text(encoding='utf-8'))['smoke_only'] and not args.limit:
        raise ValueError('Formal evaluation requires formal calibration')
    historical_path = Path(resolve_path(args.t9_rows))
    t9, historical_checkpoint_sha = historical_rows(historical_path, args.tag, records, root, calibration)
    controls = CONTROLS
    if args.control_rows:
        control_path = Path(resolve_path(args.control_rows))
        control, _ = historical_rows(control_path, args.tag, records, root, calibration, args.control_arm)
        baselines += control
        controls += (args.control_arm,)
    path = Path(resolve_path(args.checkpoint))
    if path.name != args.tag+'.pt':
        raise ValueError('Keep best and last separate')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['schema'] not in (CERT_SCHEMA, LATE_SCHEMA):
        raise ValueError('Requires a T9 or late-stage T10 cert checkpoint')
    if args.no_tie_break and not checkpoint['config']['model'].get('cert_tie_break', False):
        raise ValueError('--no_tie_break requires a checkpoint with a tie-break head')
    checkpoint_sha = sha256_file(path)
    if checkpoint['schema'] == CERT_SCHEMA and args.late_horizon == 16 and checkpoint_sha != historical_checkpoint_sha:
        raise ValueError('G1 needs the same T9 checkpoint as the ungated rows')
    dest, meta = fresh(args.output, args)
    meta.update(reference_rows_sha256=sha256_file(root/'rows.jsonl'),
                calibration_sha256=sha256_file(calibration),
                t9_rows_sha256=sha256_file(historical_path), checkpoint_sha256=checkpoint_sha,
                checkpoint_update=checkpoint['update'], models={})
    if args.control_rows:
        meta['control_rows_sha256'] = sha256_file(control_path)
    rows, traces = [], []
    try:
        with (dest/'rows.jsonl').open('w', encoding='utf-8') as raw, (dest/'traces.jsonl').open('w', encoding='utf-8') as trace_file:
            for arm in args.arms:
                learned = arm == 'learned'
                label = args.label if learned else 'K*'
                cfg = config_from_dict(checkpoint['config']) if learned else cert_config(calibration)
                if learned and args.late_horizon is not None:
                    cfg.model.cert_late_horizon = args.late_horizon
                cfg.device.lp_backend = args.lp_backend
                model = build_model(cfg)
                if learned:
                    model.load_state_dict(checkpoint['model'], strict=True)
                    if args.no_tie_break:
                        model.executor_engine.tie_enabled = False
                model = model.to(device).eval()
                meta['models'][label] = cfg.to_dict()
                for record in records:
                    info = record[0]
                    with torch.no_grad(), Timings(SimpleNamespace(v6_engine=model.executor_engine), device) as timing:
                        result = model(None, tensors(record, device), decode='greedy',
                                       theta_override=None if learned else 'fixed', return_trace=learned)
                    solution = result['solution'][0].cpu().numpy()
                    remaining = record[3] - record[2][solution].sum(0)
                    if np.any(remaining < -1e-8) or ((record[2] <= remaining).all(1) & ~solution).any():
                        raise ValueError('Invalid greedy construction')
                    switched = 'late_steps' in result
                    row = outcome(info, label, result, timing.total,
                                  time_lp_s=timing.lp_seconds, lp_solves=timing.calls,
                                  time_controller_s=max(0., timing.controller_seconds-timing.controller_lp),
                                  late_steps=int(result['late_steps'][0]) if switched else (result['steps'] if learned else 0),
                                  prefix_steps=int(result['prefix_steps'][0]) if switched else (0 if learned else result['steps']))
                    row.update({k: result[k] for k in ('tie_override','tie_band_size','tie_delta') if k in result})
                    rows.append(row)
                    raw.write(json.dumps(row)+'\n')
                    for trace in result['trace']:
                        step = {**{k: info[k] for k in ('dataset','id','M','N','tightness')}, 'arm': label,
                                'step': trace['step'], 'tau_cap': trace['tau_cap'][0],
                                'theta': {n: v[0] for n, v in trace['theta'].items()},
                                **{n: trace[n][0] for n in ('own_regret','blocked_regret','dual_reoptimization_gain')}}
                        if 'tight' in trace:
                            step['tight'] = trace['tight'][0]
                        for field in ('override','band_size','delta_pick','margin_pick'):
                            if field in trace:
                                step[field] = trace[field][0]
                        traces.append(step)
                        trace_file.write(json.dumps(step)+'\n')
                    raw.flush()
                    trace_file.flush()
                    print(f"T10 {label} {info['dataset']}/{info['id']}: {row['gap_pct']:.4f}%", flush=True)
                del model
        history = read_jsonl(Path(resolve_path(args.instances_dir))/'attribution/rows.jsonl')
        evaluation_report(dest, rows, traces, baselines + t9, records, history, learned=args.label, controls=controls)
        late_tables(dest, rows, traces, args.label)
        lengths = late_lengths(rows, args.label)
        write_csv(dest/'late_length.csv', lengths)
        if args.late_horizon == 16 and checkpoint['schema'] == CERT_SCHEMA and lengths:
            write_json(dest/'g1.json', switch_check(rows, lengths, t9, args.label, bool(args.limit)))
        meta.update(status='complete', rows_sha256=sha256_file(dest/'rows.jsonl'))
    except Exception as exc:
        meta.update(status='failed', error=repr(exc))
        raise
    finally:
        meta['LP_runtime'] = mkp_lp_runtime.statistics()
        write_json(dest/'meta.json', meta)


if __name__ == '__main__':
    main()

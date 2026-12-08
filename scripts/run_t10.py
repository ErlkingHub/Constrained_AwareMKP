"""Prepare T10 late-stage cert training using the existing T9 gate artifacts."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mkp_artifacts import write_json,source_provenance,sha256_file
from mkp_config import resolve_path,get_device,config_from_dict
from scripts.profile_t9 import cert_config
from mkp_late_stage import LATE_SIGNALS

CEILING_OVERRIDE_MAX_KSTAR_G_PP=0.10


def ceiling_override(gate,document):
    """Return the audit record for a waived ceiling_condition, or None.

    Only the ceiling criterion may be waived, only when it is the sole failure,
    only when the constant-arm criterion passed, and only with an existing
    decision document whose digest is recorded. Every other gate stays strict.
    """
    eligible=bool(gate.get('base_cert_eligible'))
    ceiling_only=(not eligible and gate.get('ceiling_condition') is False
                  and isinstance(gate.get('Kstar_minus_G_pp'),(int,float))
                  and gate['Kstar_minus_G_pp']<=CEILING_OVERRIDE_MAX_KSTAR_G_PP)
    if not document:
        return None
    if not ceiling_only:
        raise ValueError('--accept-void-ceiling is only valid when ceiling_condition is the sole failure')
    path=Path(resolve_path(document))
    if not path.is_file():
        raise ValueError(f'Decision document not found: {path}')
    return {'reason':'ceiling criterion void under random-basis controls',
            'decision_doc':str(path),'decision_doc_sha256':sha256_file(path),
            'Kstar_minus_G_pp':float(gate['Kstar_minus_G_pp'])}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dictionary',default='results/t9_dictionary')
    p.add_argument('--measure',default='results/t9_measure');p.add_argument('--output',default='results/t10_configs')
    p.add_argument('--train',action='store_true');p.add_argument('--decision',choices=('cert',),help='Explicit user/Claude selection after reviewing formal gates')
    p.add_argument('--cuda_device',type=int,default=0)
    p.add_argument('--lp_backend',choices=('eager','cuda_graph'),default='eager')
    p.add_argument('--accept-void-ceiling',metavar='DECISION_DOC',default='',
                   help='Waive ONLY a failed ceiling_condition, citing the reviewed decision document')
    p.add_argument('--signal', choices=LATE_SIGNALS, required=True)
    p.add_argument('--tie_break', action='store_true', help='Enable the T11 late-stage preference head')
    p.add_argument('--tie_mode', choices=('bounded','free'), default='bounded')
    p.add_argument('--train_dims', nargs='+', type=int, default=[5,10])
    p.add_argument('--probe_dims', nargs='*', type=int, default=[])
    a=p.parse_args()
    if a.tie_mode == 'free' and not a.tie_break:
        p.error('--tie_mode free requires --tie_break')
    if a.train_dims not in ([5,10], [5,10,30]):
        p.error('--train_dims must be 5 10 or 5 10 30')
    cfg=cert_config();cfg.device.cuda_device=a.cuda_device;cfg.device.lp_backend=a.lp_backend
    cfg.model.cert_late_horizon = 16
    cfg.model.cert_tie_break = a.tie_break
    cfg.model.cert_tie_mode = a.tie_mode
    cfg.env.train_dims = a.train_dims
    cfg.train.signal = a.signal
    cfg.train.probe_dims = a.probe_dims
    cfg.train.steps_per_epoch = 50
    cfg.train.epochs = 25 * len(a.train_dims)
    base = 't12_free' if a.tie_mode == 'free' else ('t11_tie' if a.tie_break else 't10')
    suffix = '_m30' if a.train_dims == [5,10,30] else ''
    cfg.train.run_name = f'{base}{suffix}_{a.signal}_s1234'
    root=Path(resolve_path(a.dictionary));calibration=root/'calibration.json'
    if calibration.exists():
        c=json.loads(calibration.read_text());cfg.model.cert_weights=c['weights'];cfg.model.cert_temperature=c['temperature']
        cfg.model.cert_temperature_min=c['temperature_min'];cfg.model.cert_temperature_max=c['temperature_max']
    dest=Path(resolve_path(a.output));dest.mkdir(parents=True,exist_ok=True);path=dest/(cfg.train.run_name+'.json')
    if path.exists() and config_from_dict(json.loads(path.read_text())).to_dict()!=cfg.to_dict():raise FileExistsError('Preserve different prepared config; use a new output directory')
    cfg.save(str(path));write_json(dest/'meta.json',dict(source=source_provenance(),training_requested=a.train,
        calibration_present=calibration.exists(),configuration='provisional uniform weights until formal calibration; no v6/v6c training',config=cfg.to_dict()))
    print(f'Prepared cert-only config: {path}',flush=True)
    if not a.train:return
    if not calibration.exists():raise ValueError('Training blocked: formal calibration is absent')
    gate=json.loads((root/'gate.json').read_text());measurement=json.loads((Path(resolve_path(a.measure))/'gates.json').read_text())
    override=ceiling_override(gate,a.accept_void_ceiling)
    if a.decision!='cert' or gate['smoke_only'] or (not gate['base_cert_eligible'] and override is None):
        raise ValueError('Training blocked: require reviewed formal cert gate and explicit --decision cert')
    if measurement['smoke_only'] or not measurement['quantities'].get('LP_gate_passed') or measurement.get('stop_if_price_contradiction'):
        raise ValueError('T9-0 measurement gate not passed')
    for arm in ('A','B'):
        if arm+'_P1_retention' not in measurement['quantities']:raise ValueError('Complete T9-0 freeze gate first')
    if gate['calibration']!=c:raise ValueError('Calibration changed after dictionary gate')
    for directory in (root,Path(resolve_path(a.measure))):
        status=json.loads((directory/'meta.json').read_text(encoding='utf-8'))
        if status['status']!='complete' or status['smoke_only']:raise ValueError('Formal jobs must finish completely before training')
    from mkp_Trainer import set_seed
    from mkp_t8_train import T8Trainer
    set_seed(1234);trainer=T8Trainer(cfg,get_device(cfg))
    trainer.gate_provenance={'decision':a.decision,'dictionary_gate_sha256':sha256_file(root/'gate.json'),
        'measurement_gate_sha256':sha256_file(Path(resolve_path(a.measure))/'gates.json'),'calibration_sha256':sha256_file(calibration),
        'ceiling_override':override}
    trainer.fit()


if __name__=='__main__':main()

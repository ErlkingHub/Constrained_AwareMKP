# T10 后期调节运行手册

本轮依据 [T10_LATE_STAGE_REGULATION.md](T10_LATE_STAGE_REGULATION.md)，从 T9 的 `77a515f` 起步，代码提交为 `23409f5`。固定 H=16。每行首次满足残余 LP 的 `primal.sum() <= 16` 后持续使用现有控制器，之前每步由原解码器按 K* 评分。训练将进入后期时的状态复制为 K=16 条采样续程。`late_cert` 用逐步 LP 上界与实际剩余收益之差构造 leave-one-out advantage。`late_pg` 以同实例晚期总收益的均值为基线，作为机制对照。

正式训练从零开始，使用种子 1234、B64、2,500 步，每 50 步在原合成128上验证一次。第 250 步沿用 T9 的 24 小时预测规则。验证只加载 T9 参考缓存，缺失时训练入口会报错。评估复用已有 T9、T8 和 L_v6 记录，新增臂均为楚 270 加合成 128 的单条 greedy。着重确认评估为 `best` 对 `best` 和 `last` 对 `last`。

保留仓库根目录下原有 `results/t8_best_270`、`results/t5_v6`、`results/t9_dictionary`、`results/t9_measure`、`results/t9_best_270_fast`、`results/t9_last_270_fast`、`checkpoints/t9_a_cert_s1234` 和 `cache`。新输出目录使用命令给定的新名称。在 PowerShell 中从仓库根目录运行，每一阶段确认成功后再继续。

## 1. 验证切换并读 G1

```powershell
Set-Location 'C:\Users\Zlb08\.codex\worktrees\6ef2\Constrained_AwareMKP'
$py = 'D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe'

& $py scripts/eval_t10.py --checkpoint checkpoints/t9_a_cert_s1234/best.pt --tag best `
    --late_horizon 16 --label T9-A-H16 --lp_backend cuda_graph --device cuda:0 `
    --dictionary results/t9_dictionary --output results/t10_switch_check

Get-Content results/t10_switch_check/g1.json
Import-Csv results/t10_switch_check/late_length.csv | Format-Table
```

G1 要求合成集两个 M 组以及楚的九个 M/N 组均满足 p10 ≥ 10、median ≤ 24，且合成128 上 H16 相对未切换 T9-A 的 gap 增幅 ≤ 0.05 pp。仅当 `passed=true` 时进入正式训练阶段。未通过时保留分组结果，按指导停止本条实验并报告。

## 2. 两个信号分别计时

```powershell
& $py scripts/profile_t9.py --signal late_cert --late_horizon 16 --lp_backend cuda_graph --device cuda:0 `
    --calibration results/t9_dictionary/calibration.json --output results/t10_profile_late_cert
& $py scripts/profile_t9.py --signal late_pg --late_horizon 16 --lp_backend cuda_graph --device cuda:0 `
    --calibration results/t9_dictionary/calibration.json --output results/t10_profile_late_pg

foreach ($name in 'late_cert','late_pg') {
    $profile = Get-Content "results/t10_profile_$name/meta.json" -Raw | ConvertFrom-Json
    $profile | Select-Object status,primary_update_hours,engineering_range_hours,unchanged_rule_reduces_B_after250
}
```

每个信号在 B64、B32 下各测六种训练形状。用 `primary_update_hours` 读主更新外推，用 `engineering_range_hours` 读含余量的估计。正式训练仍根据前 250 步的实际更新耗时决定批量。T9 实测约 19.3 小时，本轮耗时以新 profile 为准。

## 3. 跑主实验和 best/last 评估

```powershell
& $py scripts/run_t10.py --train --decision cert --signal late_cert `
    --accept-void-ceiling docs/T9_DICTIONARY_DECISION.md --lp_backend cuda_graph --cuda_device 0 `
    --dictionary results/t9_dictionary --measure results/t9_measure --output results/t10_configs

& $py scripts/eval_t10.py --checkpoint checkpoints/t10_late_cert_s1234/best.pt --tag best --label T10-cert `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t10_late_cert_best
& $py scripts/eval_t10.py --checkpoint checkpoints/t10_late_cert_s1234/last.pt --tag last --label T10-cert `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t10_late_cert_last

& $py scripts/t9_report.py --run runs/t10_late_cert_s1234 --output results/t10_training_curves

Import-Csv results/t10_late_cert_best/paired_summary.csv |
    Where-Object { $_.dataset -eq 'chu' -and $_.M -eq 'all' -and $_.N -eq 'all' -and $_.control -in @('T9-A','K*') } |
    Format-Table control,count,mean_gap_delta_pp,wins,ties,losses,wilcoxon_two_sided_p
```

`--measure results/t9_measure` 只读原 T9 门控记录，`--accept-void-ceiling` 使用已有的 [T9 字典决定](T9_DICTIONARY_DECISION.md)。G2 使用楚 270 的 best 对 best。T10-cert 相对 T9-A 的平均 gap 至少下降 0.05 pp 且配对 p<0.05，同时平均 gap 低于 K*，才运行下一节。其他情况按指导报告。可从训练曲线检查 `loss_to_go`、`frac_better`、`entropy`、`late_steps` 和五个权重。

## 4. G2 通过后跑对照并计算 G3

```powershell
& $py scripts/run_t10.py --train --decision cert --signal late_pg `
    --accept-void-ceiling docs/T9_DICTIONARY_DECISION.md --lp_backend cuda_graph --cuda_device 0 `
    --dictionary results/t9_dictionary --measure results/t9_measure --output results/t10_configs_pg
& $py scripts/eval_t10.py --checkpoint checkpoints/t10_late_pg_s1234/best.pt --tag best --label T10-pg `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t10_late_pg_best

$g3 = @'
import json
from pathlib import Path
from mkp_artifacts import sha256_file
from scripts.t5_report import read_jsonl
from scripts.t9_common import instance_key, paired

def load(directory, arm):
    root = Path(directory)
    path = root / 'rows.jsonl'
    meta = json.loads((root / 'meta.json').read_text(encoding='utf-8'))
    if (meta['status'] != 'complete' or meta['smoke_only'] or
        meta['arguments']['tag'] != 'best' or meta['rows_sha256'] != sha256_file(path)):
        raise ValueError(f'Expected complete best evaluation: {root}')
    rows = [r for r in read_jsonl(path) if r['dataset'] == 'chu' and r['arm'] == arm]
    if len(rows) != 270 or len(set(map(instance_key, rows))) != 270:
        raise ValueError(f'Expected Chu270: {root}')
    return rows

cert = load('results/t10_late_cert_best', 'T10-cert')
pg = load('results/t10_late_pg_best', 'T10-pg')
_, stats = paired(cert + pg, [('T10-cert', 'T10-pg')])
result = next(r for r in stats if r['M'] == r['N'] == 'all')
assert result['count'] == 270
result['G3_passed'] = result['mean_gap_delta_pp'] <= -.03 and result['wilcoxon_two_sided_p'] < .05
print(json.dumps(result, indent=2))
'@
& $py -B -c $g3
```

G3 对照的含义是逐步信用能否在相同切换和采样设置下带来额外收益。进一步的跨数据族泛化按指导需另行指定实验。

## 实施检查

指定的三项测试通过，包括不同切换时刻的逐例轨迹一致性和手算 advantage。全套 79 项回归通过。关闭切换的 greedy 和固定种子 sample，以及 H16 下固定 θ override，都与 T9 逐字段相同。CUDA `--limit 2` 检查共评估 10 条轨迹，覆盖三种楚约束维度和两个合成维度，H16 后期为 14–15 步，两个合成案例的相对 gap 为 0 pp。完整 G1 需按上面的正式命令测量。两种信号各做了一次短更新，均有有限且非零梯度。训练入口使用已有 T9 诊断与决定文件核对了配置，两份验证缓存的哈希与 T9 训练记录吻合。正式 profile、训练和评估由用户运行。

新版评估保留逐步 LP 证书分解，省去旧 T9 评估中调用精确 LP 生成的 `gap_identity.csv`。当前训练入口只读现有合成128参考缓存。

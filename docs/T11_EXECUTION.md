# T11 后期近并列裁决运行手册

[实验指导](T10_RESULTS_AND_T11_GUIDANCE.md)以 T10-cert 为对照，沿用固定 H=16 和 `late_cert` 训练。现有控制器输出五个权重和温度。后期新头从同一前向取物品 token 和上下文，在证书分差小于 0.02 的候选上做注意力，再给全部可行物品输出最多 ±0.01 的偏好修正。训练在全部可行物品上采样，greedy 选取带内得分最高的物品。greedy 显式限制带内资格，以处理浮点并列时恰好落在开区间边界的情况。关闭新头时直接使用原证书排序。

训练从零开始。种子 1234，初始 B64，2,500 步，每 50 步按冻结的合成128验证并选 best。第 250 步沿用 T10 的预算规则。先准备已有的 `results/t9_dictionary`、`results/t9_measure`、`results/t8_best_270`、`results/t5_v6`、`results/t9_best_270_fast`、`results/t9_last_270_fast`、`results/t10_late_cert_best`、`results/t10_late_cert_last`、`runs/t10_late_cert_s1234` 和 `cache`。这些运行产物在本地复用。新目录名在首次运行前应为空缺。

## 1. 训练一个 T11 模型

```powershell
Set-Location 'C:\Users\Zlb08\.codex\worktrees\6ef2\Constrained_AwareMKP'
$py = 'D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe'

& $py scripts/run_t10.py --train --decision cert --signal late_cert --tie_break `
    --accept-void-ceiling docs/T9_DICTIONARY_DECISION.md --lp_backend cuda_graph --cuda_device 0 `
    --dictionary results/t9_dictionary --measure results/t9_measure --output results/t11_configs
```

训练日志为 `runs/t11_tie_late_cert_s1234/train_log.csv`。先核对第 0 步验证 gap 是否约为 0.9825%，再跟踪 `tie_override`、`tie_band_size` 和 `tie_delta`。训练结束后确认该目录的 `meta.json` 为 `status=complete` 且 `actual_updates=2500`。

## 2. 运行三次评估

```powershell
# best 对 T10-cert best
& $py scripts/eval_t10.py --checkpoint checkpoints/t11_tie_late_cert_s1234/best.pt --tag best --label T11-tie `
    --control_rows results/t10_late_cert_best/rows.jsonl --control_arm T10-cert `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t11_tie_best

# last 对 T10-cert last
& $py scripts/eval_t10.py --checkpoint checkpoints/t11_tie_late_cert_s1234/last.pt --tag last --label T11-tie `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --control_rows results/t10_late_cert_last/rows.jsonl --control_arm T10-cert `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t11_tie_last

# 在同一 best checkpoint 上关闭裁决头
& $py scripts/eval_t10.py --checkpoint checkpoints/t11_tie_late_cert_s1234/best.pt --tag best --label T11-tie-off `
    --no_tie_break --arms learned `
    --lp_backend cuda_graph --device cuda:0 --dictionary results/t9_dictionary --output results/t11_tie_off_best
```

每个新增臂覆盖完整 Chu270 和合成128，各实例一条 greedy。前两次评估核对历史记录的 tag、哈希和实例配对。第三次使用与第一次相同的 T11 best 权重，只关闭偏好修正。

## 3. 画曲线并读取 R1–R3

```powershell
& $py scripts/t9_report.py --run runs/t11_tie_late_cert_s1234 --output results/t11_training_curves
& $py scripts/t11_summary.py
```

- R1 读取 1000–2500 步 31 次合成验证的平均 gap，阈值为 0.540%。
- R2 先在每个 Chu 实例上取 best 与 last 的均值，再对 T10-cert 的同口径均值做配对。要求改善至少 0.03 pp 且 Wilcoxon p < 0.05。
- R3 配对同一 T11 best checkpoint 开关头的结果，要求开启头时平均 gap 更低且 p < 0.05。

`late_theta.csv`、`late_loss.csv` 和 `late_tie.csv` 按距终点的步数分组。损失分解以参考目标为分母，在组内按实例平均。裁决表中的 `mean_delta_pick` 单位为半个带宽。汇总同时列出头的改选率、M5/M10/M30 平均值、最差实例和倒数 1–5 步的 LP 损失。按指导表判读，没有达到预设读数时先报告结果。

## 实施验证与耗时

两项指定测试通过，全套回归共 81 项通过。验证了零初始化、带宽限制、分段与整条 greedy 一致、同 checkpoint 关闭头以及末层非零梯度。另用临时 checkpoint 在五例工程样本上验证了对照读取和评估输出，用真实 T10 记录复核了合成 plateau 0.57019% 和倒数 1–5 步 LP 损失 0.60151%。

RTX 5090 Laptop GPU 上，以 CUDA Graph 分别计时一次 M10/N100/B64 完整更新。关闭头为 15.13 秒，开启头为 16.01 秒，比例 **1.058**，低于指导的 1.5。两次均记录 326 次 LP 图重放。此计时为单形状、初始化时的实测，正式训练总耗时和 R1–R3 仍需完整运行。原始计时在 `results/t11_profile_cert_control` 和 `results/t11_profile_tie`。

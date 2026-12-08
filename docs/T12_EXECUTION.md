# T12 训练与评估

按 [T12 指导](T11_RESULTS_AND_T12_GUIDANCE.md) 比较两条从零训练的 `late_cert` 运行。A 使用带内自由选择，保持 M5/M10 的训练分布。B 在 A 的基础上加入 M30，让各 M 的期望训练更新次数均为 1,250。两组使用 seed 1234、H16、K16 和初始 B64。每 50 次更新验证一次，使用冻结的 M5/M10 合成 128 例选择 `best.pt`，同时记录同一组 M30 probe 对根 LP 上界的 gap。

| 运行 | 训练 M | 更新数 | 配对对照 |
| --- | --- | ---: | --- |
| A `t12_free_late_cert_s1234` | 5、10 | 2,500 | T11-tie |
| B `t12_free_m30_late_cert_s1234` | 5、10、30 | 3,750 | T12-free |

## 计时和预算

在本机 RTX 5090 Laptop GPU 上，M30/B64/H16/K16 的 N50、N100、N150 一次完整采样训练更新分别为 **24.76、27.78、30.37 秒**。结合指导中的六项 T11 中位数，九形状平均约 17.78 秒，B 的 3,750 次更新投影 **18.52 小时**。这项估算使用各 M30 形状的一批近初始化实例。正式运行的定期贪心诊断、验证和写盘会占用额外时间。第 250 次更新照原规则判断，若实际更新均时推算超过 24 小时，会将 B64 降为 B32，并写入 `meta.json` 的 `reductions`。

本机 PyTorch 2.11.0+cu128 捕获批量 M30 LP 求解时会使 CUDA Graph 失效。执行器直接对 `M=30, B>1` 使用原 eager FP64 LP 路径，计数记入 `LP_runtime.batched_m30_eager_calls`。CUDA Graph 仍用于其余可捕获形状，缓存上限为 32。两种路径共用相同的 LP 方程、精度和迭代计划。

两项新增 T12 测试和原 T11 测试通过。全量 83 项中有 1 项旧版 eager/CUDA Graph 优化器参数容差测试超差，专项复跑通过。M30/B64 的 LP 结果与显式 eager 逐张量完全相同。

## 1. 训练

在项目根目录打开 PowerShell，复用本地 T9 门控与校准、合成验证缓存、T8 固定评估参考、T9 best/last 评估和 T11 best/last 评估。训练与评估产物使用下列新目录。A 和 B 可以按任意顺序独立运行。以下命令使用同一张 GPU，建议依次执行。

```powershell
$py = 'D:\Zlb08\.envs\RL_MKPtest\Scripts\python.exe'
$gate = @('--train','--decision','cert','--signal','late_cert','--tie_break','--tie_mode','free','--probe_dims','30',
          '--accept-void-ceiling','docs/T9_DICTIONARY_DECISION.md','--lp_backend','cuda_graph','--cuda_device','0',
          '--dictionary','results/t9_dictionary','--measure','results/t9_measure','--output','results/t12_configs')
$eval = @('--lp_backend','cuda_graph','--device','cuda:0','--dictionary','results/t9_dictionary')

# A. 2,500 次更新
& $py scripts/run_t10.py @gate

# B. 3,750 次更新
& $py scripts/run_t10.py @gate --train_dims 5 10 30
```

`runs/<运行名>/train_log.csv` 首行的 `validation_gap` 应四舍五入为 **0.9825%**。首行在第 1 次更新保存日志时出现。本机初始化检查得到 `validation_gap=0.98249563%` 和 `probe_lp_gap_M30=3.42259771%`。两组的 `meta.json` 应记为 `status=complete`、`actual_updates=2500/3750`，`LP_runtime.evictions` 应为 0 或缺省。两组 `probe` 项的 `data_sha256` 应一致。M30 probe 使用根 LP 上界，数值包含整数性 gap，验证 gap 使用合成缓存参考。

## 2. 完整评估

每个命令评估 **Chu 270（9 个 M×N 形状各 30 例）和固定合成 128**，每例用一条贪心轨迹。保留 `best`、`last` 的独立结果。先完成 A 的对应评估，再把它交给 B 作配对对照。

```powershell
& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_late_cert_s1234/best.pt --tag best --label T12-free `
    --control_rows results/t11_tie_best/rows.jsonl --control_arm T11-tie @eval --output results/t12_free_best
& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_late_cert_s1234/last.pt --tag last --label T12-free `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --control_rows results/t11_tie_last/rows.jsonl --control_arm T11-tie @eval --output results/t12_free_last

& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_m30_late_cert_s1234/best.pt --tag best --label T12 `
    --control_rows results/t12_free_best/rows.jsonl --control_arm T12-free @eval --output results/t12_m30_best
& $py scripts/eval_t10.py --checkpoint checkpoints/t12_free_m30_late_cert_s1234/last.pt --tag last --label T12 `
    --t9_rows results/t9_last_270_fast/rows.jsonl `
    --control_rows results/t12_free_last/rows.jsonl --control_arm T12-free @eval --output results/t12_m30_last
```

## 3. 曲线和读数

```powershell
& $py scripts/t9_report.py --run runs/t12_free_late_cert_s1234 --output results/t12_free_training_curves
& $py scripts/t9_report.py --run runs/t12_free_m30_late_cert_s1234 --output results/t12_m30_training_curves
& $py scripts/t12_summary.py | Set-Content -Encoding UTF8 results/t12_summary.json
```

P1 读取 A 在更新 1,000–2,500 的 31 次验证。P2–P4 对每个实例先取 best/last gap 的均值，再进行配对检验。P2 用 Chu 270，P3 用 M30 的 90 例，P4 用 M5/M10 的 180 例。汇总也给出训练时间、批量变化、诊断曲线读数、各 M/N/紧度的 gap 和以单例平均物品收益折算的损失。

`late_tie.csv` 中 `mean_margin_pick` 记录所选物品在带宽中的相对位置。自由模式的 `tie_delta` 是减去带内均值后的 logit 差，旧 bounded 模式用半带宽归一化。自由模式采样以及两种模式的贪心选取都满足 `margin_pick < 1`。T11 原有的全可行集采样允许带外动作，因此旧模式的采样诊断可出现 `margin_pick >= 1`。

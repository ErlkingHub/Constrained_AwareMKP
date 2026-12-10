# 40_lp vs T9 性能差距的根本原因分析

## 核心结论

**性能差距的根本原因不是 theta 维度，而是以下三个架构层面的差异：**

1. **LP 特征的使用深度不同**：40_lp 在编码器的每一层都使用 LP 特征；T9 只在最终的 cert basis 中使用
2. **编码器架构完全不同**：40_lp 使用 BipartiteEncoder 的高级注意力机制；T9 使用更简单的 StateEncoder
3. **训练方法不同**：40_lp 使用 PPO + ranking loss + LP reward shaping；T9 只使用 item-PG

## 详细对比

### Theta 维度对比

**40_lp (M=10):**
- 资源价格：10 维
- 标量控制：8 维（profit_exp, scarcity_exp, bottleneck, temperature, opportunity, reserve, lp_primal, lp_dual）
- 资源交互：55 维（M×(M+1)/2 对称矩阵）
- 配对基：3 维
- **总计：76 维**

**T9:**
- 简单权重：5 维（sur, reg, blk, fill, pair 的 simplex 权重）
- 温度：1 维
- **总计：6 维**

**关键发现：维度差异是 12.7 倍，但这不是性能差距的主因。**

### LP 特征集成的深度差异（关键）

**40_lp 的 LP 特征使用（`mkp_lp.py` + `mkp_Model.py`）:**

编码器输入特征维度：
- 物品特征：12 维（8 基础 + 4 LP）
  - `lp.primal`：LP 解中的物品分配比例
  - `lp.reduced`：约化成本 (p_i - w_i·y)
  - `dual_cost.log()`：对偶成本的对数
  - `4*primal*(1-primal)`：边界敏感度
  
- 资源特征：9 维（6 基础 + 3 LP）
  - `lp.dual.log1p()`：影子价格
  - `lp.slack`：松弛量
  - `lp.dual/sum(lp.dual)`：归一化价格分布
  
- 边特征：4 维（3 基础 + 1 LP）
  - `lp.dual_share`：对偶成本的资源分解
  
- 全局特征：8 维（6 基础 + 2 LP）
  - `lp.bound/profits.sum()`：残余上界比例
  - `lp.bound/feasible_mass`：效率指标

**这些 LP 特征在 BipartiteEncoder 的每一层注意力计算中都参与特征传播。**

**T9 的 LP 特征使用（`mkp_cert_basis.py`）:**

LP 只在最终的 cert basis 计算中使用：
```python
sur  = max(reduced, 0)           # 剩余收益
reg  = max(-reduced, 0)          # 已取遗憾
blk  = sum(surplus * ~fits)      # 阻塞的未来遗憾
fill = dual_cost                 # LP 对偶成本
pair = max(profit | fits)        # 最佳配对
```

其中 `reduced = profit/scale - fill`，而 `fill = w·prices/scale`。

**LP 信息只作为 5 个标量基函数输入到最终评分，没有参与编码器的 token 表示学习。**

### 编码器架构差异

**40_lp BipartiteEncoder 的高级特征：**
1. **边值注意力** (`actor_edge_values=True`)：边特征直接参与注意力值计算
2. **选后后果特征** (`actor_postdecision_features=True`)：预测选择后的状态变化
3. **配对关系注意力** (`actor_pair_attention=True`)：物品间的显式关系建模
4. **对比池化** (`actor_contrast_pooling=True`)：关键候选的对比表示
5. **可行性感知注意力** (`actor_feasible_attention=True`)：不可行物品不参与消息传递
6. **机会查询** (`opportunity_tokens=4`)：4 个可学习查询 token 聚合全局信息

**T9 StateEncoder:**
- 标准的 DualAxisBlock（物品-资源双向注意力）
- 没有上述高级特征
- TokenEncoder 包装 StateEncoder，但只是特征提取包装

### 训练方法差异

**40_lp:**
- 算法：PPO (clip=0.2, epochs=3, minibatch=128)
- 价值函数：独立 critic 编码器，GAE(γ=1, λ=0.95)
- 辅助损失：
  - **Ranking loss (coef=0.1)**：续行配对比较，直接优化决策质量
  - **LP reward shaping**：Φ(s) = LP_bound(s)/Σp，势函数整形
  - Feasibility aux (coef=0.05)：物品可行性预测
- 更新次数：2000
- 学习率：1e-4 (Adam, warmup 500, cosine decay)

**T9:**
- 算法：item-PG (plain policy gradient)
- 价值函数：无（或简单 baseline）
- 辅助损失：无
- 更新次数：2500 (planned)
- 学习率：1e-4

**Ranking loss 的关键作用：**
续行排序损失让模型直接学习"在相同状态下，选择 A 比选择 B 更好"的配对比较，这是比单纯的 REINFORCE 梯度更强的监督信号。

### 实验结果对比

**40_lp (RL_ModelInhance):**
- Chu 180 (M=5,10)：0.3099% (learned_dynamic)
- Chu 270 预期：~0.40% (用户提到 0.3991%)

**T9 当前 (Constrained_AwareMKP):**
- Chu 180：0.359% (A trained, v6 architecture)
- Chu 270：0.437% (A trained, v6 architecture)
- Chu 270：0.693% (K* cert-basic constant, 未训练)

**性能差距：**
- Chu 180：0.359% - 0.310% = 0.049 pp
- Chu 270：0.437% - 0.399% = 0.038 pp

## 研究路线的评估

### T9 研究路线（5 维 cert theta）是否错误？

**答案：不是错误方向，但当前实现缺少关键组件。**

**优势：**
1. **理论优雅**：5 个基函数都是精确的 LP 对偶恒等式项，有运筹学理论支撑
2. **参数效率**：774 参数 vs 117k 参数，效率提升 151 倍
3. **可解释性强**：每个权重对应明确的决策维度（剩余收益、遗憾、阻塞、成本、配对）

**当前缺失的关键组件：**
1. **LP 特征没有融入编码器**：40_lp 的编码器在学习状态表示时就"看到"了 LP 信息，T9 没有
2. **编码器架构过于简单**：缺少 pair attention、contrast pooling、opportunity tokens 等高级机制
3. **训练信号较弱**：item-PG 比 PPO+ranking 的监督信号弱得多

### 如何改进 T9 以接近 40_lp 性能？

**优先级排序：**

**高优先级（必需）：**
1. **将 LP 特征融入 StateEncoder**
   - 在 `mkp_Model.py` 的 StateEncoder 输入中添加 LP 特征（primal, reduced, dual, slack）
   - 保持 cert basis 作为最终评分，但让编码器也能学习 LP 信息

2. **增强编码器架构**
   - 添加 pair attention（物品间关系建模）
   - 添加 feasible attention masking（不可行物品不参与注意力）
   - 考虑添加 opportunity tokens

**中优先级（显著提升）：**
3. **增加 ranking loss**
   - 移植 40_lp 的续行排序损失
   - 这是 40_lp 性能的关键来源之一

4. **LP reward shaping**
   - 使用残余 LP bound 作为势函数
   - 加速训练收敛

**低优先级（边际改进）：**
5. 切换到 PPO（如果 item-PG + ranking 不够）
6. 增加训练更新次数到 3000-4000

### 实验验证路线图

**阶段 1：LP 特征融合（保守改进）**
- 在当前 StateEncoder 输入中添加 4 个 LP 物品特征、3 个资源特征
- 保持 cert theta 不变（5+1 维）
- 预期：Chu270 从 0.437% 降到 0.42% 左右

**阶段 2：编码器增强（架构对齐）**
- 添加 pair attention 和 feasible masking
- 预期：再降 0.01-0.02 pp

**阶段 3：训练增强（信号对齐）**
- 添加 ranking loss
- 预期：接近或达到 40_lp 水平（0.40% 以下）

## 技术细节：为什么 LP 特征融入编码器如此关键？

**信息流对比：**

**40_lp 信息流：**
```
原始状态 → [LP 求解] → LP 特征
                          ↓
原始特征 + LP 特征 → BipartiteEncoder → 状态表示
                                          ↓
                              状态表示 → StrategyController → 76维theta
                                                                  ↓
                                                      76维theta → WeakDecoder → 评分
```

**T9 当前信息流：**
```
原始状态 → StateEncoder → 状态表示 → StrategyController → 6维theta
                                                              ↓
原始状态 → [LP 求解] → cert_basis → 5个基函数 ← 6维theta
                                        ↓
                                   加权组合 → 评分
```

**关键差异：**
- 40_lp：编码器在学习 token 表示时就"知道"LP 认为哪些物品重要（primal 大）、哪些资源紧张（dual 大）
- T9：编码器学习表示时对 LP 信息盲目，只在最后一步用 LP 计算基函数

**为什么这很重要？**
编码器的任务是学习一个好的状态表示，使得控制器能输出有效的 theta。如果编码器能看到 LP 信息：
- 物品 tokens 会学习编码"LP 喜好"和"LP 约化成本"
- 资源 tokens 会学习编码"影子价格"和"紧张程度"
- 控制器能基于这些"LP 感知"的表示做出更好的决策

## 最终回答

**Q: 是否是因为 theta 的设计不一样，40_lp 的 theta 更加复杂，维度更高？**
**A: 不是。** 维度差异（76 vs 6）不是主因。主要原因是：
1. LP 特征的使用深度（编码器层面 vs 评分层面）
2. 编码器架构的复杂度（高级注意力机制 vs 标准注意力）
3. 训练方法（PPO+ranking vs item-PG）

**Q: 我们现在的研究路线是否走向了错误的道路？**
**A: 不是错误方向。** T9 的 5 维 cert theta 在理论上是优雅且正确的。但当前实现缺少：
1. 编码器中的 LP 特征融合
2. 高级注意力机制（pair attention, feasible masking）
3. 更强的训练信号（ranking loss）

**建议：**
优先实现"LP 特征融入 StateEncoder"，这是成本最低、收益最大的改进。保持 cert theta 的简洁性，但让编码器也能学习 LP 信息。预期这一改进就能将性能从 0.437% 降到 0.42% 左右，证明研究方向的正确性。
# Analysis: Why 40_lp achieves 0.3099% but T9 cannot reach similar performance

## Executive Summary

**Key Finding:** The performance gap is **NOT** because 40_lp's theta is higher-dimensional. The root causes are:

1. **Different LP feature utilization**: 40_lp uses LP features throughout the encoder; T9 uses them only in the cert basis
2. **Encoder architecture divergence**: Current T9 uses a completely different encoder (StateEncoder/StrategyController) while 40_lp uses BipartiteEncoder with sophisticated attention mechanisms
3. **Training regimen mismatch**: 40_lp trained with PPO, ranking loss, and LP reward shaping; T9 uses item-PG only

## Theta Dimension Comparison

### 40_lp (RL_ModelInhance, branch 40_lp-dual-bipartite-bound-shaping)

**StrategyTheta structure** (11 fields):
- `resource_prices`: [B, M] - learned price vector, mean=1
- `profit_exponent`: [B] - scalar α
- `scarcity_exponent`: [B] - scalar β  
- `bottleneck_weight`: [B] - scalar κ
- `temperature`: [B] - scalar τ
- `opportunity_weight`: [B] - blocked profit penalty
- `reserve_weight`: [B] - capacity margin loss
- `lp_primal_weight`: [B] - LP primal affinity
- `lp_dual_weight`: [B] - LP reduced cost weight
- `resource_interactions`: [B, M, M] - symmetric pairwise resource coefficients
- `companion_weights`: [B, 3] - best-partner basis weights

**Dimensions for M=10, N=100:**
- Prices: 10
- Scalars: 8
- Interactions: M(M+1)/2 = 55
- Companions: 3
- **Total: 76 learnable parameters per state**

**Controller head parameters:**
- strategy_head: Linear(128, 8) = 1,032
- price system: 50,304 (context) + 128 (head) = 50,432
- CombinationControlHead: 66,819
- **Total: ~118k parameters** in controller heads

### T9 (Constrained_AwareMKP, branch codex/t9-new_theta-certified-core)

**CertTheta structure** (2 fields):
- `weights`: [B, 5] - simplex weights over (sur, reg, blk, fill, pair)
- `temperature`: [B] - sampling temperature τ

**Dimensions:**
- **Total: 6 learnable parameters per state** (5 on simplex + 1 temperature)

**Controller head parameters:**
- cert_head: Linear(128, 6) = 774
- **Total: 774 parameters** in controller head

**Basis functions (computed, not learned):**
```python
sur  = max(reduced_cost_i, 0)           # Surplus profit
reg  = max(-reduced_cost_i, 0)          # Taken regret  
blk  = sum_j(surplus_j * ~fits_after_i) # Blocked future regret
fill = dual_cost_i                       # LP dual cost
pair = max_j(profit_j | fits_after_i)   # Best achievable partner
```

Where `reduced_cost_i = profit_i/scale - dual_cost_i`.

## Critical Architectural Differences

### 1. LP Feature Integration

**40_lp approach:**

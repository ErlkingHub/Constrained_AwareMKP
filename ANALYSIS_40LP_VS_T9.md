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

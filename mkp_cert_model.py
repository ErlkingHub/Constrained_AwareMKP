"""T9 compact controller: five simplex weights plus one temperature, for any N/M."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from mkp_cert_exec import CertTheta,CertDecoder,STATISTICS,constant_theta,injected_theta
from mkp_v6_model import TokenEncoder,executor_config,patch_theta
from mkp_v6_env import MKPEnv, MKPState
from mkp_v6_lp import lp_relaxation
from mkp_v6exec import CandidatePolicy
import mkp_v6_lp as lp_module


def initial_logits(cfg):
    weights=torch.as_tensor(cfg.cert_weights,dtype=torch.float32)
    if weights.shape!=(5,) or bool((weights<0).any()) or not bool(torch.isfinite(weights).all()) or float(weights.sum())<=0:
        raise ValueError('cert_weights must be a five-entry simplex point')
    # Finite logits permit training every channel, including initially zero ones.
    return weights.clamp_min(1e-8).log()


def make_head(cfg):
    if not 0<cfg.cert_temperature_min<cfg.cert_temperature<cfg.cert_temperature_max:
        raise ValueError('cert temperature must be strictly inside positive bounds')
    head=nn.Linear(cfg.embed_dim,6);nn.init.zeros_(head.weight)
    t=(cfg.cert_temperature-cfg.cert_temperature_min)/(cfg.cert_temperature_max-cfg.cert_temperature_min)
    with torch.no_grad():head.bias.copy_(torch.cat((initial_logits(cfg),torch.tensor([math.log(t/(1-t))]))))
    return head


def read_head(head,ctx,cfg):
    with torch.autocast(device_type=ctx.device.type,enabled=False):
        raw=head(ctx.float())
        return CertTheta(raw[:,:5].softmax(-1),cfg.cert_temperature_min+(cfg.cert_temperature_max-cfg.cert_temperature_min)*raw[:,5].sigmoid())


class TieBreakHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from mkp_Model import MultiHeadAttention
        d = cfg.embed_dim
        self.band_width = cfg.cert_tie_band
        self.mark = nn.Linear(2, d)
        self.ln = nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, cfg.num_heads)
        self.out = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, ctx, margin, band):
        with torch.autocast(device_type=x.device.type, enabled=False):
            features = torch.stack(((margin.detach().float()/self.band_width).clamp_max(2.)/2.,
                                    band.float()), dim=-1)
            u = x.float() + self.mark(features)
            keys = band | ~band.any(1, keepdim=True)
            norm = self.ln(u)
            u = u + self.attn(norm, norm, keys[:, None, None, :])
            context = ctx.float()[:, None].expand(-1, u.shape[1], -1)
            return self.out(torch.cat((u, context), -1)).squeeze(-1)


class CertActor(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        from mkp_Model import StrategyController
        self.tokens=TokenEncoder(cfg.model,cfg.env);self.controller=StrategyController(cfg.model)
        self.config=cfg;self.exec_cfg=executor_config(cfg.model)

    def forward(self,state,tokens=False):
        inputs=self.tokens.inputs(state,self.exec_cfg)
        if self.training and torch.is_grad_enabled() and self.config.model.grad_checkpoint:
            from torch.utils.checkpoint import checkpoint
            weights,temp,x,ctx=checkpoint(self.core,*inputs,use_reentrant=False)
        else:weights,temp,x,ctx=self.core(*inputs)
        theta = CertTheta(weights, temp)
        return (theta, x, ctx) if tokens else theta

    def core(self,xs,ys,edge_s,item_d,res_d,edge_d,glob,available):
        x,y,g=self.tokens.encoder.fuse_dynamic(xs,ys,item_d,res_d,glob)
        x,_,ctx=self.controller.representation(x,y,g,torch.cat((edge_s,edge_d),-1),available)
        theta=read_head(self.controller.cert_head,ctx,self.config.model)
        return theta.weights,theta.temperature,x,ctx


@dataclass
class LateStart:
    state: MKPState
    root_bound: torch.Tensor
    collected: torch.Tensor
    scale: torch.Tensor
    prefix_steps: torch.Tensor
    prefix_actions: torch.Tensor


class CertPolicy(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        if cfg.train.signal=='ppo_gae' or cfg.model.v6_critic:raise ValueError('cert has no PPO/critic')
        if cfg.model.theta_family!='cert' or cfg.env.feasibility_mode!='hard_mask' or cfg.model.theta_update!='step' or cfg.model.theta_interval!=1:
            raise ValueError('cert requires matching family, hard mask, and every-step theta')
        if cfg.model.cert_tie_mode not in ('bounded', 'free'):
            raise ValueError('cert_tie_mode must be bounded or free')
        if cfg.model.cert_tie_mode == 'free' and not cfg.model.cert_tie_break:
            raise ValueError('Free tie mode requires cert_tie_break')
        self.cfg=cfg;self.exec_cfg=executor_config(cfg.model)
        self.actor=CertActor(cfg);self.decoder=CertDecoder(self.exec_cfg)
        self.tie_enabled = cfg.model.cert_tie_break
        if self.tie_enabled:
            if (cfg.model.cert_late_horizon <= 0 or not math.isfinite(cfg.model.cert_tie_band)
                    or cfg.model.cert_tie_band <= 0):
                raise ValueError('Tie-break requires a positive late horizon and finite positive band')
            self.tie = TieBreakHead(cfg.model)

    def default_theta(self,state):
        c=self.cfg.model;head=self.actor.controller.cert_head
        # Only the zero-head activation, independent of trained parameters/RNG.
        logits=initial_logits(c).to(state.profits.device)
        t=(c.cert_temperature-c.cert_temperature_min)/(c.cert_temperature_max-c.cert_temperature_min)
        temp=c.cert_temperature_min+(c.cert_temperature_max-c.cert_temperature_min)*torch.tensor(math.log(t/(1-t)),device=logits.device).sigmoid()
        return CertTheta(logits.softmax(-1).expand(len(state.profits),-1),temp.expand(len(state.profits)))

    def policy(self,state):
        if self.cfg.model.cert_tie_break and self.tie_enabled:
            theta, x, ctx = self.actor(state, tokens=True)
            return self.assemble(state, theta, x, ctx, state.active), theta, None
        theta=self.actor(state)
        return self.decoder(state,theta),theta,None

    def assemble(self, state, theta, x, ctx, apply):
        base = self.decoder(state, theta)
        if not (self.cfg.model.cert_tie_break and self.tie_enabled and bool(apply.any())):
            return base
        owners, items, scores = base.owners, base.items, base.score_terms['score']
        dense = scores.new_full(state.profits.shape, -torch.inf)
        dense[owners, items] = scores
        feasible = state.feasible
        margin = (dense.amax(-1, keepdim=True) - dense).masked_fill(~feasible, 0.)
        eps = self.cfg.model.cert_tie_band
        band = feasible & (margin < eps)
        g = self.tie(x, ctx, margin.detach(), band)
        contenders = band[owners, items]
        with torch.no_grad():
            original_pick = base.choose(False)
        if self.cfg.model.cert_tie_mode == 'free':
            keep = contenders | ~apply[owners]
            lift = g[owners, items] * apply[owners]
            logits = scores / theta.temperature[owners] + lift
            return CandidatePolicy(owners[keep], items[keep], logits[keep], len(state.profits),
                score_terms={'score': scores[keep], 'basis': base.score_terms['basis'][keep],
                             'delta': lift[keep], 'margin': margin[owners, items][keep],
                             'band': contenders[keep], 'base_pick': original_pick})
        delta = 0.5 * eps * torch.tanh(g[owners, items]) * apply[owners]
        # Explicit greedy eligibility also protects the open band at FP32 ties.
        # Sampling still uses the adjusted softmax over all feasible items.
        return CandidatePolicy(owners, items, (scores+delta)/theta.temperature[owners], len(state.profits),
            score_terms={**base.score_terms, 'delta':delta, 'margin':margin[owners, items],
                         'band':contenders, 'base_pick':original_pick},
            greedy_mask=contenders | ~apply[owners])

    @torch.no_grad()
    def tie_step(self, policy, greedy, action):
        terms = policy.score_terms
        owners = policy.owners
        eps = self.cfg.model.cert_tie_band
        delta = terms['delta']
        band = terms['band']
        zeros = delta.new_zeros(policy.batch_size)
        band_size = zeros.scatter_add(0, owners, band.to(delta.dtype))
        if self.cfg.model.cert_tie_mode == 'free':
            center = zeros.scatter_add(0, owners, delta*band) / band_size.clamp_min(1)
            delta = delta - center[owners]
        else:
            delta = delta / (0.5 * eps)
        mean_abs = zeros.scatter_add(0, owners, delta.abs()*band) / band_size.clamp_min(1)
        picked = policy.items == action[owners]
        delta_pick = zeros.scatter_add(0, owners[picked], delta[picked])
        margin_pick = zeros.scatter_add(0, owners[picked], terms['margin'][picked] / eps)
        return greedy != terms['base_pick'], band_size, mean_abs, delta_pick, margin_pick

    @staticmethod
    def tie_means(total, count):
        return dict(zip(('tie_override','tie_band_size','tie_delta','tie_margin'), (total/count).tolist()))

    def step_forward(self,state):raise ValueError('cert does not expose PPO/critic forwarding')
    def value(self,state):raise ValueError('cert has no critic')

    def episode(self,inst,num_samples,decode,override,return_trace,theta_patch=None,prefix_delta=None):
        if theta_patch is not None:raise ValueError('cert uses simplex overrides, not v6 field patches')
        horizon = self.cfg.model.cert_late_horizon
        switched = horizon > 0 and override is None
        if horizon > 0 and prefix_delta is not None:
            raise ValueError('The late-stage switch cannot use prefix_delta')
        if switched and decode == 'sample':
            raise ValueError('Sample switched continuations via late_rollouts')
        if prefix_delta is not None:return prefix_episode(self,inst,decode,prefix_delta,override,None,return_trace,num_samples)
        if decode not in ('greedy','sample') or num_samples<1:raise ValueError('Invalid cert decode')
        p=inst.p.double().repeat_interleave(num_samples,0);w=inst.r.transpose(1,2).double().repeat_interleave(num_samples,0);c=inst.c.double().repeat_interleave(num_samples,0)
        env=MKPEnv(p,w,c);state=env.state;root=lp_relaxation(state,self.exec_cfg);state._root=(root.dual,root.bound)
        logp=p.new_zeros(len(p),dtype=torch.float32);entropy=logp.clone();count=logp.clone()
        total=logp.new_zeros(6);observations=0;sequence=[];trace=[]
        if switched:
            tight = torch.zeros_like(state.active)
            late_steps = torch.zeros_like(tight, dtype=torch.long)
            prefix_steps = torch.zeros_like(late_steps)
        report_tie = switched and self.tie_enabled and self.cfg.model.cert_tie_break
        if report_tie:
            tie_total = logp.new_zeros(4)
        previous=None
        for step in range(inst.N):
            active=state.active
            if not bool(active.any()):break
            current=lp_relaxation(state,self.exec_cfg)
            if switched:
                tight |= current.primal.sum(-1) <= horizon
                controlled = tight & active
                late_steps += controlled
                prefix_steps += active & ~tight
                theta = self.default_theta(state)
                if bool(controlled.any()):
                    if report_tie:
                        learned, x, ctx = self.actor(state, tokens=True)
                    else:
                        learned = self.actor(state)
                    theta = CertTheta(torch.where(tight[:, None], learned.weights, theta.weights),
                                      torch.where(tight, learned.temperature, theta.temperature))
                    policy = self.assemble(state, theta, x, ctx, controlled) if report_tie else self.decoder(state, theta)
                else:
                    policy = self.decoder(state, theta)
            elif override is None:policy,theta,_=self.policy(state)
            else:
                theta=self.default_theta(state) if isinstance(override,str) and override=='fixed' else injected_theta(override,len(p),self.cfg.model.cert_temperature,p.device)
                policy=self.decoder(state,theta)
            action=policy.choose(decode=='sample')
            tie_active = report_tie and 'delta' in policy.score_terms
            if tie_active:
                changed, band_size, mean_abs, delta_pick, margin_pick = self.tie_step(policy, action, action)
                tie_total += (torch.stack((changed, band_size, mean_abs, margin_pick))*controlled).sum(1)
            logp=logp+policy.log_prob(action)*active;entropy=entropy+policy.entropy()*active;count=count+active
            observed = controlled if switched else active
            with torch.no_grad():total+=(theta.statistics()*observed[:,None]).sum(0);observations+=int(observed.sum())
            if return_trace:
                from mkp_cert_basis import cert_basis
                basis=cert_basis(state,self.exec_cfg);owner=torch.arange(len(p),device=p.device);picked=action.clamp_min(0)
                if previous is not None:
                    trace[-1]['dual_reoptimization_gain']=(previous-current.dual_value).cpu().tolist()
                trace.append({'step':step,'tau_cap':(1-(state.remaining/state.capacities).mean(1)).cpu().tolist(),
                    'theta':{'weights':theta.weights.detach().cpu().tolist(),'temperature':theta.temperature.detach().cpu().tolist()},
                    'own_regret':(basis.values[owner,picked,1]*basis.scale*active).cpu().tolist(),
                    'blocked_regret':(basis.values[owner,picked,2]*basis.scale*active).cpu().tolist()})
                if switched:
                    trace[-1]['tight'] = tight.cpu().tolist()
                if tie_active:
                    trace[-1].update(override=(changed & controlled).tolist(),
                                     band_size=(band_size * controlled).long().tolist(),
                                     delta_pick=(delta_pick * controlled).tolist(),
                                     margin_pick=(margin_pick * controlled).tolist())
                previous=current.dual_value-p[owner,picked]*active-trace_value(basis,owner,picked,active)
            sequence.append(action);env.step(action)
        if return_trace and trace:trace[-1]['dual_reoptimization_gain']=previous.cpu().tolist()
        result = dict(solution=state.selected,profit=env.objective,reward=(env.objective/root.bound.clamp_min(1e-8)).float(),ub=root.bound,
            log_likelihood=logp,entropy=entropy/count.clamp_min(1),n_reject=torch.zeros_like(logp),steps=len(sequence),
            sequence=torch.stack(sequence,1) if sequence else torch.empty(len(p),0,device=p.device,dtype=torch.long),
            trace=trace,theta_statistics=dict(zip(STATISTICS,(total/max(1,observations)).tolist())))
        if switched:
            result.update(late_steps=late_steps, prefix_steps=prefix_steps)
        if report_tie:
            result.update(self.tie_means(tie_total, max(1, observations)))
        return result

    @torch.no_grad()
    def late_start(self, inst):
        horizon = self.cfg.model.cert_late_horizon
        if horizon <= 0:
            raise ValueError('late_start requires a positive cert_late_horizon')
        env = MKPEnv(inst.p.double(), inst.r.transpose(1, 2).double(), inst.c.double())
        state = env.state
        root = lp_relaxation(state, self.exec_cfg)
        state._root = (root.dual, root.bound)
        remaining = torch.empty_like(state.remaining)
        selected = torch.empty_like(state.selected)
        collected = torch.empty_like(root.bound)
        scale = torch.empty_like(root.scale)
        tight = torch.zeros_like(state.active)
        prefix_steps = torch.zeros_like(tight, dtype=torch.long)
        actions = []
        for step in range(inst.N + 1):
            lp = lp_relaxation(state, self.exec_cfg)
            new = ((lp.primal.sum(-1) <= horizon) | ~state.active) & ~tight
            remaining[new] = state.remaining[new]
            selected[new] = state.selected[new]
            collected[new] = env.objective[new]
            scale[new] = lp.scale[new]
            prefix_steps[new] = step
            tight |= new
            if bool(tight.all()):
                break
            action = self.decoder(state, self.default_theta(state)).choose(False)
            actions.append(action.masked_fill(tight, -1))
            env.step(action)
        start = MKPState(state.profits, state.weights, state.capacities, remaining, selected)
        start._root = (root.dual, root.bound)
        prefix_actions = torch.stack(actions, 1) if actions else prefix_steps.new_empty((inst.B, 0))
        return LateStart(start, root.bound, collected, scale, prefix_steps, prefix_actions)

    def late_rollouts(self, start, lo, hi, num_samples, decode):
        if decode not in ('greedy', 'sample') or num_samples < 1:
            raise ValueError('Invalid late rollout')
        idx = torch.arange(lo, hi, device=start.root_bound.device).repeat_interleave(num_samples)
        env = MKPEnv.from_state(start.state.index(idx, with_features=False))
        state = env.state
        rows = torch.arange(len(idx), device=idx.device)
        logp, entropy, active_steps, gains, bounds, actions = [], [], [], [], [], []
        theta_sum = state.profits.new_zeros(6, dtype=torch.float32)
        report_tie = self.tie_enabled and self.cfg.model.cert_tie_break
        if report_tie:
            tie_total = theta_sum.new_zeros(4)
        while bool((active := state.active).any()):
            lp = lp_relaxation(state, self.exec_cfg)
            policy, theta, _ = self.policy(state)
            action = policy.choose(decode == 'sample')
            logp.append(policy.log_prob(action) * active)
            entropy.append(policy.entropy() * active)
            active_steps.append(active)
            gains.append(state.profits[rows, action.clamp_min(0)] * active)
            bounds.append(lp.bound * active)
            actions.append(action)
            with torch.no_grad():
                theta_sum += (theta.statistics() * active[:, None]).sum(0)
                if report_tie:
                    greedy = action if decode == 'greedy' else policy.choose(False)
                    changed, band_size, mean_abs, _, margin_pick = self.tie_step(policy, greedy, action)
                    tie_total += (torch.stack((changed, band_size, mean_abs, margin_pick))*active).sum(1)
            env.step(action)
        empty = state.profits.new_empty((0, len(idx)))
        masks = torch.stack(active_steps) if active_steps else empty.bool()
        late_actions = torch.stack(actions, 1) if actions else rows.new_empty((len(idx), 0))
        sequence = torch.cat((start.prefix_actions[idx], late_actions), 1)
        order = (sequence < 0).long().argsort(dim=1, stable=True)
        sequence = sequence.gather(1, order)
        sequence = sequence[:, (sequence >= 0).any(0)]
        profit = env.objective
        root_bound = start.root_bound[idx]
        result = dict(log_prob_steps=torch.stack(logp) if logp else empty.float(),
                    entropy_steps=torch.stack(entropy) if entropy else empty.float(),
                    active_steps=masks, gain_steps=torch.stack(gains) if gains else empty,
                    bound_steps=torch.stack(bounds) if bounds else empty,
                    scale=start.scale[idx], profit=profit, ub=root_bound, solution=state.selected,
                    reward=(profit / root_bound.clamp_min(1e-8)).float(),
                    late_steps=masks.sum(0), prefix_steps=start.prefix_steps[idx], sequence=sequence,
                    theta_statistics=dict(zip(STATISTICS, (theta_sum / masks.sum().clamp_min(1)).tolist())))
        if report_tie:
            result.update(self.tie_means(tie_total, masks.sum().clamp_min(1)))
        return result


def trace_value(basis,owners,items,active):
    return (basis.values[owners,items,1]+basis.values[owners,items,2])*basis.scale*active


@torch.no_grad()
def prefix_episode(engine,inst,decode,delta,override,patch,return_trace,num_samples):
    """One trajectory; LP-driven prefix then permanently learned core phase."""
    if inst.B!=1 or num_samples!=1 or decode!='greedy' or delta<0:
        raise ValueError('prefix requires B1, one greedy trajectory and nonnegative delta')
    env=MKPEnv(inst.p.double(),inst.r.transpose(1,2).double(),inst.c.double());state=env.state
    began=lp_module.LP_SOLVE_BATCHES;root=lp_relaxation(state,engine.exec_cfg);state._root=(root.dual,root.bound)
    sequence=[];trace=[];core=False;calls=0;prefix_items=0
    while bool(state.active.any()):
        lp=lp_relaxation(state,engine.exec_cfg)
        if not core:
            eligible=state.feasible & (lp.primal>=.99) & (lp.reduced/(state.profits/lp.scale[:,None]).clamp_min(engine.exec_cfg.eps)>=delta)
            ids=eligible[0].nonzero(as_tuple=True)[0]
            if len(ids):
                ids=ids[lp.reduced[0,ids].argsort(descending=True,stable=True)]
                for item in ids:
                    if bool(state.feasible[0,item]):env.step(item.reshape(1));sequence.append(int(item));prefix_items+=1
                continue
            core=True
        if override is None:
            policy,theta,_=engine.policy(state);calls+=1
        else:
            if isinstance(engine,CertPolicy):theta=engine.default_theta(state) if isinstance(override,str) and override=='fixed' else injected_theta(override,1,engine.cfg.model.cert_temperature,state.profits.device)
            else:
                from mkp_v6exec import StrategyTheta
                theta=engine.default_theta(state) if isinstance(override,str) else StrategyTheta(**{n:torch.as_tensor(v,device=state.profits.device,dtype=torch.float32) for n,v in override.items()})
            policy=engine.decoder(state,theta)
        if patch is not None:theta=patch_theta(theta,patch);policy=engine.decoder(state,theta)
        action=policy.choose(False);sequence.append(int(action[0]));env.step(action)
    return dict(solution=state.selected,profit=env.objective,reward=(env.objective/root.bound).float(),ub=root.bound,
        sequence=torch.tensor([sequence],device=state.profits.device),steps=len(sequence),trace=trace,
        controller_calls=calls,lp_solves=lp_module.LP_SOLVE_BATCHES-began,prefix_items=prefix_items)

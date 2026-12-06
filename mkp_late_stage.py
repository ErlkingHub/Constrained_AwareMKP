"""Monte-Carlo losses for the two late-stage training signals."""
import torch

LATE_SIGNALS = ('late_cert', 'late_pg')


def certified_advantage(gain_steps, bound_steps, active_steps, scale, num_samples):
    gains = gain_steps.double().masked_fill(~active_steps, 0.)
    profit_to_go = gains.flip(0).cumsum(0).flip(0)
    loss_to_go = ((bound_steps.double() - profit_to_go) / scale.double()).masked_fill(~active_steps, 0.)
    grouped = loss_to_go.reshape(len(loss_to_go), scale.numel() // num_samples, num_samples)
    active = active_steps.reshape_as(grouped)
    peers = active.sum(dim=-1, keepdim=True) - 1
    other_mean = (grouped.sum(dim=-1, keepdim=True) - grouped) / peers.clamp_min(1)
    valid = active & (peers >= 1)
    advantage = (other_mean - grouped).masked_fill(~valid, 0.)
    return advantage.reshape_as(loss_to_go), valid.reshape_as(active_steps), loss_to_go


def late_loss(out, num_samples, signal, adv_normalize, entropy_coef):
    active = out['active_steps']
    advantage, valid, loss_to_go = certified_advantage(
        out['gain_steps'], out['bound_steps'], active, out['scale'], num_samples)
    log_prob = out['log_prob_steps']
    if signal == 'late_pg':
        reward = (out['gain_steps'].sum(dim=0) / out['scale']).reshape(-1, num_samples)
        advantage = (reward - reward.mean(dim=1, keepdim=True)).flatten()
        valid = active.any(dim=0) & (num_samples > 1)
        advantage = advantage.masked_fill(~valid, 0.)
        log_prob = log_prob.sum(dim=0)
    elif signal != 'late_cert':
        raise ValueError(f'Unknown late signal: {signal}')
    count = int(valid.sum())
    if adv_normalize and count >= 2:
        advantage = advantage / (advantage[valid].std() + 1e-8)
    entropy = (out['entropy_steps'].sum(dim=0) / active.sum(dim=0).clamp_min(1)).mean()
    loss = -(advantage.detach() * log_prob).sum() / active.shape[1] - entropy_coef * entropy
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Non-finite late-stage loss')
    return loss, dict(entropy=float(entropy.detach()), sample_reward=float(out['reward'].mean()),
                      late_steps=float(out['late_steps'].double().mean()),
                      prefix_steps=float(out['prefix_steps'].double().mean()),
                      loss_to_go=float(loss_to_go[0].mean()) if len(loss_to_go) else 0.,
                      adv_entries=float(count))

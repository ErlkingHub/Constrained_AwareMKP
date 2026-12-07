"""The two T11 checks for the late-stage tie-break."""
import unittest

import torch

from mkp_Model import build_model
from mkp_env import generate_instances
from mkp_late_stage import late_loss
from mkp_v6_env import MKPEnv
from scripts.profile_t9 import cert_config


def fixture():
    torch.manual_seed(1234)
    cfg = cert_config()
    cfg.model.cert_late_horizon = 4
    cfg.model.cert_tie_break = True
    cfg.model.embed_dim = 16
    cfg.model.num_heads = 2
    cfg.model.encoder_layers = cfg.model.controller_layers = 1
    cfg.model.edge_hidden = 8
    inst = generate_instances(3, 28, 5, generator=torch.Generator().manual_seed(829))
    inst.c = (inst.r.sum(-1) * torch.tensor([[.28], [.54], [.8]])).floor()
    return build_model(cfg).eval().cert_engine, inst


class TieBreakTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @torch.no_grad()
    def test_zero_head_equals_kstar(self):
        engine, inst = fixture()
        start = engine.late_start(inst)
        policy, _, _ = engine.policy(start.state)
        self.assertTrue(torch.count_nonzero(policy.score_terms['delta']) == 0)
        result = engine.episode(inst, 1, 'greedy', None, True)
        reference = engine.episode(inst, 1, 'greedy', 'fixed', False)
        self.assertTrue((result['prefix_steps'] > 0).all() and (result['late_steps'] > 0).all())
        self.assertTrue(torch.equal(result['solution'], reference['solution']))
        self.assertEqual(result['tie_override'], 0.)

    def test_band_rollout_ablation_and_gradient(self):
        engine, inst = fixture()
        with torch.no_grad():
            torch.nn.init.normal_(engine.actor.controller.cert_head.weight, std=.05)
            torch.nn.init.normal_(engine.tie.out[-1].weight, std=.3)
            start = engine.late_start(inst)
            self.assertGreater(start.prefix_steps.unique().numel(), 1)
            result = engine.episode(inst, 1, 'greedy', None, True)
            resumed = engine.late_rollouts(start, 0, inst.B, 1, 'greedy')
            for key in ('profit','sequence','late_steps','prefix_steps'):
                self.assertTrue(torch.equal(result[key], resumed[key]), key)
            eps = engine.cfg.model.cert_tie_band
            for enabled in (True, False):
                engine.tie_enabled = enabled
                rollout = engine.late_rollouts(start, 0, inst.B, 1, 'greedy')
                env = MKPEnv.from_state(start.state)
                picks = start.prefix_steps.clone()
                owners = torch.arange(inst.B)
                while bool(env.state.active.any()):
                    active = env.state.active
                    policy, theta, _ = engine.policy(env.state)
                    action = policy.choose(False)
                    self.assertTrue(torch.equal(rollout['sequence'][owners[active], picks[active]], action[active]))
                    if enabled:
                        chosen = policy.items == action[policy.owners]
                        self.assertTrue((policy.score_terms['margin'][chosen] < eps).all())
                        self.assertTrue((policy.score_terms['delta'].abs() <= eps/2).all())
                    else:
                        self.assertTrue(torch.equal(action, engine.decoder(env.state, theta).choose(False)))
                    env.step(action)
                    picks += active
        fresh, inst = fixture()
        fresh.train()
        out = fresh.late_rollouts(fresh.late_start(inst), 0, inst.B, 16, 'sample')
        loss, _ = late_loss(out, 16, 'late_cert', True, .01)
        loss.backward()
        grad = fresh.tie.out[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()), 0.)


if __name__ == '__main__':
    unittest.main()

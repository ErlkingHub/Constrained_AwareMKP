"""The two registered checks for the free band policy."""
import unittest

import torch

from mkp_Model import build_model
from mkp_late_stage import late_loss
from mkp_v6_env import MKPEnv
from test_t11_tie_break import fixture as bounded_fixture


def fixture():
    bounded, inst = bounded_fixture()
    cfg = bounded.cfg
    cfg.model.cert_tie_mode = 'free'
    torch.manual_seed(1234)
    return build_model(cfg).eval().cert_engine, inst


class FreeBandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @torch.no_grad()
    def test_zero_head_and_band_softmax(self):
        engine, inst = fixture()
        result = engine.episode(inst, 1, 'greedy', None, False)
        fixed = engine.episode(inst, 1, 'greedy', 'fixed', False)
        self.assertTrue(torch.equal(result['solution'], fixed['solution']))
        self.assertEqual(result['tie_override'], 0.)
        start = engine.late_start(inst)
        policy, theta, _ = engine.policy(start.state)
        base = engine.decoder(start.state, theta)
        eps = engine.cfg.model.cert_tie_band
        for row in range(inst.B):
            use = policy.owners == row
            original = base.owners == row
            scores = base.score_terms['score'][original]
            contenders = scores.max() - scores < eps
            self.assertTrue(torch.equal(policy.items[use], base.items[original][contenders]))
            self.assertTrue((policy.score_terms['margin'][use] < eps).all())
            expected = (scores[contenders]/theta.temperature[row]).log_softmax(0)
            torch.testing.assert_close(policy.log_probs[use], expected)

    def test_free_sampling_greedy_ablation_and_gradient(self):
        engine, inst = fixture()
        with torch.no_grad():
            torch.nn.init.normal_(engine.actor.controller.cert_head.weight, std=.05)
            torch.nn.init.normal_(engine.tie.out[-1].weight, std=3.)
            start = engine.late_start(inst)
            self.assertGreater(start.prefix_steps.unique().numel(), 1)
            result = engine.episode(inst, 1, 'greedy', None, True)
            resumed = engine.late_rollouts(start, 0, inst.B, 1, 'greedy')
            for field in ('profit','sequence','late_steps','prefix_steps'):
                self.assertTrue(torch.equal(result[field], resumed[field]), field)
            self.assertGreater(result['tie_override'], 0.)
            for enabled in (True, False):
                engine.tie_enabled = enabled
                rollout = engine.late_rollouts(start, 0, inst.B, 1, 'greedy')
                env = MKPEnv.from_state(start.state)
                picks = start.prefix_steps.clone()
                owners = torch.arange(inst.B)
                while bool((active := env.state.active).any()):
                    policy, theta, _ = engine.policy(env.state)
                    action = policy.choose(False)
                    self.assertTrue(torch.equal(rollout['sequence'][owners[active], picks[active]], action[active]))
                    if enabled:
                        self.assertTrue((policy.score_terms['margin'] < engine.cfg.model.cert_tie_band).all())
                        for _ in range(64):
                            sampled = policy.choose(True)
                            present = torch.zeros(inst.B, dtype=torch.long).scatter_add_(
                                0, policy.owners, (sampled[policy.owners] == policy.items).long())
                            self.assertTrue(torch.equal(present.bool(), active))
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

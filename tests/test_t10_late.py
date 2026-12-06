"""The three checks specified for the late-stage T10 design."""
import unittest

import torch

from mkp_Model import build_model
from mkp_env import generate_instances
from mkp_late_stage import certified_advantage
from scripts.profile_t9 import cert_config


def fixture():
    torch.manual_seed(1234)
    cfg = cert_config()
    cfg.model.cert_late_horizon = 4
    cfg.model.embed_dim = 16
    cfg.model.num_heads = 2
    cfg.model.encoder_layers = cfg.model.controller_layers = 1
    cfg.model.edge_hidden = 8
    inst = generate_instances(3, 28, 5, generator=torch.Generator().manual_seed(829))
    inst.c = (inst.r.sum(-1) * torch.tensor([[.28], [.54], [.8]])).floor()
    return build_model(cfg).eval().cert_engine, inst


class LateStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @torch.no_grad()
    def test_untrained_switch_equals_kstar(self):
        engine, inst = fixture()
        switched = engine.episode(inst, 1, 'greedy', None, False)
        constant = engine.episode(inst, 1, 'greedy', 'fixed', False)
        self.assertTrue((switched['prefix_steps'] > 0).all())
        self.assertTrue((switched['late_steps'] > 0).all())
        self.assertTrue(torch.equal(switched['solution'], constant['solution']))

    @torch.no_grad()
    def test_greedy_paths_agree_across_switch_times(self):
        engine, inst = fixture()
        torch.nn.init.normal_(engine.actor.controller.cert_head.weight, std=.05)
        one = engine.episode(inst, 1, 'greedy', None, True)
        start = engine.late_start(inst)
        resumed = engine.late_rollouts(start, 0, inst.B, 1, 'greedy')
        self.assertGreater(start.prefix_steps.unique().numel(), 1)
        for key in ('profit','sequence','late_steps','prefix_steps'):
            self.assertTrue(torch.equal(one[key], resumed[key]), key)
        self.assertTrue(torch.equal(one['late_steps'], torch.tensor([r['tight'] for r in one['trace']])
                                   .T.logical_and(one['sequence'] >= 0).sum(1)))

    @torch.no_grad()
    def test_certified_advantage_and_nonnegative_loss_to_go(self):
        gain = torch.tensor([[4.,3.,2.], [2.,3.,0.], [1.,0.,0.]], dtype=torch.float64)
        bound = torch.tensor([[9.,9.,6.], [5.,4.,0.], [2.,0.,0.]], dtype=torch.float64)
        active = gain > 0
        advantage, valid, loss = certified_advantage(gain, bound, active, torch.full((3,), 2.), 3)
        torch.testing.assert_close(advantage, gain.new_tensor([[.75,0.,-.75], [-.5,.5,0.], [0.,0.,0.]]))
        torch.testing.assert_close(loss, gain.new_tensor([[1.,1.5,2.], [1.,.5,0.], [.5,0.,0.]]))
        self.assertTrue(torch.equal(valid, active & (active.sum(1, keepdim=True) > 1)))
        engine, inst = fixture()
        out = engine.late_rollouts(engine.late_start(inst), 0, inst.B, 16, 'sample')
        _, _, loss = certified_advantage(out['gain_steps'], out['bound_steps'], out['active_steps'], out['scale'], 16)
        self.assertTrue((loss[out['active_steps']] >= -1e-6).all())


if __name__ == '__main__':
    unittest.main()

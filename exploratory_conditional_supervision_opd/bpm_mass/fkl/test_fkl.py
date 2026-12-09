import tempfile
import unittest
from pathlib import Path
import torch

from fit import HostAdam, training_ids
from common import UPSTREAM
import sys


class ForwardKLTraining(unittest.TestCase):
    def test_forward_kl_rare_continuation(self):
        sys.path.insert(0,str(UPSTREAM))
        from slime_plugins.bpm.loss.bpm_kernels import scatter_target_divergence_sum_local
        logits = torch.tensor([[.99,.01]]).log().requires_grad_()
        teacher = torch.tensor([[.1,.9]])
        loss, *_ = scatter_target_divergence_sum_local(logits,teacher,torch.zeros(1),beta=0.)
        grad, = torch.autograd.grad(loss,logits)
        self.assertTrue(torch.allclose(grad,logits.softmax(-1)-teacher,atol=1e-6))

    def test_training_eos(self):
        eos = 2
        stops = {2, 5}
        for ids, reason, expected in [([1,2], 'stop', [1,2]), ([1,5], 'stop', [1,5,2]),
                                      ([7]*2048, 'length', [7]*2048+[2]),
                                      ([7]*2047+[2], 'length', [7]*2047+[2]),
                                      ([7]*2047+[5], 'length', [7]*2047+[5,2])]:
            record = dict(ids=list(ids), length=len(ids), reason=reason)
            self.assertEqual(training_ids(record,eos,stops), expected)
            self.assertEqual(record['ids'], ids)
        with self.assertRaises(AssertionError):
            training_ids(dict(ids=[7,2,7],length=3,reason='stop'), eos, stops)

    def test_stop_at_budget_does_not_need_continuation(self):
        from long_budget.generate import finish_reason
        for stop in (32000,32001,32007):
            self.assertEqual(finish_reason('length',[7,stop],{32000,32001,32007}), 'stop')
        self.assertEqual(finish_reason('length',[7],{32000}), 'length')

    def test_clipping_adam_and_resume(self):
        torch.manual_seed(42)
        net = torch.nn.Linear(3, 2, bias=False).to(torch.bfloat16)
        ref = torch.nn.Parameter(net.weight.detach().float().clone())
        opt = torch.optim.AdamW([ref],lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'resume.pt'
            host = HostAdam(net, path, 'BPM')
            for step, scale in enumerate([.05, 20., .5], 1):
                grad = torch.randn(2,3)*scale
                ref.grad = grad/3
                expected = torch.nn.utils.clip_grad_norm_([ref],1.)
                opt.step()
                got = host.update([grad],3)
                self.assertAlmostEqual(got, expected.item(), places=5)
                self.assertTrue(torch.equal(net.weight,ref.bfloat16()))
                self.assertTrue(torch.allclose(host.state[0][0],ref,atol=1e-8,rtol=0))
                if step == 2:
                    host.save()
                    fresh = torch.nn.Linear(3,2,bias=False).to(torch.bfloat16)
                    host = HostAdam(fresh,path,'BPM')
                    self.assertTrue(torch.equal(net.weight, fresh.weight))
                    net = fresh


if __name__ == '__main__':
    unittest.main()

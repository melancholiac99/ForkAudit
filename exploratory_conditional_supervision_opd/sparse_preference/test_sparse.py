import math
from types import SimpleNamespace
import unittest

import torch
from pairs import remove_temperature, unqueried
from sparse import ARMS, draw, signal
from training import queried_head, reward


class Batch:
    def __init__(self, tensors):
        self.batch = tensors

    def select(self, batch_keys):
        return Batch({k: self.batch[k] for k in batch_keys})


class SparseTests(unittest.TestCase):
    def test_scalar_teacher(self):
        head = torch.nn.Linear(5, 32, bias=False)
        module = SimpleNamespace(lm_head=head)
        h = torch.arange(20).reshape(1,4,5).float()/20
        ids = torch.tensor([[-1],[2],[8],[-1]])
        expected = head(h)[0].log_softmax(-1)
        with queried_head(module, ids):
            scores = head(h)[0]
        self.assertEqual(scores.shape,(4,1))
        torch.testing.assert_close(scores[:,0], torch.stack([expected.new_tensor(0),
            expected[1,2], expected[2,8], expected.new_tensor(0)]))

    def test_paired_budget(self):
        torch.manual_seed(40)
        s = torch.randn(2,3,16).log_softmax(-1)
        mask = torch.tensor([[0,1,1],[1,1,0]],dtype=torch.bool)
        stub = {k:mask for k in ('responses','input_ids','attention_mask','position_ids','old_log_probs')}
        ids = torch.arange(16).expand_as(s)
        batch = Batch(dict(stub, response_mask=mask, student_top_k_log_probs=s,student_top_k_ids=ids))
        rank = draw(s[mask], 42003)
        def score(request):
            q = request.batch['student_top_k_ids']
            self.assertTrue(torch.equal(q[mask],rank) and (q[~mask]==-1).all())
            return Batch({'queried_logp': torch.full_like(q,-3,dtype=s.dtype)})
        for arm in ARMS:
            v, n = reward(SimpleNamespace(compute_rm_score=score),batch,3,arm)
            self.assertEqual(n,4)
            self.assertTrue((v[~mask]==0).all())
            torch.testing.assert_close(v[mask],signal(s[mask],rank,-3-s[mask].gather(1,rank),arm))

    def test_unqueried_and_temperature(self):
        s = torch.arange(16).double()[None,:]*.001
        t = s.clone()
        t[0,5] += 1
        r = torch.tensor([[5]])
        m = unqueried(s,t,t,r)
        self.assertEqual(m['raw_all']['pairs'],105)
        self.assertEqual(m['raw_near_tie']['mse_before'],0)
        torch.testing.assert_close(remove_temperature(s,2*s+1),torch.zeros_like(s))


if __name__=='__main__':
    unittest.main()

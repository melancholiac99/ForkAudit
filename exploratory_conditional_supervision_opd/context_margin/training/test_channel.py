import unittest
from types import SimpleNamespace
import torch
from channel import apply


class ChannelTest(unittest.TestCase):
    def test_two_contexts(self):
        ids=torch.arange(16).repeat(3,2,1)
        lp=torch.full(ids.shape,-8.)
        lp[...,0]=-1.;lp[...,1]=-1.1
        q=lp.clone();q[:,0,0]+=torch.tensor([3.,-1.,90.])
        mask=torch.tensor([[1,0],[1,0],[0,0]])
        batch=SimpleNamespace(batch=dict(response_mask=mask,student_top_k_log_probs=lp,
              student_top_k_ids=ids,teacher_on_student_log_probs=q,input_ids=torch.tensor([[10,2,3],[12,4,5],[13,6,7]]),
              attention_mask=torch.ones(3,3)))
        for arm, expected in [('Mean',[1.,1.]),('Difference',[2.,-2.])]:
            out,metric=apply(batch,1,arm)
            torch.testing.assert_close(out[:2,0,0],torch.tensor(expected))
            self.assertEqual(metric['margin/pairs'],1)
            self.assertTrue(torch.equal(out.sum(-1),torch.zeros_like(mask)))
            self.assertFalse(out[~mask.bool()].any() or out[...,2:].any() or out.requires_grad)
        batch.batch['input_ids'][1,0]=10
        with self.assertRaises(ValueError): apply(batch,1,'Mean')

if __name__=='__main__': unittest.main()

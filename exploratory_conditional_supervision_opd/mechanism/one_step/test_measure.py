import unittest
import torch


class CoordinatesTest(unittest.TestCase):
    def test_tail_reduction_preserves_pairwise_geometry(self):
        rng=torch.Generator().manual_seed(42)
        z=torch.randn(9,53,generator=rng,dtype=torch.double,requires_grad=True)
        lp=z.log_softmax(-1)
        ids=lp.detach().topk(16).indices
        head=lp.gather(-1,ids)
        outside=lp.detach().exp().scatter(-1,ids,0)
        reference=[]
        packed=[]
        for _ in range(4):
            coeff=torch.randn(head.shape,generator=rng,dtype=head.dtype)
            loss=(coeff*(head-head.detach()).exp()).sum()
            reference.append(torch.autograd.grad(loss,z,retain_graph=True)[0].flatten())
            mu=coeff.sum(-1,keepdim=True)
            packed.append(torch.cat((coeff-head.detach().exp()*mu,-mu*outside.norm(dim=-1,keepdim=True)),dim=-1).flatten())
        ref=torch.stack(reference)
        obs=torch.stack(packed)
        torch.testing.assert_close(obs@obs.T,ref@ref.T)


if __name__=='__main__':
    unittest.main()

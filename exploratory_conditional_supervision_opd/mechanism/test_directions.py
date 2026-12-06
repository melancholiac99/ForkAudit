import unittest
import torch
from directions import components,entropy_terms,noise,breaking


class TestDirections(unittest.TestCase):
    def test_identities(self):
        gen=torch.Generator().manual_seed(42)
        z=torch.randn(12,53,dtype=torch.float64,generator=gen,requires_grad=True)
        lp=z.log_softmax(-1); ids=z.detach().topk(16).indices
        s=torch.cat((lp.gather(1,ids),lp.scatter(1,ids,-torch.inf).logsumexp(-1,keepdim=True)),1)
        q=torch.randn(s.shape,dtype=s.dtype,generator=gen).log_softmax(-1)
        c=torch.randn(s.shape,dtype=s.dtype,generator=gen).log_softmax(-1)
        w=s[:,:16].softmax(-1)
        a=w*(q[:,:16]-s[:,:16]);ac=w*(c[:,:16]-s[:,:16])
        tail=lp.exp().scatter(1,ids,0.).norm(dim=-1,keepdim=True)
        true=torch.autograd.grad(((lp.gather(1,ids)-lp.gather(1,ids).detach()).exp()*a.detach()).sum(),z,retain_graph=True)[0]
        g=components(a,s,tail)[2]
        torch.testing.assert_close(g[:,:16],true.gather(1,ids))
        torch.testing.assert_close(g.norm(dim=-1),true.norm(dim=-1))
        _,hc=entropy_terms(s)
        dh=torch.autograd.grad(-(w*w.log()).sum(),z)[0]
        torch.testing.assert_close(w*hc,dh.gather(1,ids))
        for orig in (a,torch.zeros_like(a)):
            ra,_,_,_=noise(orig,ac,s,gen)
            old,new,base=[components(y,s,tail)[2] for y in (ac,ra,orig)]
            torch.testing.assert_close(ra.sum(-1),ac.sum(-1))
            torch.testing.assert_close(old.norm(dim=-1),new.norm(dim=-1))
            torch.testing.assert_close((old*base).sum(-1),(new*base).sum(-1))
        f=breaking(s,q,c,tail,gen)
        torch.testing.assert_close((q.exp()*(q-f)).sum(-1),(q.exp()*(q-c)).sum(-1))


if __name__=='__main__':
    unittest.main()

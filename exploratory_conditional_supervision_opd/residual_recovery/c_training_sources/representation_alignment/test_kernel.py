"""Exact output weight update and held-out margin on a synthetic CPU head."""
import torch

def test():
    torch.manual_seed(42)
    h=torch.randn(7,5,dtype=torch.float64)
    W=torch.randn(11,5,dtype=torch.float64,requires_grad=True)
    ids=torch.stack([torch.randperm(11)[:4] for _ in h])
    lp=(h@W.T).log_softmax(1).gather(1,ids)
    a=torch.randn_like(lp)
    b=(a-lp.softmax(1)*a.sum(1,keepdim=True)).detach()
    for t in range(len(h)):
        keep=torch.arange(len(h))!=t
        g,=torch.autograd.grad((b[keep]*lp[keep]).sum(1).mean(),W,retain_graph=True)
        i,j=ids[t,:2]
        lookup=(b*(ids==i)).sum(1)-(b*(ids==j)).sum(1)
        proxy=((h[keep]@h[t])*lookup[keep]).mean()
        torch.testing.assert_close(proxy,(g[i]-g[j])@h[t])
if __name__=='__main__':test()

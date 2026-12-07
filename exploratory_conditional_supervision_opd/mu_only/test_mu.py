import tempfile
from types import SimpleNamespace
import torch
from runtime import apply


def test():
    rng=torch.Generator().manual_seed(42)
    z=torch.randn(4,6,28,generator=rng,dtype=torch.float64)
    z[0,0]=0
    z[1,0]*=35
    z.requires_grad_()
    p=z.softmax(-1)
    s,ids=z.log_softmax(-1).topk(16)
    w=s.softmax(-1)
    teacher=torch.randn(z.shape,generator=rng,dtype=z.dtype).log_softmax(-1).gather(-1,ids)
    a=(w*(teacher-s)).detach()
    mask=torch.arange(24).view(4,6)%3!=2
    batch=SimpleNamespace(batch=dict(response_mask=mask,student_top_k_log_probs=s))
    with tempfile.TemporaryDirectory() as d:
        out=apply(batch,a,1,'Mu-only',d)
        assert apply(batch,a*0,1,'Mu-only',d).count_nonzero()==0
    assert not out.requires_grad and out[~mask].count_nonzero()==0
    grad=torch.autograd.grad((out*s).sum(),z)[0]
    expected=a.sum(-1,keepdim=True)*(torch.zeros_like(z).scatter(-1,ids,w)-p)
    torch.testing.assert_close(grad,expected*mask[...,None],atol=1e-12,rtol=1e-12)
    print('PASS full-vocab analytic gradient, q=p, sharp/uniform, mask, detach')
if __name__=='__main__':test()

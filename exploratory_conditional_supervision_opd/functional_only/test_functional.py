import torch
from functional import components


def test():
    torch.manual_seed(42)
    z = torch.randn(40, 28, dtype=torch.double)
    z[1] *= 40
    z[2].zero_()
    z.requires_grad_()
    lp = z.log_softmax(-1)
    s = lp[:, :16]
    w = s.softmax(-1)
    teacher = torch.randn_like(z).log_softmax(-1)
    a = (w*(teacher[:, :16]-s)).detach()
    m,e,r = components(s,a)
    def grad(b):
        return torch.autograd.grad((b.detach()*s).sum(),z,retain_graph=True)[0]
    diff = grad(a)-grad(m+e)
    dh = torch.autograd.grad(-(w*w.log()).sum(),z)[0]
    for x in (diff[:,16:],diff[:,:16].sum(-1),(diff*dh).sum(-1),e[2],a-m-e-r):
        torch.testing.assert_close(x,torch.zeros_like(x),atol=2e-13,rtol=0)
    assert all(torch.count_nonzero(x)==0 for x in components(s,torch.zeros_like(a)))
    print('PASS native log-softmax gradient, tail, entropy derivative, uniform, sharp, q=p')


if __name__=='__main__':
    test()

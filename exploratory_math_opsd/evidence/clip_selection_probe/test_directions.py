"""Finite-difference cross-check on independent, small synthetic distributions."""
import torch
from supplement import compute


def test_derivatives():
    torch.manual_seed(42)
    s=torch.randn(30,17,dtype=torch.float64)
    t=torch.randn_like(s)
    p=s.softmax(-1); q=t.softmax(-1)
    lq=t.log_softmax(-1); lp=s.log_softmax(-1)
    a=q*(lq-lp)>.05
    near=a&((lq-lp)<torch.log(torch.tensor(2.)).double())
    fixed=(q*(lq-(s+.3*torch.randn_like(s)).log_softmax(-1))>.05)
    fields,values,error=compute(lq,lp,fixed)
    assert error<1e-12
    i=p.argmax(-1); j=q.argmax(-1)
    other=p.scatter(1,j[:,None],-1.).argmax(-1)
    row=torch.arange(len(s))
    def observable(z):
        v=z.softmax(-1)
        vu=v*(~fixed)
        vu=vu/vu.sum(-1,keepdim=True)
        return torch.stack((-(v*z.log_softmax(-1)).sum(-1),v.square().sum(-1),v[row,i],
                            z[row,j]-z[row,other],vu.square().sum(-1)),1)
    qm=(q*~a).sum(-1,keepdim=True)
    pu=(p*~a)/(p*~a).sum(-1,keepdim=True)
    for label,d in [('full',q-p),('R',q*~a-qm*p),('clip_near',(q*near).sum(-1,keepdim=True)*p-q*near),
                    ('rep_near',qm*((p*near).sum(-1,keepdim=True)*pu-p*near))]:
        numeric=(observable(s+1e-5*d)-observable(s-1e-5*d))/2e-5
        got=torch.from_numpy(values[:,[fields.index(label+'.'+k) for k in ('entropy','concentration','top1','margin','fixed_Cp')]])
        torch.testing.assert_close(got,numeric,atol=1e-9,rtol=1e-7)

if __name__=='__main__':test_derivatives();print('FP64 finite differences passed')

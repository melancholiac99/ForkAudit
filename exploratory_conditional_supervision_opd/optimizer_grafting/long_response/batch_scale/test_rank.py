import torch
from rank_transfer import rearrange

def test():
    u=torch.tensor([2.,0.,-9.,4.,-1.])
    d=torch.tensor([8.,100.,0.,7.,0.])
    for b in (False, True):
        v,z=rearrange(u,d,10,b)
        assert z==2 and torch.equal(u.sign(),v.sign())
        assert torch.equal(u.abs().sort().values,v.abs().sort().values)
        assert torch.equal(v,rearrange(u,d,10,b)[0])
        if b:
            assert v[0]==9 and v[3]==4
    assert torch.equal(rearrange(u,u,710,True)[0],u)
    assert not rearrange(torch.zeros_like(u),d,10,True)[0].count_nonzero()
if __name__=='__main__': test()

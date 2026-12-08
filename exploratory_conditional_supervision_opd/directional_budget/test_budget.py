import numpy as np
from common import scores,coeff,geometry
def test():
    rng=np.random.default_rng(42);a=rng.normal(size=(6,20));g=a@a.T
    np.testing.assert_allclose(coeff(g,0,1)@a,a[0]/np.linalg.norm(a[0]))
    for l in (0.,1.,1.25,1.5,2.):
        v=coeff(g,0,l)
        np.testing.assert_allclose(v@g@v,1.)
    assert abs(geometry(g)['cross_Q_cos'])<=1
    old=rng.normal(size=(8,16));teacher=rng.normal(size=old.shape)
    idx=(np.arange(8),np.repeat(1,8),np.repeat(3,8))
    m=scores(old,teacher,old*.3+1,idx);np.testing.assert_allclose(m['adjusted'],0,atol=1e-12)
    full=scores(old,teacher,teacher-old,idx)
    assert (full['adjusted']>=0).all()
if __name__=='__main__':test()

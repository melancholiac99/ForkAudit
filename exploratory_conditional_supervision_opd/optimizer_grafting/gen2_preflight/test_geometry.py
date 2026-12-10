import math
import unittest
import torch
from gen2_geometry import innovation, transfers


class GeometryChecks(unittest.TestCase):
    def test_protected_projection_and_norm(self):
        m=torch.tensor([2.,1.,1.])
        hist=torch.tensor([1.,0.,0.])
        a,b,_=innovation(m,hist,torch.tensor([1.,2.,.5]))
        for v in (a,b):
            self.assertEqual(float(v[0]),2.)
            torch.testing.assert_close(v.norm(),m.norm())
        self.assertGreater(float(a[2]),float(b[2]))
        for zero in (hist*0,m):
            a,b,_=innovation(m,zero,torch.ones(3))
            torch.testing.assert_close(a,m)
            torch.testing.assert_close(b,m)

    def test_rotation_symmetry(self):
        blocks={f'layers.{i}.w':dict(r=r,shape=[2],time=c) for i,(r,c) in enumerate([(1,1),(1.5,0),(9,1)])}
        p=transfers(blocks,'time',1)
        m=transfers(blocks,'time',-1)
        def energy(x):return sum((v['r']*x[k])**2 for k,v in blocks.items())
        base={k:1. for k in blocks}
        self.assertAlmostEqual(energy(base),energy(p))
        self.assertAlmostEqual(energy(base),energy(m))
        self.assertEqual(p['layers.2.w'],1.)
        self.assertGreater(p['layers.0.w'],1.)
        def change(x):return sum((v['r']*(x[k]-1.))**2 for k,v in blocks.items())
        self.assertAlmostEqual(change(p),change(m))

"""Compare the production optimizer with an independent two-block dense reference."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent/'training'),str(HERE.parent/'gen2_preflight')])
os.environ.setdefault('GRAFT_RUN','/tmp')
import update
from gen2_geometry import transfers

class Checks(unittest.TestCase):
    def test_two_steps(self):
        for arm in ('fixed','budget'):
            torch.manual_seed(42)
            p=[torch.nn.Parameter(torch.randn(8)) for _ in range(2)]
            opt=torch.optim.AdamW(p,lr=.01)
            act=SimpleNamespace(actor_optimizer=opt)
            info=SimpleNamespace(in_shard=True,offset_in_shard=0,numel_in_shard=8)
            names=['layers.0.proj','layers.1.proj']
            rows=[(n,[8],w,info) for n,w in zip(names,p)]
            with tempfile.TemporaryDirectory() as rd, patch.dict(os.environ,OPD_GEN2_ARM=arm,GRAFT_RUN=rd), patch.object(update,'layout',return_value=rows), patch.object(update.dist,'all_reduce'), patch.object(update.dist,'get_rank',return_value=0):
                for t in (1,2):
                    prev=[w.detach().clone() for w in p]
                    old=[opt.state[w].get('exp_avg',torch.zeros(8)).clone() for w in p]
                    for i,w in enumerate(p):w.grad=torch.randn(8)+(1 if i==0 else -1)*old[i]*10
                    update.optimizer_step(act)
                    stats,u={},{}
                    for i,(n,w) in enumerate(zip(names,p)):
                        m=opt.state[w]['exp_avg'].double()/(1-.9**t)
                        v=opt.state[w]['exp_avg_sq'].double()/(1-.999**t)
                        a=m/(v.sqrt()+1e-8)
                        radius=.01*a.norm().item()
                        z=.75*m/m.norm()+.25*a/a.norm()
                        u[n]=radius*z/z.norm()
                        stats[n]=dict(r=radius,time=torch.nn.functional.cosine_similarity(w.grad,old[i],dim=0).item(),shape=[8])
                    f=transfers(stats,'time',arm=='budget')
                    if t==2 and arm=='budget':self.assertNotEqual(f[names[0]],1)
                    for n,w,b in zip(names,p,prev):
                        torch.testing.assert_close(w,(b*(1-.01*.01)-u[n]*f[n]).float(),rtol=1e-6,atol=2e-7)

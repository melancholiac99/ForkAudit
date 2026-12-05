import unittest,sys
from pathlib import Path
import numpy as np
import torch
from feedback import feedback,features
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'exploratory_selfrl_opd'))
from test_objective import upstream_loss,compute_token_reward_direct_advantage,compute_policy_loss_vanilla
from omegaconf import OmegaConf

class Checks(unittest.TestCase):
    def test_original_update(self):
        torch.manual_seed(43)
        x=torch.randn(12,3,37)
        t=torch.randn_like(x).log_softmax(-1)
        mask=torch.ones(12,3);mask[:4,2]=0
        cfg=OmegaConf.create(dict(clip_ratio=.2,clip_ratio_high=.2,clip_ratio_low=.2,clip_ratio_c=3.))
        models=[]
        for alt in (False,True):
            p=torch.nn.Parameter(x.clone());opt=torch.optim.AdamW([p],lr=1e-6)
            if not alt:loss=upstream_loss(p,t,mask)
            else:
                values,ids=p.log_softmax(-1).topk(16)
                selected=t.gather(-1,ids)
                valid=mask.bool()
                a,_,_=feedback(values[valid],selected[valid],np.repeat(np.arange(12),mask.sum(1).numpy().astype(int)),
                              np.ones((3,3)),1,'A')
                scores=torch.zeros_like(values);scores[valid]=a
                adv,_=compute_token_reward_direct_advantage(scores.detach(),mask)
                loss=compute_policy_loss_vanilla(values.detach(),values,adv,mask,config=cfg)[0]
            loss.backward();opt.step();models.append((loss.detach(),p.grad,p.detach()))
        for a,b in zip(*models):torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-5)

    def test_crossfit_and_order(self):
        torch.manual_seed(44)
        s=torch.randn(80,16).log_softmax(1)-.2
        t=torch.randn_like(s).log_softmax(1)-.3
        q=np.repeat(np.arange(10),8)
        edges=np.ones((3,3))*100
        order=s.argsort(1,descending=True)
        d=(t-s).gather(1,order)
        w=features(s)[1].gather(1,order)
        b,_,donor=feedback(s,t,q,edges,3,'B')
        c,_,_=feedback(s,t,q,edges,3,'C')
        assert np.all(q!=q[donor])
        torch.testing.assert_close(b.gather(1,order),d[donor]*w)
        halves=np.empty(10,int);halves[np.random.default_rng(45).permutation(10)]=np.arange(10)%2
        for i in (0,1):
            ix=halves[q]==i
            torch.testing.assert_close(c.gather(1,order)[ix],d[~ix].mean(0)*w[ix])
        self.assertFalse(b.requires_grad)
if __name__=='__main__':unittest.main()

"""Exercise uneven, non-row-aligned shards and exact KL on two CPU ranks."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import head_update


def worker(rank,folder):
    dist.init_process_group('gloo',init_method='file://'+folder+'/init',rank=rank,world_size=2)
    os.environ['GRAFT_RUN']=folder
    torch.set_num_threads(1)
    sys.modules['graft']=types.SimpleNamespace(vector=lambda x,info:x)
    torch.manual_seed(42)
    w=torch.randn(11,7)
    m=torch.randn_like(w)
    v=torch.rand_like(w)+.1
    h=torch.randn(120,7)
    lr=.01
    start,end=(0,39) if rank==0 else (39,77)
    group=dict(betas=(.9,.99),lr=lr,eps=1e-8,weight_decay=.02)
    scale=-lr*(m/(v.sqrt()/.1+1e-8)).norm()/m.norm()/.1
    graft=w*(1-lr*.02)+scale*m
    p=torch.nn.Parameter(graft.flatten()[start:end].clone(),requires_grad=False)
    opt=types.SimpleNamespace(state={p:dict(exp_avg=m.flatten()[start:end],exp_avg_sq=v.flatten()[start:end])})
    actor=types.SimpleNamespace(actor_optimizer=opt,selfrl_move=(graft-w).norm().item())
    info=types.SimpleNamespace(in_shard=True,intra_param_start_idx=start)
    head_update.capture(h[rank::2],torch.ones(60,dtype=torch.bool))
    head_update.replace_head(actor,('lm_head.weight',list(w.shape),p,info),w.flatten()[start:end],1,group)
    pieces=[None,None]
    dist.all_gather_object(pieces,p.tolist())
    updated=torch.tensor(pieces[0]+pieces[1]).view_as(w)
    geom=torch.load(Path(folder)/'geometry_states/1.pt')
    import json
    r=json.loads((Path(folder)/'geometry.jsonl').read_text())
    expected=w*(1-lr*.02)+scale*r['dose']*(m@geom['inverse'])
    torch.testing.assert_close(updated,expected)
    assert abs(actor.selfrl_move-(updated-w).norm().item())<1e-5
    assert abs(r['actual_kl']-r['target_kl'])<1e-5*r['target_kl']
    dist.destroy_process_group()


class TestHead(unittest.TestCase):
    def test_two_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(worker,args=(folder,),nprocs=2,join=True)


if __name__=='__main__':unittest.main()

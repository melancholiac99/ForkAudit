"""Compare the adapted hook with direct R1 arithmetic and native checkpoint round-trip."""

from copy import deepcopy
from math import isclose
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist

prefix = Path(__file__).resolve().parent
sys.path.insert(0, str(prefix / "source/exploratory_conditional_supervision_opd/optimizer_grafting/preflight"))
sys.modules['qwen_grafting_optimizer'] = __import__('optimizer')
import momentum_step


def make(initial):
    params = [torch.nn.Parameter(torch.tensor(v, dtype=torch.float32)) for v in initial]
    opt = torch.optim.AdamW(params, lr=1e-6, betas=(0.9,0.999), eps=1e-8, weight_decay=0.01)
    return params, opt


def fake_layout(_, params):
    # 310 small tensors mimic disjoint logical views of two FSDP flat parameters.
    rows = []
    for p in params:
        for i in range(p.numel()):
            shard = SimpleNamespace(in_shard=True, offset_in_shard=i, numel_in_shard=1)
            rows.append((str(len(rows)), p, shard, 1))
    return rows, {"lm_head.weight":"model.embed_tokens.weight"}


def run():
    torch.manual_seed(42)
    m = momentum_step
    m.layout = fake_layout
    initial = [torch.randn(155), torch.randn(155)]
    with TemporaryDirectory(prefix='momentum-test-') as temp:
        os.environ["OPD_OPTIMIZER_RUN"]=temp
        dist.init_process_group("gloo",init_method=f'file://{temp}/group',rank=0,world_size=1)
        try:
            params,opt=make(initial)
            actor=SimpleNamespace(actor_module=None,actor_optimizer=opt)
            g=[torch.randn_like(p)*1e-4 for p in params]
            norm=torch.cat(g).double().norm()
            target=(torch.cat(g)/(torch.cat(g).abs()+1e-8)).double().norm()*1e-6
            for p,v in zip(params,g,strict=True): p.grad=v.clone()
            m.step(actor)
            alpha=opt.param_groups[0][m.ALPHA_KEY]
            assert isclose(alpha,float(target/norm),rel_tol=1e-9)
            snapshot=[p.detach().clone() for p in params]
            staged,restored=make(snapshot)
            restored.load_state_dict(deepcopy(opt.state_dict()))
            assert restored.param_groups[0][m.ALPHA_KEY]==alpha
            for p,v in zip(staged,g,strict=True): p.grad=-0.3*v
            for p,v in zip(params,g,strict=True): p.grad=-0.3*v
            for a,b in zip(params,opt.param_groups[0]['params'],strict=True): assert a is b
            m.step(actor)
            m.step(SimpleNamespace(actor_module=None,actor_optimizer=restored))
            for v,w,before,grad,p in zip(params,staged,snapshot,g,restored.param_groups[0]['params'],strict=True):
                same=(grad*.1).lerp_(-0.3*grad,.1)
                expected=before.mul(1-1e-8).add_(same,alpha=-alpha/(1-.9**2))
                torch.testing.assert_close(v,w,rtol=0,atol=0)
                torch.testing.assert_close(v,expected,rtol=0,atol=0)
                assert set(restored.state[p])=={'step','exp_avg'} and int(restored.state[p]['step'])==2
            assert restored.param_groups[0][m.ALPHA_KEY]==alpha
            print("Momentum first-step calibration, FP32 direction and optimizer resume verified")
        finally:
            dist.destroy_process_group()


if __name__=='__main__':
    run()

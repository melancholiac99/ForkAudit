"""Replay the archived A@25 batch with the original FSDP actor, exporting ascent gradients."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

HERE = Path(__file__).resolve().parent
SPARSE = HERE.parent / 'sparse_preference'
sys.path.insert(0, str(SPARSE))
from runtime_common import execute

STORE = Path('/mnt/data4/ForkAudit/directional-budget')
SOURCE = Path('/tmp/sparse-opd-v1/frozen-A25')
RUN = Path('/tmp/db25')
LABELS = ('A0','A1','F0','F1','R0','R1')

def shard(label, rank):
    parent = STORE/'native-memory'
    return parent/f'{label}-rank{rank}.pt'

def packed(path):
    return path.with_suffix('.pt.zst')

def validate_archive(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None or not archive.namelist():
            raise ValueError(f'Invalid gradient archive: {path}')

def pack_existing(path):
    validate_archive(path)
    compressed = packed(path)
    temporary = compressed.with_suffix('.writing')
    subprocess.run(['zstd','-q','-1','-f',path,'-o',temporary],check=True)
    with subprocess.Popen(['zstd','-qdc',temporary],stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout,'sha256').digest()
        assert proc.wait()==0
    with path.open('rb') as inp:
        assert digest==hashlib.file_digest(inp,'sha256').digest()
    temporary.replace(compressed)
    path.unlink()

def unpack(path):
    compressed = packed(path)
    if not compressed.exists():
        validate_archive(path)
        return
    temporary = path.with_suffix('.restoring')
    subprocess.run(['zstd','-qdf',compressed,'-o',temporary],check=True)
    validate_archive(temporary)
    temporary.replace(path)
    compressed.unlink()

def drive(worker, stage):
    from frozen_data import load
    from verl import DataProto
    from functional import components
    b = load(stage)
    valid = b['response_mask'].bool()
    s = b['student_top_k_log_probs'][valid]
    a = s.softmax(1)*(b.pop('teacher_on_student_log_probs')[valid]-s)
    m,h,_ = components(s,a)
    arms = dict(A=a,F=m+h,R=a.double()-h)
    rows = json.loads((HERE/'splits.json').read_text())[stage]
    keys = [hashlib.sha256(b'20261207:'+seq[mask.bool()].long().numpy().astype('<i8').tobytes()).hexdigest()
            for seq,mask in zip(b['input_ids'][:,:-2048],b['attention_mask'][:,:-2048])]
    assert set(keys)==set(rows[0]+rows[1]) and len(set(keys))==64
    data = DataProto.from_dict(tensors=b)
    data.meta_info.update(temperature=1., log_prob_top_k=16,global_token_num=b['attention_mask'].sum(1).tolist())
    for label in ('A',*LABELS):
        if label != 'A' and all(packed(shard(label, rank)).is_file() for rank in range(4)):
            continue
        v = torch.zeros_like(b['student_top_k_log_probs'])
        v[valid] = arms[label[0]].to(v)
        if label!='A':
            v[[i for i,k in enumerate(keys) if k not in rows[int(label[1])]]] = 0
        data.batch['advantages']=v
        data.meta_info['once_arm']=label
        worker.update_actor(data)


def before(actor,arm):
    from measure import before as original
    original(actor,arm)
    actor.budget_arm=arm

def logits(actor,lp,loss,inputs):
    from freeze import logits as original
    original(actor,lp,loss,inputs)
    if actor.budget_arm=='A':
        deriv=-torch.autograd.grad(loss,lp,retain_graph=True)[0].detach()/dist.get_world_size()
        coeffs=getattr(actor,'budget_coeffs',{})
        for seq,mask,adv,grad in zip(inputs['input_ids'],inputs['response_mask'].bool(),inputs['advantages'],deriv):
            a=adv[mask].flatten(); d=grad[mask].flatten()
            k=a.abs().argmax(); coeff=(d[k]/a[k]).item()
            torch.testing.assert_close(d,a*coeff,rtol=1e-5,atol=1e-11)
            coeffs[hashlib.sha256(seq.cpu().numpy().tobytes()).hexdigest()]=coeff
        actor.budget_coeffs=coeffs

@torch.no_grad()
def finish(actor,label,directory,micro_batches):
    rank=dist.get_rank()
    assert actor.once_score_diff==0
    if label=='A':
        actor.common_layout=actor.once_layout.hexdigest()
        norm=sum(p.grad.double().square().sum() for p in actor.once_params if p.numel())
        dist.all_reduce(norm);norm=norm.sqrt()
        ref=json.loads((HERE.parent/'functional_only/fr_gradient/A25.json').read_text())['norms']['A']
        assert abs(norm.item()/ref-1)<.002
        coeffs=[None]*4;dist.all_gather_object(coeffs,actor.budget_coeffs)
        if rank==0:
            combined={k:v for row in coeffs for k,v in row.items()}
            assert len(combined)==64
            (STORE/'coefficients.json').write_text(json.dumps(combined))
    else:
        assert actor.common_layout==actor.once_layout.hexdigest()
        out=shard(label,rank)
        existing=packed(out).is_file()
        pieces={}
        energy=torch.zeros((),device='cuda',dtype=torch.float64)
        for prefix,mod in actor.actor_module.named_modules():
            if not isinstance(mod,FSDP) or mod._handle is None:continue
            fp=mod._handle.flat_param
            for i,(name,info,shape) in enumerate(zip(fp._fqns,fp._shard_param_infos,fp._shapes,strict=True)):
                if not info.in_shard:continue
                key='.'.join(s for s in (prefix+'.'+name).split('.') if s and s not in
                             ('_fsdp_wrapped_module','_checkpoint_wrapped_module','_orig_mod'))
                grad=(fp.grad.flatten().narrow(0,info.offset_in_shard,info.numel_in_shard)
                      if fp.grad is not None else fp._params[i].grad.flatten())
                assert grad.numel()==info.numel_in_shard and key not in pieces
                energy+=grad.norm(dtype=torch.float64).square()
                if existing:continue
                # Store BF16 only when every value round-trips exactly.
                bf=grad.bfloat16()
                compact=bf if torch.equal(bf.float(),grad) else grad
                pieces[key]=(tuple(shape),info.intra_param_start_idx,-compact.cpu())
        if not existing:
            temporary = packed(out).with_suffix('.writing')
            with temporary.open('wb') as output:
                with subprocess.Popen(['zstd','-q','-1','-c'],stdin=subprocess.PIPE,stdout=output) as proc:
                    torch.save(pieces,proc.stdin)
                    proc.stdin.close()
                    assert proc.wait()==0
            temporary.replace(packed(out))
        dist.all_reduce(energy);norm=energy.sqrt()
    actor.selfrl_move=0.
    return norm.float()

def launch():
    (STORE/"native-memory").mkdir(parents=True,exist_ok=True)
    if not (STORE/"native-memory").is_mount() and shutil.disk_usage(STORE).free < 42*(1<<30):
        raise RuntimeError("Provide a separate volume for native-memory or 42 GiB free for the six FP32 exports")
    RUN.mkdir(exist_ok=True)
    paths = [shard(label,rank) for label in LABELS for rank in range(4)]
    for path in paths:
        if path.exists():
            pack_existing(path)
        path.with_suffix('.partial').unlink(missing_ok=True)
    vendor=RUN/'backend'
    shutil.copytree(SOURCE/'backend',vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    for file in ('verl/trainer/ppo/ray_trainer.py','verl/workers/actor/dp_actor.py'):
        p=vendor/file
        code=p.read_text().replace(str(SOURCE),str(RUN))
        assert code.count('from freeze import')==1
        p.write_text(code.replace('from freeze import',f'sys.path.insert(0,{str(HERE)!r})\n        from native_a25 import'))
    cmd=[s.replace(str(SOURCE),str(RUN)).replace('/tmp/s1-frozen-A25/',str(RUN)+'/')
         for s in json.loads((SOURCE/'argv.json').read_text())]
    if not all(packed(path).is_file() for path in paths):
        execute(RUN,vendor,cmd)
    for path in paths:
        unpack(path)
    receipt=STORE/'native-complete.json'
    temporary=receipt.with_suffix('.partial')
    temporary.write_text(json.dumps(dict(labels=LABELS))+'\n')
    temporary.replace(receipt)

if __name__=='__main__':launch()

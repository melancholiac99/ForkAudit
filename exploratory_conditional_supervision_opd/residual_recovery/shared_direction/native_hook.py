"""Export named native pre-clipping ascent gradient shards on the historic split."""
import hashlib
import json
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from historical import attach
from functional import components
from measure import before, logits

STORE=Path('/dev/shm/opd-cross-function')


def drive(worker,batch,directory):
    valid=batch.batch['response_mask'].bool()
    a=batch.batch['advantages']
    ids=batch.batch['input_ids'][:,:-valid.shape[1]]
    mask=batch.batch['attention_mask'][:,:-valid.shape[1]].bool()
    hashes=[hashlib.sha256(b'20261207:'+x[m].long().cpu().numpy().astype('<i8').tobytes()).hexdigest()
            for x,m in zip(ids,mask,strict=True)]
    split=json.loads(Path(directory,'historical.json').read_text())['split']
    assert hashes==[r['hash'] for r in split]
    half=torch.tensor([r['fold'] for r in split],device=a.device)
    assert [r['positions'] for r in split]==valid.sum(1).tolist()
    m,e,_=components(batch.batch['student_top_k_log_probs'][valid],a[valid])
    functional=torch.zeros_like(a)
    functional[valid]=(m+e).to(a)
    arms={'A':a,'F':functional}
    labels=('A','A0','A1','F0','F1')
    for label in labels:
        target=arms[label[0]].clone()
        if label!='A':
            target[half!=int(label[1])]=0
        batch.meta_info['once_arm']=label
        batch.batch['advantages']=target
        out=worker.update_actor(batch)
    return out


@torch.no_grad()
def finish(actor,label,directory):
    assert actor.once_score_diff==0
    layout=actor.once_layout.hexdigest()
    if label=='A':
        actor.reference_layout=layout
    assert layout==actor.reference_layout
    rank=dist.get_rank()
    total=sum(p.grad.double().square().sum() for p in actor.once_params if p.numel())
    dist.all_reduce(total)
    if label!='A':
        shards={}
        for prefix,mod in actor.actor_module.named_modules():
            if not isinstance(mod,FSDP) or mod._handle is None:
                continue
            fp=mod._handle.flat_param
            for idx,(name,info,shape) in enumerate(zip(fp._fqns,fp._shard_param_infos,fp._shapes,strict=True)):
                if not info.in_shard:
                    continue
                full='.'.join(x for x in (prefix+'.'+name).split('.') if x and x not in ('_fsdp_wrapped_module','_checkpoint_wrapped_module','_orig_mod'))
                assert full not in shards
                if fp.grad is not None:
                    g=fp.grad.flatten().narrow(0,info.offset_in_shard,info.numel_in_shard)
                else:
                    g=fp._params[idx].grad.flatten()
                assert g.numel()==info.numel_in_shard
                shards[full]=(tuple(shape),info.intra_param_start_idx,-g.float().cpu())
        path=STORE/f'{label}-rank{rank}.pt'
        torch.save(shards,path.with_suffix('.partial'))
        path.with_suffix('.partial').replace(path)
    if rank==0:
        with (STORE/'native.jsonl').open('a') as f:
            print(json.dumps(dict(label=label,norm=total.sqrt().item(),layout=layout)),file=f)
    actor.selfrl_move=0.
    return total.sqrt().float()

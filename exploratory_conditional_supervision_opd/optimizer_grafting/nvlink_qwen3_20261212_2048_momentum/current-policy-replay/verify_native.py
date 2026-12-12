import torch,json,hashlib
from pathlib import Path
from safetensors import safe_open
from verify_states import optimizer_receipts,verify_step
train=Path('../momentum-50')
layout=json.loads(Path('layout.json').read_text())
for k in (10,25):
    cp=train/'checkpoints'/f'global_step_{k}'
    alpha=optimizer_receipts(train,k)
    ranks=verify_step(cp,k,alpha)
    report=dict(step=k,alpha=alpha,ranks=ranks)
    assert json.loads(Path(f'../checkpoint-verification-step{k}.json').read_text())==dict(alpha=alpha,saved={str(k):ranks})
    for rank in range(4):
        opt=torch.load(cp/'actor'/f'optim_world_size_4_rank_{rank}.pt',mmap=True,map_location='cpu',weights_only=False)
        group,=opt['param_groups']
        assert group['betas'][0]==.9 and group['lr']==1e-6 and group['weight_decay']==.01
        assert len(layout)==len(group['params'])==29
        for pid,entries in zip(group['params'],layout):
            m=opt['state'][pid]['exp_avg']
            assert m.numel()==(sum(n for _,n in entries)+3)//4 and torch.isfinite(m).all()
    model=Path(f'../eval-step{k}/momentum-fp32')
    idx=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    size={name:n for group in layout for name,n in group}
    assert set(idx)==set(size)|{'lm_head.weight'}
    weights={}
    for name in sorted(set(idx.values())):
        with safe_open(model/name,framework='pt') as f:
            for key in f.keys():
                t=f.get_tensor(key)
                assert t.dtype==torch.float32 and t.numel()==size.get(key,size['model.embed_tokens.weight'])
                weights[key]=hashlib.sha256(t.numpy().tobytes()).hexdigest()
    assert weights['lm_head.weight']==weights['model.embed_tokens.weight']
    report.update(beta=.9,lr=1e-6,weight_decay=.01,weights=weights)
    Path(f'verified-{k}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(k,alpha,'verified',flush=True)

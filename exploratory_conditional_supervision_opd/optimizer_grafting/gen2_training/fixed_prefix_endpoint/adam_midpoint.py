"""Score the retained AdamW step-25 checkpoint and recover the shared loss origin."""
from pathlib import Path
import json
import sys
import torch
from score_endpoint import BASE, HERE, ONPOLICY, digest, load_net, score

@torch.inference_mode()
def base_losses(student, teacher, bank):
    rows = []
    for item in bank:
        ids = torch.tensor(item['prompt']+item['answer'].tolist())[None]
        n = len(item['answer'])
        p,q = [model(ids,use_cache=False,logits_to_keep=n+1).logits[0,:-1].double().log_softmax(-1)
               for model in (student,teacher)]
        p16,ix = p.topk(16)
        adv = p16.softmax(-1)*(q.gather(1,ix)-p16)
        rows.append(dict(qid=str(item['qid']),loss=-adv.sum(-1).mean().item()))
    return rows

if __name__=='__main__':
    torch.set_num_threads(4)
    export = Path(sys.argv[1])
    source = BASE.parents[1]/'short-prefix-opd/baseline-2048/checkpoints/global_step_25/actor'
    shards = sorted(source.glob('model_world_size_4_rank_*.pt'))
    assert len(shards)==4
    bank_path = BASE.parents[1]/'conditional-feedback/diagnostic.pt'
    bank = torch.load(bank_path,map_location='cpu')
    student,teacher = [load_net(p,'cpu') for p in (BASE, BASE.parent/'teacher')]
    origin = base_losses(student,teacher,bank)
    net = load_net(export,'cpu')
    rows = score(net,student,teacher,bank)
    reference = ONPOLICY/'learning_curve/curve-25.json'
    ids = [v['qid'] for v in json.loads(reference.read_text())['graft']]
    assert ids==[v['qid'] for v in rows]==[v['qid'] for v in origin]
    out = dict(step=25,arm='adam',panel_sha256=digest(bank_path),reference_sha256=digest(reference),
               weight_sha256=digest(export/'model.safetensors'),source_shards={p.name:digest(p) for p in shards},
               rows=rows,base_loss_per_question=origin)
    (HERE/'adam25.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'block_transfer'))
from measure import BASE, WORK, dump, inputs, load_net, snapshots

CACHE = WORK.parent/'delayed-feedback'
CACHE.mkdir(exist_ok=True)
def key(prefix, q):
    return hashlib.sha256((prefix+str(q)).encode()).digest()

def sample():
    torch.set_float32_matmul_precision('highest')
    tok = AutoTokenizer.from_pretrained(BASE)
    model = load_net(BASE, 'cuda')
    post = snapshots(25, 'cuda')[0]
    with torch.no_grad():
        for n,p in model.named_parameters():
            p.copy_(post.get_parameter(n))
    cal = sorted(inputs(), key=lambda r:key('block-transfer-v1:', r['qid']))
    calibration = [(int(r['qid']),list(r['prompt'])) for r in cal]
    high = HERE.parents[1]/'residual_recovery/high_probability_reversals'
    names = json.loads((high/'results.json').read_text())['questions']
    behavior = json.loads((HERE.parents[2]/'exploratory_teacher_shift_recovery/inputs.json').read_text())['prompts']
    exclude = {tuple(behavior[q]['ids']) for q in names} | {tuple(p) for _,p in calibration}
    skip = {q for q,_ in calibration} | {int(q[1:]) for q in names}
    train = pq.read_table(BASE.parent/'train.parquet').to_pylist()
    selected = []
    for row in sorted(train,key=lambda r:key('delay-B-v1:',r['extra_info']['index'])):
        q = int(row['extra_info']['index'])
        p = tok.apply_chat_template(row['prompt'],tokenize=True,add_generation_prompt=True)
        if hasattr(p, 'keys'): p=p['input_ids']
        if q in skip or tuple(p) in exclude or len(p)>1024: continue
        selected.append((q,p))
        exclude.add(tuple(p))
        if len(selected)==64: break
    assert len(selected)==64 and len(calibration)==32
    for label,rows,cap,seed in [('B',selected,2048,20261210),('cal',calibration,64,20271210)]:
        for offset in range(0,len(rows),8):
            path=CACHE/f'{label}-{offset}.json'
            batch=rows[offset:offset+8]
            if path.exists():
                assert [r['qid'] for r in json.loads(path.read_text())]==[q for q,_ in batch]
                continue
            width=max(len(p) for _,p in batch)
            ids=torch.tensor([[tok.pad_token_id]*(width-len(p))+p for _,p in batch],device='cuda')
            mask=torch.tensor([[0]*(width-len(p))+[1]*len(p) for _,p in batch],device='cuda')
            torch.manual_seed(seed+offset)
            with torch.inference_mode():
                out=model.generate(ids,attention_mask=mask,max_new_tokens=cap,do_sample=True,temperature=1.,top_k=0,top_p=1.,repetition_penalty=1.,eos_token_id=model.config.eos_token_id,pad_token_id=tok.pad_token_id)[:,width:].tolist()
            records=[]
            for (q,p),ans in zip(batch,out):
                eos=model.config.eos_token_id
                if eos in ans: ans=ans[:ans.index(eos)+1]
                records.append(dict(qid=q,prompt=p,answer=ans))
            dump(path,records)
            print(label,offset,sum(len(r['answer']) for r in records),flush=True)

if __name__=='__main__': sample()

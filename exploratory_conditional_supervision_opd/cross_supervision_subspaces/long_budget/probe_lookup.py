"""Paired replay check for prompt lookup on archived greedy continuations."""
import json
import time
import torch
from run import OUT, configure, load_model

torch.set_float32_matmul_precision('highest')
model = load_model('Base')
configure(model, 'nativeA', {})
results=[]
for qid, offset in [(276, 4096), (438, 6144), (135, 256), (26, 1024)]:
    row=json.loads((OUT/f'nativeA-{qid}.json').read_text())
    prefix=row['prompt']+row['tokens'][:offset]
    target=row['tokens'][offset:offset+256]
    x=torch.tensor([prefix],device='cuda')
    for lookup in ([None,8] if qid in [276,135] else [8,None]):
        torch.cuda.synchronize()
        start=time.monotonic()
        with torch.inference_mode():
            y=model.generate(x,attention_mask=torch.ones_like(x),do_sample=False,max_new_tokens=len(target),
                             pad_token_id=151643,prompt_lookup_num_tokens=lookup)
        actual=y[0,len(prefix):].tolist()
        rec=dict(qid=qid,offset=offset,lookup=lookup,seconds=time.monotonic()-start,
                 match=actual==target,generated=len(actual))
        print(rec,flush=True)
        results.append(rec)
(OUT/'lookup_probe.json').write_text(json.dumps(results))

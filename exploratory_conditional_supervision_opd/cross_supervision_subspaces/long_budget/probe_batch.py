"""Compare individual and left-padded greedy decoding against archived continuations."""
import json
import time

import torch
from run import OUT, configure, load_model

torch.set_float32_matmul_precision('highest')
model = load_model('Base')
configure(model, 'nativeA', {})
records = []
for offset, ids in [(0, [135, 0, 191, 276]), (2048, [26, 438, 308, 382])]:
    rows = [json.loads((OUT / f'nativeA-{i}.json').read_text()) for i in ids]
    for width in ([1, 4] if offset == 0 else [4, 1]):
        ok = []
        torch.cuda.synchronize()
        start = time.monotonic()
        for i in range(0, len(rows), width):
            group = rows[i:i+width]
            prompts = [r['prompt'] + r['tokens'][:offset] for r in group]
            longest = max(map(len,prompts))
            x = torch.full((len(group),longest),151643,device='cuda',dtype=torch.long)
            mask = torch.zeros_like(x)
            for j,p in enumerate(prompts):
                x[j,-len(p):] = torch.tensor(p,device='cuda')
                mask[j,-len(p):] = 1
            with torch.inference_mode():
                y = model.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=128,pad_token_id=151643)
            for r,actual in zip(group,y[:,longest:].tolist()):
                ok.append(actual == r['tokens'][offset:offset+128])
        rec=dict(offset=offset,width=width,seconds=time.monotonic()-start, matches=ok)
        print(rec,flush=True)
        records.append(rec)
(OUT/'batch_probe.json').write_text(json.dumps(records))

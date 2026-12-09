import json,time
import torch
from transformers.cache_utils import DynamicCache
from run import OUT, configure, load_model
from buffer_cache import buffered_cache

torch.set_float32_matmul_precision('highest')
model=load_model('Base')
configure(model,'nativeA',{})
records=[]
with torch.inference_mode():
    for i,offset in [(276,16000),(438,30000),(26,1024)]:
        row=json.loads((OUT/f'nativeA-{i}.json').read_text())
        x=torch.tensor([row['prompt']+row['tokens'][:offset]],device='cuda')
        for fast in ([False,True] if i!=438 else [True,False]):
            cache=buffered_cache(model.config) if fast else DynamicCache(config=model.config)
            for part in x[:,:-1].split(384,dim=1):
                model(part,past_key_values=cache,use_cache=True,logits_to_keep=1)
            torch.cuda.synchronize()
            t=time.monotonic()
            y=model.generate(x,attention_mask=torch.ones_like(x),past_key_values=cache,do_sample=False,
                             max_new_tokens=128,pad_token_id=151643)
            actual=y[0,x.shape[1]:].tolist()
            rec=dict(i=i,offset=offset,fast=fast,seconds=time.monotonic()-t,match=actual==row['tokens'][offset:offset+128])
            print(rec,flush=True);records.append(rec)
            del cache,y
(OUT/'buffer_probe.json').write_text(json.dumps(records))

import os,time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from prep import BASE,D,read,save,SEED

@torch.inference_mode()
def main():
    x=read('inputs.json')
    tok=AutoTokenizer.from_pretrained(BASE/'student')
    model=AutoModelForCausalLM.from_pretrained(BASE/'student',dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    torch.manual_seed(SEED)
    names=x['groups']['Self']
    prompts=[x['prompts'][n]['ids'] for n in names]
    n=max(map(len,prompts))
    ids=torch.tensor([[tok.pad_token_id]*(n-len(p))+p for p in prompts],device='cuda')
    mask=torch.tensor([[0]*(n-len(p))+[1]*len(p) for p in prompts],device='cuda')
    start=time.monotonic()
    y=model.generate(ids,attention_mask=mask,max_new_tokens=1024,do_sample=True,temperature=1.,top_k=0,top_p=1.,pad_token_id=tok.pad_token_id)[:,n:].tolist()
    records={}
    for name,row in zip(names,y):
        if tok.eos_token_id in row:row=row[:row.index(tok.eos_token_id)]
        records[name]=dict(ids=row,depths=[k for k in (32,128,512,1024) if k<=len(row)],text=tok.decode(row))
    save('real_prefixes.json',records)
    save('rollout_runtime.json',dict(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),seed=SEED,batch=len(names)))
if __name__=='__main__':main()

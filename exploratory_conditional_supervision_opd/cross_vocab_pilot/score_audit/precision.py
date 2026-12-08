"""Same first-step spans under full precision and identical/different batching."""
from transformers import AutoModelForCausalLM
import pyarrow.parquet as pq
from replay import summaries
from shared import *

@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision('highest')
    net=AutoModelForCausalLM.from_pretrained(TEACHER,dtype=torch.float32,attn_implementation='sdpa',
        local_files_only=True,trust_remote_code=False).to('cuda:0').eval()
    row=read(STORE/'Direct-1/steps.json')[0]
    s,t=tokenizer(STUDENT),tokenizer(TEACHER);codec=SpanCodec(t)
    prompts=[tokens(t,m) for m in pq.read_table(BASE/'train.parquet',columns=['prompt'])['prompt'].to_pylist()[:4]]
    text=[s.decode(r,clean_up_tokenization_spaces=False) for r in row['replies']]
    seq=[p+list(codec.native(h)) for p,h in zip(prompts,text)]
    nll=token_nll(net,seq,t.pad_token_id,'cuda:0',[(len(p),len(x)) for p,x in zip(prompts,seq)])
    delta=[];old=[]
    for i in range(0,64,8):
        batch=row['details'][i:i+8];short=[];idx=[]
        for r in batch:
            j=r['prompt'];a=len(prompts[j])+r['teacher_start'];b=len(prompts[j])+r['teacher_stop']
            short.append(seq[j][:b]);idx.append((a,b))
        runs=token_nll(net,short,t.pad_token_id,'cuda:0',idx)
        for r,v in zip(batch,runs):
            f=-float(sum(nll[r['prompt']][r['teacher_start']:r['teacher_stop']]))
            delta.append(f+float(sum(v)));old.append(-float(sum(v))-r['log_q'])
    base=[r['q_full']-r['stored_q'] for r in read(DATA/'replay_rows.json') if r['arm']=='Direct-1' and r['step']==1]
    out=dict(fp32_reshaping=summaries(delta),bf16_reshaping=summaries(base),fp32_vs_saved_bf16=summaries(old))
    save(HERE/'precision_results.json',out);print(out)

if __name__=='__main__':main()

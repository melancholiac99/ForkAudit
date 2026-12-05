"""Freeze 100 training-domain response prefixes and score all models on the same tokens."""
import argparse
import json
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from assets import ROOT
from benchmark import MODELS,model_path
from receipts import sha

@torch.inference_mode()
def run(state):
    file=ROOT/'probe-prefixes.json'
    tok=AutoTokenizer.from_pretrained(ROOT/'student')
    def load(p):return AutoModelForCausalLM.from_pretrained(p,torch_dtype=torch.bfloat16,local_files_only=True).cuda().eval()
    base=load(ROOT/'student')
    if not file.exists():
        if state!='B':raise ValueError('Create frozen prefixes with B first.')
        torch.manual_seed(42)
        rows=[]
        for row in pq.read_table(ROOT/'probe.parquet').to_pylist():
            prompt=tok.apply_chat_template(row['prompt'],add_generation_prompt=True)
            x=torch.tensor([prompt],device='cuda')
            y=base.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=128,
                            do_sample=True,temperature=1.,top_k=0,top_p=1.,pad_token_id=tok.pad_token_id)[0,len(prompt):].tolist()
            rows.append(dict(index=row['extra_info']['index'],prompt=prompt,answer=y))
        tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(rows));tmp.replace(file)
    records=json.loads(file.read_text())
    dataset=pq.read_table(ROOT/'probe.parquet').to_pylist()
    assert len(records)==len(dataset)==100
    teacher=load(ROOT/'teacher')
    actor=base if state=='B' else teacher if state=='T' else load(model_path(state))
    sums=torch.zeros(5,dtype=torch.float64,device='cuda')
    for row,source in zip(records,dataset):
        p,y=row['prompt'],row['answer']
        assert row['index']==source['extra_info']['index'] and p==tok.apply_chat_template(source['prompt'],add_generation_prompt=True) and 0<len(y)<=128
        x=torch.tensor([p+y],device='cuda')
        def logp(m):
            return m(x,use_cache=False,logits_to_keep=len(y)+1).logits[0,:-1].float().log_softmax(-1)
        lb=logp(base);lt=logp(teacher)
        ls=lb if actor is base else lt if actor is teacher else logp(actor)
        s=ls.exp()
        sums+=torch.stack((s.new_tensor(len(y)),(s*(ls-lt)).sum(),(s*(ls-lb)).sum(),-(s*ls).sum(),(lt.exp()*(lt-ls)).sum())).double()
    n,*values=sums.tolist()
    out=dict(state=state,positions=int(n),prefix_sha256=sha(file),**dict(zip(
        ('student_teacher_RKL','student_base_RKL','entropy','teacher_student_FKL'),(v/n for v in values))))
    (ROOT/f'fixed_probe_{state}.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('state',choices=MODELS);run(ap.parse_args().state)

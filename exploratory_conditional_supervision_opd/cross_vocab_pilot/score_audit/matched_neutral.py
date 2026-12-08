"""Re-score the neutral reference at the supplementary reasoning panel's precision."""
from score import paths
from summarize import by_q,describe
from shared import *

def score_neutral(device,dtype):
    design=read(DATA/'design.json')
    rows=[dict(r) for r in design['rows'] if r['panel']=='observed_answer']
    for key,path in [('q',TEACHER),('p',STUDENT)]:
        from transformers import AutoModelForCausalLM
        net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,dtype=dtype,
                            attn_implementation='sdpa').to(device).eval().requires_grad_(False)
        tok=tokenizer(path)
        for start in range(0,len(rows),4):
            group=rows[start:start+4]
            js=[j for r in group for j in paths(tok,key=='q',r,design['messages'][r['qid']])]
            nll=token_nll(net,[j[0] for j in js],tok.eos_token_id,device,[(j[1],len(j[0])) for j in js])
            for i,r in enumerate(group):r[key]=float(sum(nll[2*i+1])-sum(nll[2*i]))
        del net
    for r in rows:r['d']=r['q']-r['p']
    obj=dict(device=device,dtype=str(dtype),design=digest(DATA/'design.json'),rows=rows)
    save(DATA/'neutral_reference.json',obj)
    return obj


def main():
    source=read(HERE/'supplement_results.json')['device']
    dtype=torch.float32
    cache=DATA/'neutral_reference.json'
    obj=read(cache) if cache.exists() else {}
    if obj.get('dtype')!=str(dtype) or obj.get('design')!=digest(DATA/'design.json'):
        obj=score_neutral(source,dtype)
    rows=obj['rows']
    scores=read(DATA/'supplement_scores.json')
    obs={(r['qid'],r['bad']):r for r in rows}
    out={}
    for k in ('gold_history','wrong_history'):
        part=[r for r in scores if r['panel']==k]
        if part:
            a=by_q([obs[r['qid'],r['bad']] for r in part]);b=by_q(part)
            out[k]=dict(questions=len(a),pairs=len(part),neutral=describe(list(a.values())),
                     difference=describe([b[q]-a[q] for q in sorted(a)]))
    save(HERE/'matched_neutral.json',dict(device=obj['device'],dtype=obj['dtype'],panels=out))
if __name__=='__main__':main()

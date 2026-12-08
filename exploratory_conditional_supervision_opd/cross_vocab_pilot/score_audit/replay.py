"""Rebuild sampled spans from rollout IDs, and independently gather causal token losses."""
import argparse
import random
import numpy as np
import pyarrow.parquet as pq
from shared import *

def summaries(values):
    a=np.abs(values)
    return dict(n=len(a),mean_abs=float(np.mean(a)),p99_abs=float(np.quantile(a,.99)),max_abs=float(max(a)))

def main(device):
    st,tt=tokenizer(STUDENT),tokenizer(TEACHER)
    codec=SpanCodec(tt)
    data=pq.read_table(BASE/'train.parquet',columns=['prompt'])['prompt'].to_pylist()[:32]
    manifest=read(PILOT/'teacher_manifest.json')
    assert all(digest(TEACHER/n)==h for n,h in manifest.items())
    orig=read(PILOT/'results.json')
    assert all(digest(STORE/n)==h for n,h in orig['files'].items())
    assets=read(PILOT/'Direct-1.json')['inputs']
    assert all(digest(Path(p))==h for p,h in assets.items())
    teacher=net_at(TEACHER,device)
    base=net_at(STUDENT,device)
    results=[]
    for arm in ('Direct-1','Functional-1'):
        path=STORE/arm/'steps.json'
        assert digest(path)==read(PILOT/(arm+'.json'))['raw_sha256']
        for row in read(path):
            step=row['step']
            msgs=data[4*step-4:4*step]
            assert row['prompts']==[tokens(st,m) for m in msgs]
            items=[];tr=[];ts=[]
            for i,ids in enumerate(row['replies']):
                text,tid,spans=common_segments(st,codec,ids)
                items.extend((i,span) for span in spans)
                p=tokens(tt,msgs[i])
                tr.append(p+list(tid));ts.append((len(p),len(tr[-1])))
            design=random.Random(71000+step).sample(items,64)
            teacher_nll=token_nll(teacher,tr,tt.pad_token_id,device,ts)
            if step==1:
                sr=[p+r for p,r in zip(row['prompts'],row['replies'])]
                base_nll=token_nll(base,sr,st.eos_token_id,device,[(len(p),len(x)) for p,x in zip(row['prompts'],sr)])
            for begin in range(0,64,8):
                batch=design[begin:begin+8]
                short=[tr[i][:ts[i][0]+span['teacher_stop']] for i,span in batch]
                xx,mm=padded(short,tt.pad_token_id,device)
                with torch.inference_mode():
                    logits=teacher(input_ids=xx,attention_mask=mm,use_cache=False).logits
                for j,(i,s) in enumerate(batch):
                    r=row['details'][begin+j]
                    assert r['prompt']==i and all(r[k]==v for k,v in s.items())
                    assert max(r['ranks'])<16 and min(r['ranks'])>=0
                    a,b=s['teacher_start'],s['teacher_stop'];off=ts[i][0]
                    l=logits[j,off+a-1:off+b-1].float()
                    score=-torch.nn.functional.cross_entropy(l,xx[j,off+a:off+b],reduction='sum').item()
                    results.append(dict(arm=arm,step=step,prompt=i,offset=s['start'],kind=s['kind'],
                        q_full=float(-sum(teacher_nll[i][a:b])),q_matched=score,stored_q=r['log_q'],
                        p_base=float(-sum(base_nll[i][s['start']:s['stop']])) if step==1 else None,
                        stored_p=r['log_p'],feedback_residual=r['feedback']-(r['log_q']-r['log_p'])))
    v=lambda k,ref:[x[k]-x[ref] for x in results if x[k] is not None]
    assert len(results)==1024
    save(DATA/'replay_rows.json',results)
    out=dict(queries=len(results),q_full=summaries(v('q_full','stored_q')),
             q_original_batch=summaries(v('q_matched','stored_q')),first_p=summaries(v('p_base','stored_p')),
             feedback=summaries([r['feedback_residual'] for r in results]),raw_sha256=digest(DATA/'replay_rows.json'),
             verified_output_hashes=len(orig['files']),device=device,dtype=str(teacher.dtype))
    save(HERE/'replay_results.json',out);print(out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');main(p.parse_args().device)

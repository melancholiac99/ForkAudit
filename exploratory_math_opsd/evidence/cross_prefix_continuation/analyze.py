"""Score continuations against the official grader; leave discordant transcripts for review."""
from collections import defaultdict
import gzip
import json
from statistics import mean,median
import sys
from evaluate import HERE,ROOT,BASE,CUT,LIMIT,SRC,MODELS,read,put,grader,sha
from transformers import AutoTokenizer
sys.path.insert(0,str(ROOT/'source/eval'))
from evaluate_math import extract_boxed_answer,grade_answer

def through(ids,text,end,tok):
    # Locate the actual sampled token completing this textual candidate.
    lo,hi=1,len(ids)
    while lo<hi:
        m=(lo+hi)//2
        decoded=tok.decode(ids[:m],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        if len(decoded.rstrip('\ufffd'))>=end:hi=m
        else:lo=m+1
    decoded=tok.decode(ids[:lo],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    assert decoded[:end]==text[:end]
    return lo

def main():
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    measure=grader()
    records=read(HERE/'prefixes.json')['records']
    byid={r['id']:r for r in records}
    scores={};files={};details={}
    for model in MODELS:
        scores[model]={}
        for lane in (0,1):
            path=HERE/f'continuations-{model}-{lane}.jsonl.gz';files[path.name]=sha(path)
            with gzip.open(path,'rt') as f:
                for line in f:
                    row=json.loads(line);r=byid[row['id']]
                    assert r['input_hash']==row['input_hash'] and r['id'] not in scores[model]
                    text=r['prefix']+row['suffix'];gold=r['gold']
                    events,_=measure.events(text,range(1,len(text)+1),gold)
                    hits=[(i,v) for i,v,ok in events if ok]
                    assert all(i>len(r['prefix']) for i,v in hits)
                    first=through(row['ids'],row['suffix'],hits[0][0]-len(r['prefix']),tok) if hits else None
                    pred=extract_boxed_answer(text)
                    final=bool(grade_answer(pred,gold))
                    length=len(row['ids'])
                    scores[model][r['id']]=dict(hit=bool(hits),correct=final,first_hit_tokens=first,
                         remaining=length,pred=pred,missing=pred is None,cap=row['finish']=='length',natural=row['finish']=='stop')
                    details[model,r['id']]=row
        assert set(scores[model])==set(byid)
    cells={};comparisons={};discordant=[]
    for source in SRC:
        ids=[r['id'] for r in records if r['source']==source]
        assert len(ids)==12
        cells[source]={}; comparisons[source]={}
        for model in MODELS:
            rows=[scores[model][i] for i in ids];hits=[r['first_hit_tokens'] for r in rows if r['hit']]
            cells[source][model]=dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in ('hit','correct','missing','cap','natural')},
                mean_remaining=mean(r['remaining'] for r in rows),first_hit_distances=hits,
                mean_first_hit_distance=mean(hits) if hits else None,median_first_hit_distance=median(hits) if hits else None)
        for model in MODELS[1:]:
            comparisons[source][model]={key:{'R100_only':[i for i in ids if scores[MODELS[0]][i][key] and not scores[model][i][key]],
                 'other_only':[i for i in ids if not scores[MODELS[0]][i][key] and scores[model][i][key]]} for key in ('hit','correct')}
        for i in ids:
            if any(len({scores[m][i][k] for m in MODELS})>1 for k in ['hit','correct']):discordant.append(i)
    put(HERE/'results.json',dict(prefixes_sha256=sha(HERE/'prefixes.json'),archives=files,cells=cells,
        paired=comparisons,per_prefix=scores,discordant=discordant))
    print(json.dumps(cells,indent=2))
if __name__=='__main__':main()

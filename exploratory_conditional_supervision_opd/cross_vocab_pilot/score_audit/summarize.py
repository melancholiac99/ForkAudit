from collections import Counter,defaultdict
import gzip
import numpy as np
from shared import *

KEYS=('q','p','d')
def vector(r):
    return np.array([[float(r[k]>0)+.5*float(r[k]==0), r[k]] for k in KEYS])

def describe(mat):
    mat=np.asarray(mat);n=len(mat)
    draws=np.random.default_rng(42).integers(n,size=(10000,n))
    mean=mat.mean(0);ci=np.quantile(mat[draws].mean(1),[.025,.975],axis=0)
    return {k:{label:dict(mean=float(mean[i,j]),ci=ci[:,i,j].tolist()) for j,label in enumerate(('win','gap'))}
            for i,k in enumerate(KEYS)}

def by_q(rows):
    group=defaultdict(list)
    for r in rows:group[r['qid']].append(vector(r))
    return {q:np.mean(values,axis=0) for q,values in group.items()}

def main():
    design=read(DATA/'design.json');out=read(DATA/'scores.json')
    rows=[{**r,**v} for r,v in zip(design['rows'],out,strict=True)]
    stats={}
    for panel in sorted({r['panel'] for r in rows}):
        part=[r for r in rows if r['panel']==panel]
        stats[panel]={}
        for kind,rs in [('all',part),('aligned',[r for r in part if r['kind']=='aligned']),
                         ('mismatch',[r for r in part if r['kind']=='mismatch'])]:
            if not rs:continue
            questions=by_q(rs)
            stats[panel][kind]=dict(pairs=len(rs),questions=len(questions),scores=describe(list(questions.values())))
        a=by_q([r for r in part if r['kind']=='aligned']);b=by_q([r for r in part if r['kind']=='mismatch'])
        both=sorted(a.keys() & b.keys())
        if both:
            stats[panel]['within_question_difference']=dict(n=len(both),scores=describe([b[q]-a[q] for q in both]))
    formats=defaultdict(dict)
    for r in rows:
        if r['panel']=='format':formats[r['qid']][r['kind']]=r
    details=Counter();parts=[]
    for pair in formats.values():
        a=pair['aligned'];b=pair['mismatch']
        assert a['good']==b['good'] and a['bad']==b['bad'] and a['m']==b['m']
        details['pairs']+=1
        if a['h']==b['h'] and a['right'][:a['decisive']]==b['right'][:b['decisive']]:
            details['identical_decisive_prefix']+=1
            if 'q_dec' in a and 'q_dec' in b:
                parts.append((b['q_dec']-a['q_dec'],(b['q']-b['q_dec'])-(a['q']-a['q_dec'])))
    fmt=dict(counts=dict(details),decomposed=len(parts),
             decisive_and_suffix_mean=np.mean(parts,0).tolist() if parts else None)
    save(HERE/'results.json',dict(panels=stats,format_detail=fmt,raw_sha256=digest(DATA/'scores.json'),
                                  paired_sha256=digest(DATA/'pairs.jsonl'),design_sha256=digest(DATA/'design.json')))
    payload=(DATA/'pairs.jsonl').read_bytes()
    (HERE/'pairs.jsonl.gz').write_bytes(gzip.compress(payload,compresslevel=6,mtime=0))
    assert gzip.decompress((HERE/'pairs.jsonl.gz').read_bytes())==payload
    for k,st in stats.items():
        v=st['all'];print(k,v['pairs'],v['questions'],[(x,v['scores'][x]['win']) for x in KEYS])
    print('format diff',stats.get('format',{}).get('within_question_difference'),fmt)
if __name__=='__main__':main()

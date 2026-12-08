"""Regrade all saved responses, check their decoded IDs, and reaggregate the old matched gold endpoint."""
import json
import sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'exploratory_selfrl_opd'))
import benchmark

def read(p):return json.loads(p.read_text())
def main():
    root=Path('/mnt/data4/ForkAudit/cross-vocab-pilot')
    truth={r['unique_id']:r['answer'] for r in map(json.loads,benchmark.MATH.read_text().splitlines())}
    extract,grade=benchmark.graders()
    correct={}
    for arm in ('Base','Direct-1','Functional-1','Phi'):
        out=read(root/arm/'generation.json');rec=read(root/arm/'graded.json')
        assert rec['grader_sha256']==benchmark.sha(benchmark.GRADER)
        model=(root/'Phi-3.5-mini-instruct' if arm=='Phi' else Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd/student'))
        tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
        assert len(out)==len(rec['rows'])==32
        for r,g in zip(out,rec['rows']):
            assert r['id']==g['id'] and truth[r['id']]==r['gold']
            text=tok.decode(r['ids'],skip_special_tokens=True)
            assert text==r['text'] and r['length']==len(r['ids'])
            ans=extract(text);assert ans==g['answer'] and bool(grade(ans,r['gold']))==g['correct']
        correct[arm]=sum(g['correct'] for g in rec['rows'])
    gold=read(root/'gold_segments.json')
    d,f=[read(root/a/'gold_scores.json') for a in ('Direct-1','Functional-1')]
    delta=[]
    for r,u,v in zip(gold,d,f):
        assert r['id']==u['id']==v['id']
        if r['pairs']:
            diff=np.array(u['nll'])-v['nll']
            m=[sum(diff[x['start']:x['stop']]) for x in r['spans']]
            delta.append(np.mean([[m[a],m[b]] for a,b in r['pairs']],axis=0))
    fd=np.mean(delta,axis=0);old=read(HERE.parent/'results.json')['stats']
    for x,z in zip(fd,['aligned','mismatch']):
        assert abs(x-old[z]['lp']['F_minus_D']['mean'])<1e-12
    (HERE/'archive_results.json').write_text(json.dumps(dict(regraded=128,correct=correct,
              aligned=float(fd[0]),mismatch=float(fd[1]),interaction=float(fd[1]-fd[0])),indent=2)+'\n')

if __name__=='__main__':main()

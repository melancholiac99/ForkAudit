"""Rebuild question-paired contrasts from SHA-verified full-length outcomes."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VOLUME = Path('/mnt/data3/ForkAudit/fork-branched-opd')
NEW = ('E', 'Entropy', 'G')
ARMS = {'Base': ('short-prefix-opd','B0'), 'A': ('short-prefix-opd','short50'),
        'C': ('conditional-supervision','C'), **{a: ('conditional-mechanism',a) for a in NEW}}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def verify():
    rng=np.random.default_rng(20261124)
    result={}
    manifest={}
    costs={}
    archive=VOLUME/'conditional-mechanism'
    completed=read_json(archive/'completion.json')
    for arm in NEW:
        stage=archive/arm/'formal'
        records=[json.loads(l) for l in (stage/'training_log.jsonl').read_text().splitlines()]
        assert [r['step'] for r in records]==list(range(1,51))
        assert read_json(stage/'verified.json')['step']==50
        assert read_json(archive/arm/'smoke/verified.json')['step']==1
        assert sha(stage/'training_log.jsonl')==sha(HERE/'logs'/arm/'formal/training_log.jsonl')
        for name,h in read_json(stage/'export.json').items():
            assert sha(stage/'export50'/name)==h
        costs[arm]=dict(steps=50,step_seconds=sum(r['data']['timing_s/step'] for r in records),
                        response_tokens=sum(r['data']['selfrl/response_tokens'] for r in records))
    macros={}
    for task,n,k in [('math500',500,2),('aime24',30,12),('aime25',30,12)]:
        indices=rng.integers(n,size=(10000,n))
        counts={}
        stats={}
        prompts={}
        for arm,(site,label) in ARMS.items():
            hits=np.full((n,k),-1)
            lengths=[]
            missing=0
            for lane in range(4):
                path=VOLUME/site/'evaluation'/label/task/f'{lane}.jsonl.gz'
                receipt=read_json(path.with_suffix('.receipt.json'))
                assert sha(path)==receipt['sha256']
                if arm in NEW:
                    assert receipt['weight_files']==read_json(archive/arm/'formal/export.json')
                rows=0
                with gzip.open(path,'rt') as stream:
                    for line in stream:
                        r=json.loads(line)
                        i,j=r['question'],r['sample']
                        key=(r['prompt_ids'],r['seed'],receipt['grader_sha256'])
                        assert prompts.setdefault(i,key)==key
                        assert i%4==lane and hits[i,j]==-1 and r['length']==len(r['ids'])
                        hits[i,j]=int(r['correct'])
                        lengths.append(r['length'])
                        missing+=int(not r['answer'])
                        rows+=1
                assert rows==receipt['rows']==len(range(lane,n,4))*k
                manifest[str(path)]=receipt
            assert np.isin(hits,[0,1]).all()
            counts[arm]=hits.sum(1)
            stats[arm]=dict(accuracy=hits.mean(),mean_length=np.mean(lengths),missing=missing/(n*k),
                            question_hits=counts[arm].tolist())
        pairs={}
        for arm in NEW:
            for ref in ('C','Base','A'):
                dif=counts[arm]-counts[ref]
                pp=dif.sum()*100/(n*k)
                samples=dif[indices].sum(1)*100/(n*k)
                key=f'{arm}-{ref}'
                pairs[key]=dict(pp=pp,ci=np.percentile(samples,[2.5,97.5]).tolist())
                if task!='math500':
                    macros.setdefault(key,[]).append((pp,samples))
            legacy=completed[arm+'_results'][task]
            assert data_close(pairs[arm+'-C'],legacy)
            assert np.isclose(stats[arm]['accuracy'],legacy['accuracy'])
            assert np.isclose(stats[arm]['mean_length'],legacy['length'])
            assert np.isclose(legacy['retention'],(counts[arm]-counts['Base']).sum()/(counts['A']-counts['Base']).sum())
        result[task]=dict(models=stats,paired=pairs)
    result['macro']={key:dict(pp=np.mean([p for p,_ in parts]),ci=np.percentile(
        np.mean([s for _,s in parts],axis=0),[2.5,97.5]).tolist()) for key,parts in macros.items()}
    for arm in NEW:
        assert data_close(result['macro'][arm+'-C'],completed[arm+'_results']['macro'])
        assert completed[arm+'_results']==read_json(HERE/(arm+'_results.json'))
    result['costs']=costs
    (HERE/'paired_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def data_close(pair,legacy):
    return bool(np.isclose(pair['pp'],legacy['delta_C_pp']) and np.allclose(pair['ci'],legacy['ci'],atol=1e-10))


if __name__=='__main__':
    verify()

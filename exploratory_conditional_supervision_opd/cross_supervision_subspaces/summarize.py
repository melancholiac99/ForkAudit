"""Archive per-matrix results and recover cross-group transfer without refitting."""
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
CACHE=Path('/mnt/data5/ForkAudit/cross-supervision-subspaces')
ARMS='ACGFR'


def summarize_group(rows):
    result={}
    for k in (4,16,32):
        for target in ARMS:
            transfer=[r['transfer'][f'{target}_{k}'] for r in rows]
            oracle=np.array([r['oracle'] for r in transfer])
            total=np.array([r['spectra'][target]['energy'] for r in rows])
            result[f'{target}_{k}']={}
            for label in transfer[0]:
                cap=np.array([r[label] for r in transfer])
                assert (cap<=oracle*1.001).all(),(target,k,label)
                result[f'{target}_{k}'][label]=dict(oracle=float(cap.sum()/oracle.sum()),total=float(cap.sum()/total.sum()),
                    median_oracle=float(np.median(cap/oracle)),median_total=float(np.median(cap/total)))
            haar=np.array([k*k/np.prod(r['shape']) for r in rows])
            result[f'{target}_{k}']['Haar_expected_total']=float((haar*total).sum()/total.sum())
    sens={}
    for tag in rows[0]['sensitivity']:
        caps,oracle,total=np.sum([[r['sensitivity'][tag][k] for k in ('cap','oracle','total')] for r in rows],axis=0)
        sens[tag]=dict(oracle=caps/oracle,total=caps/total)
    temp={}
    for target in 'AC':
        x=[r['temporal'][target] for r in rows]
        temp[target]={s:sum(t[s] for t in x)/sum(t['oracle'] for t in x) for s in 'AC'}
    corr=[];sign=[];cancellation=[];dispersion=[];high_is_first=[];triple_signed=[]
    for r in rows:
        coef=np.array([r['modes'][s] for s in 'CGFR'])
        b=coef[:,16:64]
        rank=np.arange(16,64)
        corr.append(float(spearmanr(-rank,b.min(0)).statistic))
        sign.extend((b>0).sum(0))
        cancellation.extend(abs(b.sum(0))/np.maximum(abs(b).sum(0),1e-40))
        dispersion.extend(b.std(0)/np.maximum(np.sqrt((b*b).mean(0)),1e-40))
        high_is_first.extend((np.array(r['stable_tail'])-17)%3==0)
        triple_signed.append(float(np.mean(b)))
    return dict(n=len(rows),transfer=result,sensitivity=sens,early_vs_increment=temp,
        stability=dict(tail_sign_count=np.bincount(sign,minlength=5).tolist(),tail_energy_stability_rho_median=np.median(corr),
        high_choice_is_largest_in_triplet=np.mean(high_is_first),median_cancellation=np.median(cancellation),
        median_relative_dispersion=np.median(dispersion),mean_normalized_coefficient=np.mean(triple_signed)),
        signed_median={a:{s:np.median([r['signed'][a][s] for r in rows]) for s in ARMS if s!=a} for a in ARMS},
        overlap16_median={p:np.median([r['overlap'][p]['16'] for r in rows],axis=0).tolist() for p in rows[0]['overlap']},
        median_stable_rank={s:np.median([r['spectra'][s]['energy']/r['spectra'][s]['singular'][0]**2 for r in rows]) for s in ARMS})


def geometry():
    files=sorted((CACHE/'rows').glob('*.json'))
    assert len(files)==198 and all((p.with_suffix('.pt')).exists() for p in files)
    groups=defaultdict(list)
    # Preserve exact full-precision inputs to the summary. Float32 spectra are saved separately.
    spectra={}
    with gzip.GzipFile(filename=str(HERE/'matrix_results.jsonl.gz'),mode='wb',mtime=0) as f:
        for p in files:
            r=json.loads(p.read_text());name=p.stem
            groups['blocks' if '.layers.' in name else 'vocab'].append(r)
            groups[name.split('.')[-2]].append(r)
            spectra.update({name+'/'+t:np.asarray(v['singular'],dtype=np.float32) for t,v in r['spectra'].items()})
            # Traces, full-mode coefficients and all captures remain per matrix.
            rec={**r,'name':name,'spectra':{t:{k:v for k,v in d.items() if k!='singular'} for t,d in r['spectra'].items()}}
            f.write((json.dumps(rec,separators=(',',':'))+'\n').encode())
    dest=HERE/'spectra'
    dest.mkdir(exist_ok=True)
    for layer in range(28):
        np.savez_compressed(dest/f'layer_{layer:02d}.npz',**{k:v for k,v in spectra.items() if f'.layers.{layer}.' in k})
    np.savez_compressed(dest/'vocabulary.npz',**{k:v for k,v in spectra.items() if '.layers.' not in k})
    out={group:summarize_group(rows) for group,rows in groups.items()}
    (HERE/'geometry_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


def behavior():
    panel=json.loads((HERE/'panel.json').read_text());task=json.loads((HERE/'task.json').read_text())
    ref=np.load(CACHE/'matrixA_effects.npy')
    metrics={};draws=np.random.default_rng(42).integers(0,48,(10000,48))
    for arm,r in panel.items():
        effect=np.load(CACHE/(arm+'_effects.npy'))
        denom=np.linalg.norm(effect)*np.linalg.norm(ref)
        metrics[arm]=dict(mean=np.mean(r['metrics'],axis=0).tolist(),norm=r['norm'],
            cosine=float(effect@ref/denom) if denom else None)
    def contrast(a,b,draw):
        d=np.asarray(a)-np.asarray(b)
        return [float(d.mean()),*np.quantile(d[draw].mean(1),[.025,.975]).tolist()]
    pairs=[('high','low'),('high','plain'),('low','plain'),('stable','unstable'),('common','F'),('common','oracle'),('matched','oracle')]
    pc={a+'-'+b:contrast(np.array(panel[a]['metrics'])[:,0],np.array(panel[b]['metrics'])[:,0],draws) for a,b in pairs}
    draws=np.random.default_rng(42).integers(0,32,(10000,32))
    task_rows={k:np.array([v['correct'] for v in r['rows']],dtype=float) for k,r in task.items()}
    for r in task.values():
        assert [v['id'] for v in r['rows']]==[v['id'] for v in task['base']['rows']]
    tc={a+'-'+b:contrast(task_rows[a],task_rows[b],draws) for a,b in pairs if a in task and b in task}
    for a in task:
        tc[a+'-base']=contrast(task_rows[a],task_rows['base'],draws)
    out=dict(panel=metrics,panel_contrast=pc,task={k:dict(correct=int(v.sum()),missing=sum(not x['answer'] for x in task[k]['rows']),
        capped=sum(x['cap'] for x in task[k]['rows']),mean_length=np.mean([x['length'] for x in task[k]['rows']])) for k,v in task_rows.items()},task_contrast=tc)
    (HERE/'behavior_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    (geometry if sys.argv[1]=='geometry' else behavior)()

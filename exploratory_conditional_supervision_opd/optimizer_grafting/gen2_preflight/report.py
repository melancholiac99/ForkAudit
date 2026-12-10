"""Reconstruct paired contrasts from all question scores and apply registered rules."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text())


def contrasts(arms,ids):
    rng=np.random.default_rng(42)
    draws=rng.integers(len(ids),size=(10000,len(ids)))
    scores={k:np.array(v['gains'])[ids] for k,v in arms.items()}
    res={}
    for name,v in scores.items():
        stats={'gain':v.mean()}
        for base in ('graft','fixed'):
            if base in scores:
                diff=v-scores[base]
                stats['vs_'+base]=[diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])]
        if name.endswith(('_plus','_minus')):
            other=name.split('_')[0]+('_minus' if name.endswith('_plus') else '_plus')
            diff=v-scores[other]
            stats['vs_reverse']=[diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])]
        res[name]=stats
    return res


def report():
    panels={}
    checks={}
    for tag in ('long','10','25'):
        rec=read(f'finite-{tag}.json')
        arms=rec['arms']
        assert len(arms)==12 and all(len(x['gains'])==len(rec['qids']) for x in arms.values())
        assert not set(rec['qids'][:32])&set(rec['qids'][32:64])
        if tag=='long':
            assert set(rec['qids'][:32])==set(rec['qids'][64:])
        for panel,ids in [('calibration',np.arange(32)),('diagnostic',np.arange(32,64))]:
            panels[tag+' '+panel]=contrasts(arms,ids)
        if tag=='long':
            for panel,ids in [('current primary',np.arange(80,96)),('current secondary',np.arange(64,80))]:
                panels[tag+' '+panel]=contrasts(arms,ids)
        geom=read(f'geometry-{tag}.json')
        r=np.array([v['r'] for v in geom.values()])
        e=np.array([v['innovation_fraction'] for v in geom.values()])
        checks[tag]=dict(blocks=len(r),innovation_energy_fraction=float(sum((r*e)**2)/sum(r**2)),
                         actual_motion={k:v['motion'] for k,v in arms.items()},clip=rec['clip'])
    evaluated=list(panels['long current primary'])
    decisions={}
    for arm in evaluated:
        if arm in ('adam','graft','fixed'):continue
        relevant=['long current primary','10 calibration','25 calibration','long diagnostic','10 diagnostic','25 diagnostic']
        positives=all(panels[k][arm]['vs_'+base][0]>0 for k in relevant for base in ('graft','fixed'))
        lower=all(panels[k][arm]['vs_graft'][1]>0 for k in ['long diagnostic','10 diagnostic','25 diagnostic'])
        decisions[arm]=dict(beats_both_all_means=positives,positive_three_diagnostic_intervals=lower,advance=bool(positives and lower))
    native={}
    for step in (1,5,10,25,50):
        rec=read(f'native{step}.json')
        native[str(step)]={p:contrasts(rec['arms'],np.arange(i,i+32)) for p,i in [('calibration',0),('diagnostic',32)]}
    summary=dict(panels=panels,checks=checks,decisions=decisions,native=native)
    (HERE/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Second-generation Grafting screen','',
           'Complete A objective gains after a single finite update. Graft and Adam moments and native clipping are common within each fork. Short forks use 64 on-policy responses capped at 256; the full fork uses 64 archived responses capped at 2048. Calibration and diagnostic fixed-prefix panels each have 32 distinct questions. The current long panel columns use 16 questions.','',
           '|Candidate|10→11 short calibration|25→26 short calibration|25→26 long current primary|Long primary minus Graft [95% paired CI]|','|---|---:|---:|---:|---:|']
    for name in evaluated:
        s=panels['long current primary'][name]
        mean,lo,hi=s['vs_graft']
        lines.append(f"|{name}|{panels['10 calibration'][name]['gain']:.7f}|{panels['25 calibration'][name]['gain']:.7f}|{s['gain']:.7f}|{mean:+.7f} [{lo:+.7f}, {hi:+.7f}]|")
    lines+=['','|Candidate|10 short diagnostic Δ|25 short diagnostic Δ|26 long diagnostic Δ|Advances|','|---|---:|---:|---:|---|']
    for name,verdict in decisions.items():
        cells=[]
        for tag in ('10','25','long'):
            mean,lo,hi=panels[tag+' diagnostic'][name]['vs_graft']
            cells.append(f'{mean:+.7f} [{lo:+.7f}, {hi:+.7f}]')
        lines.append('|'+name+'|'+'|'.join(cells)+f"|{verdict['advance']}|")
    lines+=['','|Original native step|Mass forward minus Graft|Mass reverse minus Graft|Alignment forward minus Graft|Alignment reverse minus Graft|','|---|---:|---:|---:|---:|']
    for step,p in native.items():
        lines.append('|'+step+'|'+'|'.join(f"{p['diagnostic'][k]['vs_graft'][0]:+.7f}" for k in ('mass_plus','mass_minus','alignment_plus','alignment_minus'))+'|')
    lines+=['','Passing candidates: '+str([k for k,v in decisions.items() if v['advance']])+'.',
            'Intervals are percentile bootstrap over questions with seed 42, conditional on each particular batch, trajectory and rule, without multiplicity correction. The short forks share prompts, and the long current prefixes and fixed calibration use the same question identities. No benchmark inference is made from these objectives. All pairwise comparisons against Graft, fixed fusion and mirrored transfers are in results.json.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()

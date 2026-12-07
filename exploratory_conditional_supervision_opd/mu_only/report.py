"""Report common-question outcomes and stratified uncertainty across tasks."""
import json,gzip,shutil
from pathlib import Path
import numpy as np
from train import HERE,ROOT,ARM,VOL
from evaluate import hist

def main():
    paths={'Base':(hist.SHORT,'B0'),'A':(hist.SHORT,'short50'),'F':(VOL/'functional-only','Functional-only'),'R':(VOL/'a-minus-beta','A-minus-beta'),'M':(ROOT,ARM)}
    events={}
    for p in (HERE.parent/'learning_outcomes/first_hit/events.jsonl.gz',VOL/'a-minus-beta/events.jsonl.gz',ROOT/'events.jsonl.gz'):
        with gzip.open(p,'rt') as f:
            for ln in f:
                x=json.loads(ln)
                events[(x['arm'],x['task'],x['q'],x['j'])]=x
    rng=np.random.default_rng(20261124)
    points={};boot={};questions={}
    for task in hist.TASKS:
        n,k=(500,2) if task=='math500' else (30,12)
        samples=rng.integers(n,size=(10000,n))
        points[task]={};boot[task]={};questions[task]={}
        for arm,(src,state) in paths.items():
            matrices={}
            for i in range(4):
                assert hist.verified(src,state,task,i)
                with gzip.open(src/'evaluation'/state/task/f'{i}.jsonl.gz','rt') as f:
                    for ln in f:
                        x=json.loads(ln);q,j=x['question'],x['sample']
                        ev=events[({'F':'Functional','R':'A-minus-beta','M':ARM}.get(arm,arm),task,q,j)]
                        hit=ev['hit']
                        assert ev['correct']==x['correct'] and q%4==i
                        vals=dict(accuracy=x['correct'],hit16k=hit is not None and hit<=16384,
                                  ever=hit is not None,lost=hit is not None and not x['correct'],
                                  length=x['length'],missing=not x['answer'])
                        vals.update({'budget'+b:v for b,v in x['budget_accuracy'].items()})
                        for key,v in vals.items():
                            if key not in matrices:matrices[key]=np.full((n,k),np.nan)
                            assert np.isnan(matrices[key][q,j])
                            matrices[key][q,j]=v
            assert all(np.isfinite(m).all() for m in matrices.values())
            byq={key:v.mean(1) for key,v in matrices.items()}
            questions[task][arm]={key:v.tolist() for key,v in byq.items()}
            points[task][arm]={key:v.mean() for key,v in byq.items()}
            boot[task][arm]={key:v[samples].mean(1) for key,v in byq.items()}
    for container in (points,boot):
        container['macro']={a:{k:(x+container['aime25'][a][k])/2 for k,x in container['aime24'][a].items()} for a in paths}
    for task in boot:
        for ref in ('A','F','R','Base'):
            points[task]['M-'+ref]={key:[points[task]['M'][key]-points[task][ref][key],
                 *np.percentile(arr-boot[task][ref][key],[2.5,97.5]).tolist()] for key,arr in boot[task]['M'].items()}
        contrast={}
        for key in boot[task]['A']:
            def interaction(rows):
                return rows['A'][key]-rows['F'][key]-rows['R'][key]+rows['M'][key]
            contrast[key]=[interaction(points[task]),*np.percentile(interaction(boot[task]),[2.5,97.5]).tolist()]
        points[task]['interaction']=contrast
    (HERE/'results.json').write_text(json.dumps(points,indent=2))
    (HERE/'per_question.json').write_text(json.dumps(questions))
    for stage in ('smoke','formal'):
        dst=HERE/'logs'/stage;dst.mkdir(parents=True,exist_ok=True)
        for name in ('feedback.jsonl','driver.jsonl','argv.json','verified.json'):
            shutil.copy2(ROOT/stage/name,dst/name)
    lines=['# μ-only OPD','','|模型|AIME24|AIME25|AIME Macro|MATH500|AIME 16k 曾显式命中|','|---|---:|---:|---:|---:|---:|']
    for a in paths:
        lines.append('|'+a+'|'+'|'.join(f"{points[t][a]['accuracy']:.2%}" for t in ('aime24','aime25','macro','math500'))+f"|{points['macro'][a]['hit16k']:.2%}|")
    for t in ('macro','math500'):
        for metric in ('accuracy','hit16k'):
            p,l,h=points[t]['M-A'][metric]
            lines+=['',f'{t} 的 {metric}，M−A 为 {100*p:+.2f} pp，题级配对 95% 区间 [{100*l:+.2f}, {100*h:+.2f}]。']
    for t in ('macro','math500'):
        for ref in ('Base','F','R'):
            p,l,h=points[t]['M-'+ref]['accuracy']
            lines+=['',f'{t} 的 M−{ref} 准确率为 {100*p:+.2f} pp，区间 [{100*l:+.2f}, {100*h:+.2f}]。']
        p,l,h=points[t]['interaction']['accuracy']
        lines+=['',f'{t} 的 A−F−R+M 为 {100*p:+.2f} pp，区间 [{100*l:+.2f}, {100*h:+.2f}]。']
    lines+=['','A 为完整监督，F 保留 μ 与熵投影，R 保留 μ 与残差，M 只保留 μ。区间只覆盖题目抽样。','',
            '[预算、行为和配对结果](results.json) · [逐题结果](per_question.json)']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()

from pathlib import Path
import numpy as np,json,math
read=lambda p:json.loads(Path(p).read_text())
pool=read('questions.json')['picks']
rng=np.random.default_rng(42)
draw={h:rng.integers(0,64,(10000,64)) for h in 'AB'}
D={};samples={}
def ci(b):return np.quantile(b,[.025,.975]).tolist()
keys=['G_M','G_G','delta','T','Tnorm','cos_old_g']
def combine(label,pair):
    samples[label]=np.mean([samples[i] for i in pair],axis=0)
    D[label]={key:float(np.mean([D[i][key] for i in pair])) for key in keys}
    D[label]['ci95']=ci(samples[label])
for k in ('10','25'):
    for s,h in ('AB','BA'):
        name=f'{k}-{s}to{h}'
        r=read(name+'/result.json')
        assert r['held']==h and r['source']==s and str(r['step'])==k
        rows=read(name+'/per_question.json')
        table={x['index']:x for x in rows}
        rows=[table[x['index']] for x in pool if x['fold']==h]
        assert len(rows)==len(table)==64
        w=np.array([x['tokens'] for x in rows])
        assert w.sum()==r['tokens']
        for arm in 'MG':
            gains=np.array([x['loss0_sum']-x['loss'+arm+'_sum'] for x in rows])
            assert math.isclose(gains.sum()/w.sum(),r['G_'+arm],abs_tol=1e-12)
        diff=np.array([x['lossG_sum']-x['lossM_sum'] for x in rows])
        assert math.isclose(diff.sum()/w.sum(),r['delta'],abs_tol=1e-12)
        b=draw[h]
        samples[name]=diff[b].sum(1)/w[b].sum(1)
        D[name]=dict(r,ci95=ci(samples[name]),positive=int((diff>0).sum()))
    combine(k,[k+'-AtoB',k+'-BtoA'])
combine('Qwen3',['10','25'])
lo,hi=D['Qwen3']['ci95']
decision='支持预测一' if hi<0 else '与预测一相反' if lo>0 else '预测一证据不足'
Path('summary.json').write_text(json.dumps(dict(seed=42,replicates=10000,results=D,prediction1=decision,prediction2='untested'),indent=2,allow_nan=False)+'\n')
print(D['Qwen3'],decision)

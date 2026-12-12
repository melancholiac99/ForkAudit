"""Create standalone SVGs from measured checkpoints and training trajectories."""
from pathlib import Path
import json,math,html
root=Path(__file__).resolve().parent
arms={'adam':('AdamW','#3069bd'),'momentum':('Momentum','#008471'),'graft':('Grafting','#c45618')}
def read(p):return json.loads((root/p).read_text())
def plot(filename,title,subtitle,panels):
    width=1100
    height=140+318*math.ceil(len(panels)/2)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Arial,sans-serif"><rect width="100%" height="100%" fill="white"/>']
    def label(x,y,s,size=13,color='#293549',weight=400,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{html.escape(s)}</text>')
    label(30,40,title,25,weight=700)
    label(30,66,subtitle,15,'#566779')
    for i,(name,color) in enumerate(arms.values()):
        label(30+145*i,97,'━ '+name,16,color,700)
    for k,(name,series,xlabel) in enumerate(panels):
        x0=100+535*(k%2)
        y0=156+318*(k//2)
        label(x0-66,y0-22,name,17,weight=700)
        values=[p for line in series.values() for p in line]
        xhigh=max(p[0] for p in values)
        low=min(p[1] for p in values)
        high=max(p[1] for p in values)
        pad=max(.00001,(high-low)*.10)
        low,high=low-pad,high+pad
        def project(x,y):return x0+420*x/xhigh,y0+210*(high-y)/(high-low)
        for i in range(5):
            y=low+i*(high-low)/4
            _,py=project(0,y)
            label(x0-10,py+4,f'{y:.4g}',12,anchor='end')
            svg.append(f'<path d="M{x0},{py} h420" stroke="#dce4ee"/>')
        for x in ([0,5,10,15,20,25] if xlabel=='Step' else [xhigh*i/4 for i in range(5)]):
            label(project(x,low)[0],y0+232,f'{x:.3g}',12,anchor='middle')
        label(x0+210,y0+254,xlabel,13,anchor='middle')
        for a,pts in series.items():
            color=arms[a][1]
            xy=[project(x,y) for x,y in pts]
            points=' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for (x,y),(px,py) in zip(pts,xy):
                svg.append(f'<circle cx="{px}" cy="{py}" r="{4 if len(pts)<6 else 2}" fill="{color}"><title>{arms[a][0]} ({x:.6g}, {y:.6g})</title></circle>')
    svg.append('</svg>')
    (root/filename).write_text('\n'.join(svg)+'\n')

def train():
    series={a:read(a+'-formal/trajectory.json') for a in arms}
    fields=[('loss','Online OPD loss'),('entropy','Student entropy (nats)'),('grad_norm','Gradient norm before clipping'),('update','Parameter movement per step'),('mean_length','Mean rollout tokens'),('cap','Fraction at the 2,048-token cap'),('distance','Cumulative parameter movement'),('allocated_gb','Peak allocated GPU memory (GiB)')]
    plot('training.svg','Qwen3-4B   /   On-policy training','All 25 updates shown. Each trajectory follows its own student policy.',[(name,{a:[(r['step'],r[k]) for r in rows] for a,rows in series.items()},'Step') for k,name in fields])
def eval_curves():
    data=read('results.json')['results']
    panels=[]
    for metric,title in [('macro','AIME 2024/25 macro (%)'),('loss','Fixed-prefix OPD loss')]:
        for x,caption in [('step','Step'),('answer_tokens','Training answer tokens (millions)'),('gpu_hours','Training GPU-hours (steps only)')]:
            series={}
            for arm in arms:
                pts=[]
                for step in (0,10,25):
                    d=data[f'{arm}_{step}' if step else 'base_0']
                    cost=d['train'][x] if step else 0
                    pts.append((cost/(1e6 if x=='answer_tokens' else 1),d['macro']*100 if metric=='macro' else d['fixed']['loss']))
                series[arm]=pts
            panels.append((title,series,caption))
    plot('efficiency.svg','Qwen3-4B   /   Checkpoint efficiency','Measured at Base, step 10 and step 25. Lines connect observed points only.',panels)
if __name__=='__main__':
    train()
    if (root/'results.json').exists():eval_curves()

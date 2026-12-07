import json, math, sys
from pathlib import Path
import torch
from launch import HERE,WORK
sys.path.insert(0,str(HERE.parent/'functional_only'))
from functional import components

def metric(x,y,weight=None):
    x,y=x.double(),y.double()
    if weight is not None:
        x,y=x*weight.sqrt(),y*weight.sqrt()
    return [(x*x).sum().item(),(y*y).sum().item(),(x*y).sum().item(),((x-y)**2).sum().item()]

def report(v):
    a,b,c,d=v
    return dict(reference_energy=a,prediction_energy=b,dot=c,error_energy=d,cosine=c/math.sqrt(a*b),
                relative_error=math.sqrt(d/a),norm_ratio=math.sqrt(b/a))

def local():
    torch.set_num_threads(2)
    batch=torch.load(WORK/'batch.pt',map_location='cpu')
    byq=[]
    aggregate={}
    checks={}
    for i in range(64):
        pred=torch.load(WORK/f'pred-{i}.pt',map_location='cpu')
        valid=batch['response_mask'][i].bool()
        lp=batch['student_top_k_log_probs'][i][valid].double()
        tq=batch['teacher_on_student_log_probs'][i][valid].double()
        w=lp.softmax(-1)
        native=tq-lp
        high=pred['endpoint'].double()-pred['base'].double()
        row={}
        def save(name,stats):
            row[name]=report(stats)
            aggregate[name]=[a+b for a,b in zip(aggregate.get(name,[0]*4),stats)]
        for name,y in [('base_endpoint',pred['base']),('teacher_endpoint',pred['endpoint'])]:
            save(name,metric(lp if name=='base_endpoint' else tq,y,w))
        save('precision_delta',metric(native,high,w))
        for source,truth in [('native',native),('fp32',high)]:
            src=w*truth
            m,e,r=components(lp,src)
            for kind in ['teacher','random']:
                d=pred[kind].double()
                hat=w*d
                mh,eh,rh=components(lp,hat)
                for key,stats in [('d',metric(truth,d,w)),('mu',metric(src.sum(-1),hat.sum(-1))),
                                  ('beta',metric(e,eh)),('r',metric(r,rh))]:
                    save(f'{source}/{kind}/{key}',stats)
        if 'fd_relative_error' in pred:checks[i]=pred['fd_relative_error']
        byq.append(dict(row=i,positions=int(valid.sum()),scores=row))
    totals={k:report(v) for k,v in aggregate.items()}
    (HERE/'per_trajectory.json').write_text(json.dumps(byq))
    (HERE/'local.json').write_text(json.dumps(dict(positions=sum(x['positions'] for x in byq),
         central_difference_checks=checks,scores=totals),indent=2))
if __name__=='__main__':local()

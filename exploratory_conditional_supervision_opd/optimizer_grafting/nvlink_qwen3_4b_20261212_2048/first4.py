from freeze4 import *
import sys,math
from preflight_replay import restore
methods=['adam','graft','momentum']
fold=int(sys.argv[1])
source,held=folds[fold],folds[1-fold]
token=lambda i:len(panel[i]['answer'])
h,data=torch.load('first-frozen.pt',weights_only=True,map_location='cpu')
assert h==digest and len(data)==32 and not set(source)&set(held)
fixed=[(torch.tensor([row['prompt']+row['answer']],device='cuda'),*(x.cuda() for x in item)) for row,item in zip(panel,data,strict=True)]
model=load_model(base,'cuda',torch.float32)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
params=list(model.named_parameters())
assert len(params)==398
initial=[p.detach().clone() for _,p in params]
def value(i):
    seq,ref,ids,a=fixed[i]
    lp,_=log_probs(model,seq,token(i),ids)
    return objective(lp.double()-ref,a).sum()
with torch.no_grad():
    baseline={i:value(i).item() for i in held}
    assert max(abs(baseline[i]-fixed[i][-1].sum().item())/token(i) for i in held)<1e-6
total=sum(map(token,source))
for j,i in enumerate(source):
    (-value(i)/total).backward()
    if j%4==3:print('grad',fold,j+1,flush=True)
norm=torch.nn.utils.clip_grad_norm_([p for _,p in params],1.,error_if_nonfinite=True).item()
assert norm>0
@torch.no_grad()
def run():
    squares=torch.zeros((len(params),2),device='cuda',dtype=torch.float64)
    chunk=1<<20
    for j,(_,p) in enumerate(params):
        for g in p.grad.flatten().split(chunk):
            squares[j,0]+=g.double().square().sum()
            squares[j,1]+=(g/(g.abs()+1e-8)).double().square().sum()
    grad,target=squares.sum(0).sqrt().tolist()
    alpha=1e-6*target/grad
    scales=torch.where(squares[:,0]>0,(squares[:,1]/squares[:,0]).sqrt(),0.).tolist()
    rows=[dict(question=panel[i]['qid'],tokens=token(i),before_loss_sum=-baseline[i]) for i in held]
    moves={}
    for method in methods:
        move=torch.zeros((),device='cuda',dtype=torch.float64)
        radii=torch.zeros(len(params),device='cuda',dtype=torch.float64)
        for j,((_,p),orig) in enumerate(zip(params,initial,strict=True)):
            p.copy_(orig).mul_(1-1e-6*.01)
            for g,w,b in zip(p.grad.flatten().split(chunk),p.view(-1).split(chunk),orig.view(-1).split(chunk),strict=True):
                moment=torch.zeros_like(g).lerp_(g,1-.9)
                if method=='adam':
                    denom=torch.zeros_like(g).addcmul_(g,g,value=1-.999).sqrt_().div_((1-.999)**.5).add_(1e-8)
                    w.addcdiv_(moment,denom,value=-1e-6/(1-.9))
                elif method=='graft':
                    direction=moment*(scales[j]/(1-.9))
                    radii[j]+=direction.double().square().sum()
                    w.add_(direction,alpha=-1e-6)
                else:w.add_(moment,alpha=-alpha/(1-.9))
                move+=(w.double()-b.double()).square().sum()
        moves[method]=move.sqrt().item()
        assert math.isclose(moves[method],1e-6*target,rel_tol=.002)
        if method=='graft':
            error=((radii.sqrt()-squares[:,1].sqrt()).abs()/squares[:,1].sqrt().clamp_min(1e-30)).max().item()
            assert error<2e-6
        for row,i in zip(rows,held,strict=True):row[method]=value(i).item()-baseline[i]
        print(fold,method,moves[method],sum(r[method] for r in rows)/sum(r['tokens'] for r in rows),flush=True)
    return dict(fold=fold,source_questions=[panel[i]['qid'] for i in source],source_tokens=total,grad_norm=norm,clipped_norm=grad,alpha=alpha,target=1e-6*target,moves=moves,graft_max_norm_error=error,rows=rows,peak_bytes=torch.cuda.max_memory_allocated())
output=Path(f'first-fold{fold}.json')
tmp=output.with_suffix('.tmp')
tmp.write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
tmp.replace(output)

from pathlib import Path
import torch,json,hashlib,time
report={}
for k in [10,25]:
    for i in (1,2):
        path=Path(f'capture-{k}/panel-{i}.pt')
        while not path.exists():time.sleep(3)
        time.sleep(1)
        data=torch.load(path,weights_only=False,map_location='cpu')
        mask=data['attention_mask'][:,-2048:].bool()
        old,t,a,ids=[data[key][mask] for key in ('student_top_k_log_probs','teacher_on_student_log_probs','advantages','student_top_k_ids')]
        exact=(t.double()-old.double())*old.double().softmax(-1)
        error=(a-exact).abs()
        n=mask.sum(1)
        qids=json.loads(Path('pool.json').read_text())['picks'][(i-1)*64:i*64]
        matched=set(tuple(r['prompt']) for r in qids)==set(tuple(x[:-2048][m[:-2048].bool()].tolist()) for x,m in zip(data['input_ids'],data['attention_mask']))
        row=dict(tokens=n.sum().item(),at_cap=int((n==2048).sum()),dtypes=[str(x.dtype) for x in (old,t,a)],max_abs=error.max().item(),mean_abs=error.mean().item(),matched=matched,unique_top16=bool((ids.sort(1).values.diff(dim=1)>0).all()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report[f'{k}-{i}']=row
        print(k,i,row,flush=True)
        assert matched and row['unique_top16'] and row['max_abs']<1e-4
Path('signal-audit.json').write_text(json.dumps(report,indent=2)+'\n')

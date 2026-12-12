from preflight_replay import load_model,log_probs,objective
import torch,json,hashlib
from pathlib import Path
base=Path('/dev/shm/forkaudit-scale/Qwen3-4B')
teacher=base.with_name('Qwen3-4B-Non-Thinking-RL-Math-Step500')
torch.set_float32_matmul_precision('highest')
panel=json.loads(Path('panel.json').read_text())
digest=hashlib.sha256(Path('panel.json').read_bytes()).hexdigest()
assert digest=='5c5b1bbc342cdf0d62ba4a46c8cf7253e491d23263aa7aeabaf549a7487d6f0b'
order=sorted(range(32),key=lambda i:(len(panel[i]['answer']),panel[i]['qid']))
folds=[sorted(order[f::2]) for f in (0,1)]
@torch.no_grad()
def freeze(f):
    student=load_model(base,'cuda',torch.float32)
    teacher_net=load_model(teacher,'cuda',torch.float32)
    data=[]
    for i,row in enumerate(panel):
        seq=torch.tensor([row['prompt']+row['answer']],device='cuda')
        n=len(row['answer'])
        before,ids=log_probs(student,seq,n)
        ref=before.double()
        t,_=log_probs(teacher_net,seq,n,ids)
        a=ref.softmax(-1)*(t.double()-ref)
        data.append((ref.cpu(),ids.cpu(),a.cpu()))
        if i%8==7:print('frozen',i+1,flush=True)
    tmp=f.with_suffix('.tmp')
    torch.save((digest,data),tmp)
    tmp.replace(f)
if __name__=='__main__':freeze(Path('first-frozen.pt'))

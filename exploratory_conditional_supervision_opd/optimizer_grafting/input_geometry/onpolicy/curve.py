"""Common-prefix progress for both real trajectories, with no feedback into training."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data5/ForkAudit/head-full-gram/formal')
sys.path.insert(0,str(HERE.parent))
from prepare import BASE, load_net, snapshots
from head_response import objective


@torch.inference_mode()
def score(net,student,teacher,bank):
    out=[]
    for item in bank:
        ids=torch.tensor(item['prompt']+item['answer'].tolist())[None]
        n=len(item['answer'])
        def lp(model):
            return model(ids,use_cache=False,logits_to_keep=n+1).logits[0,:-1].double().log_softmax(-1)
        p,q,new=lp(student),lp(teacher),lp(net)
        p16,ix=p.topk(16)
        adv=p16.softmax(-1)*(q.gather(1,ix)-p16)
        gain=(objective(new.gather(1,ix)-p16,adv)-adv).sum(-1).mean().item()
        out.append(dict(qid=str(item['qid']),gain=gain,kl=(p.exp()*(p-new)).sum(-1).mean().item(),
                        teacher_kl_gain=(q.exp()*(new-p)).sum(-1).mean().item()))
    return out


def main():
    torch.set_num_threads(4)
    bank=torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt',map_location='cpu')
    for step in ([int(sys.argv[1])] if len(sys.argv)>1 else (5,10,25,50)):
        output=ROOT/f'curve-{step}.json'
        if output.exists():continue
        latest=ROOT/'checkpoints/latest_checkpointed_iteration.txt'
        while not latest.exists() or int(latest.read_text().strip() or '0')<step:
            time.sleep(30)
        student,teacher=[load_net(p,'cpu') for p in (BASE,BASE.parent/'teacher')]
        net=load_net(BASE,'cpu')
        snap=snapshots(step,'cpu')[0]
        with torch.no_grad():
            for name,p in net.named_parameters():p.copy_(snap.get_parameter(name).bfloat16())
        graft=score(net,student,teacher,bank)
        del net
        latest=ROOT/'checkpoints/latest_checkpointed_iteration.txt'
        while not latest.exists() or int(latest.read_text().strip() or '0')<step:
            time.sleep(30)
        dest=ROOT/f'curve-export-{step}'
        subprocess.run([sys.executable,'-m','verl.model_merger','merge','--backend','fsdp',
                        '--local_dir',str(ROOT/f'checkpoints/global_step_{step}/actor'),'--target_dir',str(dest)],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT/'backend')),check=True)
        new=load_net(dest,'cpu')
        measured=score(new,student,teacher,bank)
        del new,student,teacher
        tmp=output.with_suffix('.partial')
        tmp.write_text(json.dumps(dict(step=step,graft=graft,full=measured),allow_nan=False))
        tmp.replace(output)


if __name__=='__main__':main()

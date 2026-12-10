from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import BASE,WORK,load_net,snapshots,trajectories,json

def panels(step):
    original=torch.load(WORK/str(step)/'features.pt',map_location='cpu')
    held=torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt',map_location='cpu')
    old=json.loads((HERE.parents[1]/'gen2_preflight/fresh-panel.json').read_text())
    wanted={tuple(r['prompt']) for r in held}
    assert len(held)==len(wanted)==32 and wanted.isdisjoint(tuple(r['prompt']) for r in old)
    assert {str(r['qid']) for r in held}.isdisjoint(map(str,original['qids']))
    assert wanted.isdisjoint(tuple(p) for p,_ in trajectories(step))
    extra={}
    for who in ('student','teacher'):
        path=WORK/f'followup-{step if who=="student" else "common"}-{who}.pt'
        if not path.exists():
            net=load_net(BASE if who=='student' else BASE.parent/'teacher','cpu')
            if who=='student' and step==25:
                snap=snapshots(25,'cpu')[0]
                for name,p in net.named_parameters():p.copy_(snap.get_parameter(name))
            chunks=[]
            for row in held:
                ids=torch.tensor(row['prompt']+row['answer'].tolist()[:-1])[None]
                chunks.append(net.model(ids,use_cache=False).last_hidden_state[0,len(row['prompt'])-1:].contiguous())
            v=torch.cat(chunks)
            tmp=path.with_suffix('.tmp');torch.save(v,tmp);tmp.replace(path)
            del net
        extra[who]=torch.load(path,map_location='cpu')
    extra.update(qids=[str(r['qid']) for r in held],lengths=[len(r['answer']) for r in held])
    return original,extra

if __name__=='__main__':
    torch.set_num_threads(8)
    with torch.inference_mode():
        for step in (1,25):
            panels(step)
            print('features ready',step,flush=True)

"""Evaluate alternatives on shared causal prefixes without recomputing the same question history."""
from collections import defaultdict
import torch
from common import padded


@torch.no_grad()
def student_margins(net,rows,device):
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        for side,seq in enumerate(row['S']):
            groups[row['qid']].append((i,side,seq,row['m']))
    jobs=[]
    for entries in groups.values():
        paths=[]
        for i,side,seq,m in sorted(entries,key=lambda r:-len(r[2])):
            hist=seq[:-1]
            found=next((j for j,(h,slots) in enumerate(paths) if h[:len(hist)]==hist),None)
            if found is None:
                found=len(paths)
                paths.append((hist,[]))
            for pos in range(len(seq)-m,len(seq)):
                paths[found][1].append((i,side,pos-1,seq[pos]))
        jobs.extend(paths)
    jobs.sort(key=lambda z:len(z[0]))
    out=torch.zeros((len(rows),2),dtype=torch.float64)
    for begin in range(0,len(jobs),4):
        part=jobs[begin:begin+4]
        x,mask=padded([h for h,slots in part],0,device)
        hs=net.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
        refs=[(b,*slot) for b,(_,slots) in enumerate(part) for slot in slots]
        b,i,side,p,target=torch.tensor(refs,device=device).T
        v=-torch.nn.functional.cross_entropy(net.lm_head(hs[b,p]),target,reduction='none')
        out.index_put_((i.cpu(),side.cpu()),v.cpu().double(),accumulate=True)
    return (out[:,0]-out[:,1]).tolist()

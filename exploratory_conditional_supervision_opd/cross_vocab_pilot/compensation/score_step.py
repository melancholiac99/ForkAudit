"""Full-precision scoring of the realized and alternative native paths."""
import argparse
import torch
from design import HERE, WORK, STUDENT, TEACHER, digest, read, save
from common import model, padded


def load_design():
    assert digest(WORK/'design.json')==read(HERE/'design_manifest.json')['design']
    return read(WORK/'design.json')


def selected_logp(net,seqs,positions,device):
    x,mask=padded(seqs,0,device)
    hidden=net.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    batch=torch.tensor([i for i,js in enumerate(positions) for j in js],device=device)
    pos=torch.tensor([j for js in positions for j in js],device=device)
    logits=net.lm_head(hidden[batch,pos-1])
    logp=-torch.nn.functional.cross_entropy(logits,x[batch,pos],reduction='none')
    return logp.split(list(map(len,positions)))


@torch.no_grad()
def evaluate(net,rows,side,device):
    width='m' if side=='S' else 'k'
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][side][0]))
    result=[None]*len(rows)
    for begin in range(0,len(order),4):
        same=order[begin:begin+4];seqs=[];positions=[]
        for i in same:
            r=rows[i]
            for seq in r[side]:
                seqs.append(seq)
                positions.append(list(range(len(seq)-r[width],len(seq))))
        values=[float(lp.double().sum()) for lp in selected_logp(net,seqs,positions,device)]
        for j,i in enumerate(same):
            result[i]=values[2*j]-values[2*j+1]
    return result


def unit_scores(net,row,side,device):
    pre,reply,lo,hi=('sp','sr','s','e') if side=='S' else ('tp','tr','t','u')
    off=len(row[pre]);seq=row[pre]+row[reply]
    spans=[list(range(off+z[lo],off+z[hi])) for z in row['units']]
    pos=[j for v in spans for j in v]
    lp,=selected_logp(net,[seq],[pos],device)
    return torch.stack([v.sum() for v in lp.split(list(map(len,spans)))])


def teacher(device):
    d=load_design();net=model(TEACHER,device,torch.float32)
    with torch.no_grad():
        q=[unit_scores(net,row,'T',device).tolist() for row in d['train']]
        mq=evaluate(net,d['pairs'],'T',device)
    save(WORK/'teacher.json',dict(design=digest(WORK/'design.json'),train=q,margin=mq,device=device))
    print('teacher complete',len(mq),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu')
    teacher(p.parse_args().device)

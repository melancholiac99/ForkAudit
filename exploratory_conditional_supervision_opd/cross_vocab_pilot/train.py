import argparse
from collections import Counter
import json
import random
import sys

from accelerate import cpu_offload
import pyarrow.parquet as pq

from alignment import SpanCodec
from segments import common_segments
from common import ARMS, BASE, HERE, STORE, STUDENT, TEACHER, digest, model, padded, save, tokenizer, tokens
import torch
from compute import Adam, limits, student_model

sys.path.insert(0,str(HERE.parent/'sparse_preference'))
from sparse import signal


class Teacher:
    def __init__(self):
        net = model(TEACHER).requires_grad_(False)
        self.net = cpu_offload(net,execution_device=torch.device('cuda:0'))
        self.tok = tokenizer(TEACHER)
        self.codec = SpanCodec(self.tok)

    @torch.no_grad()
    def scores(self, jobs):
        # Only the scalar path likelihood crosses this interface.
        result = []
        for start in range(0,len(jobs),8):
            batch = jobs[start:start+8]
            result.extend(batch_scores(self.net,batch,self.tok.pad_token_id,'cuda:0'))
        return torch.tensor(result).view(-1,1)


@torch.no_grad()
def batch_scores(net,batch,pad,device):
    seq = [prompt+list(before)+list(span) for prompt,before,span in batch]
    x,mask = padded(seq,pad,device)
    hidden = net.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    selected = [hidden[i,len(row)-len(item[2])-1:len(row)-1] for i,(row,item) in enumerate(zip(seq,batch))]
    logits = net.lm_head(torch.cat(selected)).float()
    targets = torch.tensor([v for item in batch for v in item[2]],device=logits.device)
    values = logits.log_softmax(-1).gather(1,targets[:,None]).flatten()
    return [z.sum().item() for z in values.split([len(item[2]) for item in batch])]


@torch.no_grad()
def rollout(net,tok,msgs,step):
    prompts = [tokens(tok,msg) for msg in msgs]
    x,mask = padded(prompts,tok.eos_token_id,'cuda:0',left=True)
    torch.manual_seed(42000+step)
    # Capture only the 16 sampled support IDs at each step, avoiding a vocab-sized trace.
    from transformers import LogitsProcessor, LogitsProcessorList
    class Capture(LogitsProcessor):
        def __init__(self):
            self.ranks = []
        def __call__(self,input_ids,scores):
            values, ids = scores.topk(16,dim=-1)
            self.ranks.append(ids.cpu())
            return torch.full_like(scores,-torch.inf).scatter_(1,ids,values)
    capture = Capture()
    y = net.generate(input_ids=x,attention_mask=mask,max_new_tokens=128,do_sample=True,
        temperature=1.,top_p=1.,top_k=16,repetition_penalty=1.,pad_token_id=tok.eos_token_id,
        logits_processor=LogitsProcessorList([capture]),use_cache=True)
    replies = []
    for row in y[:,x.shape[1]:].tolist():
        replies.append(row[:row.index(tok.eos_token_id)] if tok.eos_token_id in row else row)
    return prompts,replies,torch.stack(capture.ranks)


def segment_loss(lp,rank,log_q,lengths,arm):
    if sum(lengths)!=lp.size(0) or log_q.shape!=(len(lengths),1) or min(lengths)<1:
        raise ValueError('Expected one scalar teacher score per nonempty student span')
    log_p = torch.stack([z.sum() for z in lp.detach().gather(1,rank).flatten().split(lengths)])
    feedback = log_q.flatten().to(lp.device)-log_p
    n = torch.tensor(lengths,device=lp.device)
    credit = (feedback/n).repeat_interleave(n)[:,None]
    a = signal(lp.detach(),rank,credit,arm)
    return -(a*lp).sum()/len(lengths),log_p,feedback


def update(net,tok,teacher,opt,step,arm,msgs):
    prompts,replies,support = rollout(net,tok,msgs,step)
    items, texts, teacher_ids = [],[],[]
    for i,row in enumerate(replies):
        text,ids,spans = common_segments(tok,teacher.codec,row)
        texts.append(text)
        teacher_ids.append(ids)
        items.extend((i,span) for span in spans)
    chosen = random.Random(71000+step).sample(items,64)
    teacher_prompts = [tokens(teacher.tok,msg) for msg in msgs]
    requests, groups, ranks, details,positions = [],[],[],[],[]
    lengths = []
    for i,span in chosen:
        t0,t1 = span['teacher_start'],span['teacher_stop']
        before = teacher_ids[i][:t0]
        path = teacher_ids[i][t0:t1]
        rendered = teacher.codec.decode(teacher_prompts[i])
        for end,chars in [(t0,span['char_start']),(t1,span['char_stop'])]:
            assert teacher.codec.decode(teacher_prompts[i]+list(teacher_ids[i][:end])) == rendered+texts[i][:chars]
        requests.append((teacher_prompts[i],before,path))
        groups.append(span['kind'])
        span_ranks = []
        for j in range(span['start'],span['stop']):
            rank, = torch.where(support[j,i] == replies[i][j])[0].tolist()
            ranks.append(rank)
            span_ranks.append(rank)
            positions.append((i,j))
        lengths.append(len(span_ranks))
        details.append(dict(prompt=i,**span,ranks=span_ranks))
    q = teacher.scores(requests)
    assert q.shape == (64,1) and q.isfinite().all() and (q<=0.00001).all()
    net.train()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    x,mask = padded([p+r for p,r in zip(prompts,replies)],tok.eos_token_id,'cuda:0')
    hidden = net.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    hs = torch.stack([hidden[i,len(prompts[i])+j-1] for i,j in positions])
    logits = net.lm_head(hs).float()
    candidates = torch.stack([support[j,i] for i,j in positions]).to(logits.device)
    lp = logits.log_softmax(-1).gather(1,candidates)
    rank = torch.tensor(ranks, device=lp.device)[:,None]
    loss,log_p,feedback = segment_loss(lp,rank,q,lengths,arm)
    loss.backward()
    norm = opt.step(step)
    net.gradient_checkpointing_disable()
    net.eval()
    for row,qs,ps,ds in zip(details,q.flatten().tolist(),log_p.tolist(),feedback.tolist()):
        row.update(log_q=qs,log_p=ps,feedback=ds)
    return dict(step=step,queries=len(q),eligible_spans=len(items),credited_tokens=sum(lengths),
                rollout_tokens=sum(map(len,replies)),groups=dict(Counter(groups)),grad_norm=norm,
                prompts=prompts,replies=replies,details=details)


def main(arm):
    limits()
    teacher_manifest = json.loads((HERE/'teacher_manifest.json').read_text())
    shards = json.loads((TEACHER/'model.safetensors.index.json').read_text())['weight_map'].values()
    for name in set(shards):
        assert (TEACHER/name).stat().st_size > 2**30
    for name, expected in teacher_manifest.items():
        assert digest(TEACHER/name) == expected, name
    inputs = json.loads((HERE.parent/'sparse_preference/logs/Direct-1/inputs.json').read_text())['verified_inputs']
    for path in (STUDENT/'model.safetensors',STUDENT/'tokenizer.json',BASE/'train.parquet'):
        assert digest(path)==inputs[str(path)]
    teacher = Teacher()
    net,tok = student_model(STUDENT),tokenizer(STUDENT)
    data = pq.read_table(BASE/'train.parquet',columns=['prompt'])['prompt'].to_pylist()[:32]
    assert len({r[0]['content'] for r in data})==32
    dest = STORE/arm
    dest.mkdir(exist_ok=True)
    rows = []
    opt = Adam(net)
    for step in range(1,9):
        rows.append(update(net,tok,teacher,opt,step,arm,data[4*step-4:4*step]))
        save(dest/'steps.json',rows)
        print(arm,step,rows[-1]['groups'],rows[-1]['grad_norm'],flush=True)
    del opt
    net.save_pretrained(dest)
    tok.save_pretrained(dest)
    save(HERE/(arm+'.json'),dict(arm=arm,seed=42,queries=sum(r['queries'] for r in rows),
        steps=[{k:v for k,v in r.items() if k not in ('prompts','replies','details')} for r in rows],
        raw_sha256=digest(dest/'steps.json'),weight_sha256=digest(dest/'model.safetensors'),
        inputs={str(p):inputs[str(p)] for p in (STUDENT/'model.safetensors',STUDENT/'tokenizer.json',BASE/'train.parquet')}))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=ARMS);main(p.parse_args().arm)

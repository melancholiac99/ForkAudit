"""Paired gold-solution likelihood and short-budget held-out math generation."""
import argparse
import fcntl
import subprocess
import sys

import json
import torch
from common import ARMS, HERE, STORE, STUDENT, TEACHER, digest, math_rows, padded, question, save, tokenizer, tokens
from compute import limits,student_model


@torch.inference_mode()
def gold_scores(net,rows,pad):
    scores = []
    for start in range(0,len(rows),4):
        batch = rows[start:start+4]
        x,mask = padded([r['prompt']+r['ids'] for r in batch],pad,'cuda:0')
        hs = net.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
        for i,r in enumerate(batch):
            n,m = len(r['prompt']),len(r['ids'])
            values = []
            for j in range(0,m,32):
                count = min(32,m-j)
                logits = net.lm_head(hs[i,n+j-1:n+j-1+count]).float()
                target = torch.tensor(r['ids'][j:j+count],device=logits.device)
                values.extend(torch.nn.functional.cross_entropy(logits,target,reduction='none').tolist())
            scores.append(dict(id=r['id'],nll=values))
    return scores


@torch.inference_mode()
def generate(net,tok,rows):
    results = []
    size = 16
    for start in range(0,len(rows),size):
        batch = rows[start:start+size]
        prompts = [tokens(tok,question(r['problem'])) for r in batch]
        x,mask = padded(prompts,tok.eos_token_id,'cuda:0',left=True)
        eos = net.generation_config.eos_token_id
        stops = {eos} if isinstance(eos,int) else set(eos)
        ys = net.generate(input_ids=x,attention_mask=mask,max_new_tokens=2048,do_sample=False,
                     pad_token_id=tok.eos_token_id,temperature=1.,top_p=1.,use_cache=True)
        for r,out in zip(batch,ys[:,x.shape[1]:].tolist()):
            end = next((i+1 for i,v in enumerate(out) if v in stops),len(out))
            ids = out[:end]
            results.append(dict(id=r['unique_id'],text=tok.decode(ids,skip_special_tokens=True),
                           ids=ids,length=len(ids),gold=r['answer']))
        print('generated',start+len(batch),flush=True)
    return results


def main(arm,part):
    limits()
    path = {'Base':STUDENT,'Phi':TEACHER}.get(arm,STORE/arm)
    gold = STORE/'gold_segments.json'
    assert digest(gold)==json.loads((HERE/'gold_manifest.json').read_text())['gold_sha256']
    dest = STORE/arm
    dest.mkdir(exist_ok=True)
    with (dest/'evaluation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        need_gold = arm!='Phi' and part in ('all','gold') and not (dest/'gold_verified.json').exists()
        need_task = part in ('all','task') and not (dest/'graded.json').exists()
        if not (need_gold or need_task):
            return
        net,tok = student_model(path),tokenizer(TEACHER if arm=='Phi' else STUDENT)
        if need_gold:
            save(dest/'gold_scores.json',gold_scores(net,json.loads(gold.read_text()),tok.eos_token_id))
            save(dest/'gold_verified.json',dict(gold_sha256=digest(gold),scores_sha256=digest(dest/'gold_scores.json')))
        if need_task:
            save(dest/'generation.json',generate(net,tok,math_rows()[:32]))
            subprocess.run(['/mnt/data/ForkAudit/math-opsd/conda-env/bin/python',HERE/'grade.py',arm],check=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=('Base','Phi')+ARMS)
    p.add_argument('--part',choices=('gold','task','all'),default='all')
    a=p.parse_args();main(a.arm,a.part)

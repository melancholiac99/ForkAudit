"""Read the existing counterbalanced probes on the same normalized displacements."""
import argparse
import sys
from collections import defaultdict
import torch
import numpy as np
from design import HERE, WORK, STORE, STUDENT, read, save, digest, tokenizer
from common import model
from run_step import ARMS, apply_step
from student_eval import student_margins
from analyze import summary

sys.path.insert(0,str(HERE.parent/'score_audit'))
from score import paths


def main(device=None):
    u=read(WORK/'updates.json');device=device or u['device']
    score_dir=STORE/'score-audit'
    manifest=read(HERE.parent/'score_audit'/'provenance.json')['evidence']
    for f in ('supplement_design.json','supplement_scores.json'):
        assert digest(score_dir/f)==manifest[f]
    d=read(score_dir/'supplement_design.json')
    e=read(score_dir/'supplement_scores.json')
    cases=[];out=[];tok=tokenizer(STUDENT)
    for r,z in zip(d['rows'],e,strict=True):
        if r['panel']!='role' or r['kind']!='mismatch':continue
        msg=d['messages'][r['key']]
        assert r['qid']==z['qid'] and r['right']==z['right'] and r['rev']==z['rev']
        js=paths(tok,False,r,msg)
        cases.append(dict(qid=r['qid'],S=[j[0] for j in js],m=r['m']))
        out.append(dict(qid=r['qid'],rev=r['rev'],x=r['right'],y=r['wrong'],teacher=z['q'],archive_base=z['p']))
    qs=defaultdict(list)
    for i,r in enumerate(out):qs[r['qid']].append(i)
    assert len(qs)==39 and all(len(ij)==2 and out[ij[0]]['x']==out[ij[1]]['y'] for ij in qs.values())
    net=model(STUDENT,device,torch.float32)
    base=np.array(student_margins(net,cases,device));q=np.array([r['teacher'] for r in out])
    check=float(max(abs(base-np.array([r['archive_base'] for r in out]))))
    assert check<.005
    for r,x in zip(out,base):r['base']=float(x)
    stats={}
    for arm in ARMS:
        a=u['arms'][arm];clip=min(1.,1./(a['grad_norm']+1e-6))
        norm=apply_step(net,arm,device,clip,a['scale'])
        assert abs(norm/a['matched_displacement']-1)<1e-5
        v=np.array(student_margins(net,cases,device))
        gain=abs(q-base)-abs(q-v)
        stats[arm]=dict(**summary(gain,[r['qid'] for r in out]),both=sum(
                      all(gain[i]>0 for i in ij) for ij in qs.values()))
        for r,x in zip(out,v):r[arm]=float(x)
        print('role probes',arm,stats[arm],flush=True)
    save(HERE/'roles.json',dict(device=device,archive_base_max_abs_difference=check,
        inputs={f:manifest[f] for f in ('supplement_design.json','supplement_scores.json')},
        summary=stats,rows=out))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device');main(p.parse_args().device)

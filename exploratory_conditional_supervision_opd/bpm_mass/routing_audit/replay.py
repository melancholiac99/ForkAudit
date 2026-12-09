"""Replay target construction at the actual loss entry, on the historical eight prompts."""
from pathlib import Path
import sys
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import STUDENT,TEACHER,design
from objective import Objective


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    pt,qt = [AutoTokenizer.from_pretrained(p,local_files_only=True) for p in (STUDENT,TEACHER)]
    net = AutoModelForCausalLM.from_pretrained(TEACHER,dtype=torch.bfloat16,local_files_only=True).eval()
    obj = Objective(pt,qt,net.lm_head,'cpu')
    impl = obj.impl
    def byte_classes(surfaces, width):
        return torch.tensor([surfaces[i][0] if i in surfaces else 256 for i in range(width)])

    teacher_classes = byte_classes(obj.t, net.lm_head.out_features)
    student_classes = byte_classes(obj.s, 32064)

    def marginal(target, classes, residual=0.):
        mass = torch.zeros(257, dtype=torch.float64)
        mass.scatter_add_(0, classes[:len(target)], target.double())
        mass[-1] += residual
        return mass

    original = {k:impl[k] for k in ('intervene','scatter_target_divergence_sum_local','apply_chain_scatter_deltas')}
    archived = design.read(design.HERE/'routes.json')['positions']
    records = []
    head_data = []
    watched = {}
    pending = []
    arms = {}
    repairs = {}
    def intervene(args,target,z,rows):
        original['intervene'](args,target,z,rows)
        pending[:] = list(rows)
        for i,j in enumerate(rows):
            if j in watched:
                v = arms[j] = {}
                v['raw'] = target[i].clone()
                v['teacher_top'] = int(z[i].argmax())
                teacher_probs = z[i].double().softmax(0)
                v['teacher_bytes'] = marginal(teacher_probs, teacher_classes)
                if '--head-cache' in sys.argv and args.arm == 'BPM':
                    v['direct'] = torch.zeros(32064, dtype=torch.float64)
                    v['direct'][args.exact_sid] = teacher_probs[args.exact_tid]
    def apply(target,other,rows,sids,deltas):
        before = target.double().clone()
        residual = other.double().clone()
        for j,k,d in zip(rows,sids,deltas):
            if k < 0:
                residual[j] += d.item()
            else:
                before[j,k] += d.item()
        for i,j in enumerate(pending):
            if j in watched:
                repairs[j] = float(before[i].clamp_max(0).abs().sum()+residual[i].clamp_max(0).abs())
        return original['apply_chain_scatter_deltas'](target,other,rows=rows,sids=sids,deltas=deltas)
    def loss(z,target,other,*args,**kwargs):
        for i,j in enumerate(pending):
            if j in watched:
                arms[j].update(final=target[i].clone(), rest=other[i].item())
        pending.clear()
        return original['scatter_target_divergence_sum_local'](z,target,other,*args,**kwargs)
    impl.update(intervene=intervene,apply_chain_scatter_deltas=apply,scatter_target_divergence_sum_local=loss)
    share=obj.args.exact_sid
    chain_panel = '--chain' in sys.argv
    rows = design.read(design.DATA / 'rows.json')
    for row in rows if chain_panel else rows[::4]:
        reply=row['s'][row['ns']:]
        ti,strict=obj.align(reply)
        assert ti == row['t'][row['nt']:]
        if chain_panel:
            continuation = b''.join(obj.s[i] for i in reply)
            spans = design.positions(reply, obj.s)
            trie = obj.args._bpm_global_maps[4]
            watched = {j: None for (start, end), j in spans.items()
                       if j in strict and impl['realized_merge_candidates'](trie, continuation, start, end-start)}
        else:
            watched = {r['student_index']: r for r in archived if r['id'] == row['id']}
        if not watched:
            continue
        h=net.model(torch.tensor([row['t']]),use_cache=False).last_hidden_state[0,row['nt']-1:]
        assert set(watched)<=set(strict)
        both={}
        for arm in ('BPM','Mass'):
            arms={}; repairs={}
            obj.loss(arm,torch.zeros(len(reply),32064),reply,ti,h,strict)
            assert set(arms)==set(watched)
            both[arm]=arms
            for j,v in arms.items(): v['clipped']=repairs.get(j,0.)
        for j,ref in watched.items():
            rec=dict(id=row['id'],index=j,actual=obj.s[reply[j]].decode(errors='backslashreplace'))
            for arm,rows in both.items():
                v=rows[j]; target=v['final']; resid=v['rest']
                top=lambda x:int(share[x[share].argmax()])
                rec[arm]=dict(raw_top=top(v['raw']),final_top=top(target),
                              row_sum=float(target.double().sum()+resid),minimum=min(float(target.min()),resid),
                              clipped=v['clipped'],correction_l1=(target-v['raw']).abs().sum().item())
                v['bytes'] = marginal(target, student_classes, resid)
                rec[arm]['teacher_byte_tv'] = .5 * float((v['bytes'] - v['teacher_bytes']).abs().sum())
            target_delta = both['BPM'][j]['final'].double() - both['Mass'][j]['final'].double()
            rec['shared_total_delta'] = float(target_delta[share].sum())
            outside_delta = target_delta.clone()
            outside_delta[share] = 0
            rec['outside_max_delta'] = float(outside_delta.abs().max())
            rec['residual_delta'] = both['BPM'][j]['rest'] - both['Mass'][j]['rest']
            rec['cross_byte_tv'] = .5 * float((both['BPM'][j]['bytes'] - both['Mass'][j]['bytes']).abs().sum())
            rec['teacher_top']=qt.decode([both['BPM'][j]['teacher_top']])
            rec['post_tv']=float(((both['BPM'][j]['final'].double()-both['Mass'][j]['final']).abs().sum()+abs(both['BPM'][j]['rest']-both['Mass'][j]['rest']))*.5)
            records.append(rec)
            if '--head-cache' in sys.argv:
                head_data.append(dict(id=row['id'], index=j, **{
                    arm: both[arm][j]['final'][3:32000].clone() for arm in ('BPM','Mass')
                }, byte_target=both['BPM'][j]['teacher_bytes'][:256].clone(),
                    direct=both['BPM'][j]['direct'][3:32000].clone()))
        print(row['id'],len(records),flush=True)
    if '--head-cache' in sys.argv:
        path = Path(sys.argv[sys.argv.index('--head-cache')+1])
        torch.save(head_data, path)
    (HERE/('chain.json' if chain_panel else 'replay.json')).write_text(json.dumps(records,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main()

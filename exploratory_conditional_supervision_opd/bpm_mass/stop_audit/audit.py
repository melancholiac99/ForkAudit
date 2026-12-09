"""Post-hoc audit of the frozen run. Run using the original training Python on CPU."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import ROOT, STUDENT, TEACHER, data, design, save, template


def records():
    stops = set(design.read(STUDENT/'generation_config.json')['eos_token_id'])
    stats = {}
    for arm in ('Base','BPM','Mass','Strict'):
        out = {}
        if arm != 'Base':
            by_block, terminals, tokens = [0]*5, Counter(), Counter()
            for step in range(1,51):
                receipt = design.read(ROOT/arm/f'step-{step:02d}.json')
                batch = design.read(ROOT/'engine'/(receipt['rollout_key']+'.out.json'))['rows']
                assert len(batch)==64
                for row in batch:
                    ids = row['ids']
                    assert not stops.intersection(ids[:-1])
                    assert (ids[-1] in stops) == (row['reason']=='stop')
                    by_block[(step-1)//10] += int(row['reason']=='length')
                    tokens[row['reason']] += len(ids)
                    if ids[-1] in stops:
                        terminals[ids[-1]] += 1
            out.update(train_capped_per_640=by_block, train_terminal_ids=dict(terminals),
                       train_tokens=dict(tokens))
        source = ROOT/'engine/Base-eval.out.json' if arm=='Base' else ROOT/arm/'evaluation.json'
        rows = design.read(source)['rows']
        long = design.read(ROOT/'long-budget'/f'{arm}.graded.json')['rows']
        ends = Counter()
        repeated = 0
        for i,(row,grade) in enumerate(zip(rows,long,strict=True)):
            assert row['id']==grade['id']
            assert not stops.intersection(row['ids'][:-1])
            assert (row['ids'][-1] in stops)==(row['reason']=='stop')
            ends[(grade['long']['reason'],grade['long']['missing'])] += 1
            if grade['long']['reason']=='length':
                ext = design.read(ROOT/'long-budget'/arm/f'{i:03d}.json')
                tail = ext['suffix'][-512:]
                assert len(tail)==512 and not stops.intersection(ext['suffix'])
                distinct = len({tuple(tail[j:j+8]) for j in range(505)})
                repeated += int(distinct/505 < .5)
        out.update(eval_8192=[dict(reason=k[0],missing=k[1],count=v) for k,v in sorted(ends.items())],
                   repetitive_8192_caps=repeated)
        stats[arm] = out
    save(HERE/'counts.json',stats)


def endpoints(teacher):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    path = TEACHER if teacher else STUDENT
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                device_map={'':'cpu'},attn_implementation='sdpa').eval()
    # Use FP32 CPU linear operations on stored BF16 weights, then round their outputs.
    def linear(layer,x):
        bias = layer.bias.float() if layer.bias is not None else None
        return torch.nn.functional.linear(x.float(),layer.weight.float(),bias).to(x.dtype)
    for layer in model.modules():
        if isinstance(layer,torch.nn.Linear):
            layer.forward = linear.__get__(layer,type(layer))
    train,_ = data()
    teacher_bytes,student_bytes = design.surfaces()
    stops = design.read(path/'generation_config.json')['eos_token_id']
    rows = design.read(ROOT/'engine/first.out.json')['rows']
    selected = [i for i,row in enumerate(rows) if row['reason']=='stop'][:8]
    output = []
    with torch.inference_mode():
        for i in selected:
            row = rows[i]
            assert row['id']==train[i]['extra_info']['index']
            ids, end = row['ids'][:-1],row['ids'][-1]
            assert end in (32007,32001,32000)
            if teacher:
                content = b''.join(student_bytes[v] for v in ids if v in student_bytes)
                ids = tok.encode(content.decode(),add_special_tokens=False)
                assert content == b''.join(teacher_bytes[v] for v in ids)
            prefix = template(tok,train[i]['prompt'],teacher)
            hidden = model.model(torch.tensor([prefix+ids]),use_cache=False).last_hidden_state[0,-1]
            logits = model.lm_head(hidden).float()
            if teacher:
                logits = logits[:len(tok)]
            probs = logits.softmax(0)
            p_stop = probs[stops].sum().item()
            output.append(dict(index=i,problem_id=row['id'],content_length=row['length']-1,stop_id=end,
                               pstop=p_stop,pbridge=p_stop if teacher else probs[end].item(),
                               top=tok.convert_ids_to_tokens(logits.argmax().item())))
    save(HERE/(('teacher' if teacher else 'student')+'.json'),output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=('counts','student','teacher'))
    args=parser.parse_args()
    if args.part=='counts':
        records()
    else:
        endpoints(args.part=='teacher')

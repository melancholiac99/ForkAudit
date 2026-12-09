"""Teacher-forced next-token scores on archived fixed prefixes; no decoding or training."""
import argparse
import fcntl
import os
import json
from pathlib import Path
import sys
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from panel import HERE, ROOT, WORK, STUDENT, TEACHER, MODELS, data, design, eval_msg, hash_ids, save, template
sys.path.insert(0,str(HERE.parent/'long_budget'))
from generate import restore


class Checkpoint:
    def __init__(self, model):
        self.model = model

    def collective_rpc(self, method, args):
        assert method=='load_bpm_policy'
        meta,=args
        raw=torch.from_file(meta['path'],size=meta['size'],dtype=torch.bfloat16)
        weights={name:raw.narrow(0,offset,n).reshape(shape) for name,offset,n,shape in meta['layout']}
        self.model.load_state_dict(weights,strict=True,assign=True)
        return [len(weights)]


def score(model_name, backend, work):
    torch.set_num_threads(int(os.environ.get("PREFIX_AUDIT_THREADS","6")))
    torch.set_num_interop_threads(1)
    teacher=model_name=='Teacher'
    path=TEACHER if teacher else STUDENT
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                    device_map={'':'cpu'},attn_implementation='sdpa').eval()
    stops=sorted(design.read(path/'generation_config.json')['eos_token_id'])
    tb,sb=design.surfaces()
    surfaces=tb if teacher else sb
    student_stops=set(design.read(STUDENT/'generation_config.json')['eos_token_id'])
    _,qs=data()
    points=design.read(work/'points.json')
    source_hash=design.sha(work/'points.json')
    sites={}
    for j,p in enumerate(points):
        if model_name not in p['models']:continue
        assert qs[p['index']]['unique_id']==p['id']
        prompt=template(tok,eval_msg(qs[p['index']]),teacher)
        ids=p['prefix']
        if teacher:
            raw=b''.join(sb[t] for t in ids)
            ids=tok.encode(raw.decode(),add_special_tokens=False)
            assert raw==b''.join(tb[t] for t in ids)
        key=(p['index'],tuple(prompt+ids))
        sites.setdefault(key,[]).append(j)
    directory=work if backend=='cpu' else work/backend
    filename=directory/(model_name+'.json')
    if filename.exists():
        cache=design.read(filename)
        assert cache['panel']==source_hash and cache['model']==model_name
    else:
        cache=dict(panel=source_hash,model=model_name,backend=backend,rows={})
    def linear(layer, x):
        bias=layer.bias.float() if layer.bias is not None else None
        return torch.nn.functional.linear(x.float(),layer.weight.float(),bias).to(x.dtype)
    with tempfile.TemporaryDirectory() as scratch,torch.inference_mode():
        if model_name not in ('Base','Teacher'):
            key=design.read(ROOT/model_name/'evaluation.json')['key']
            sha=restore(Checkpoint(net),model_name,key,Path(scratch))
            assert cache.get('weights_sha256',sha)==sha
            cache['weights_sha256']=sha
        if backend=='cuda':
            if os.environ.get('PREFIX_AUDIT_OFFLOAD') == '1':
                from accelerate import cpu_offload
                cpu_offload(net,execution_device=torch.device('cuda:0'))
            else:
                net.to('cuda:0')
        else:
            for m in net.modules():
                if isinstance(m,torch.nn.Linear):m.forward=linear.__get__(m,type(m))
        # When one requested sequence is an exact prefix of another, gather both
        # last hidden rows from the same causal forward. Teacher retokenization
        # is performed before this comparison.
        pending=set(sites)
        for key in sorted(sites,key=lambda k:(k[0],-len(k[1]),k[1])):
            i,ids=key
            if key not in pending:continue
            matching=[k for k in pending if k[0]==i and ids[:len(k[1])]==k[1]
                      and (teacher or k==key or not any(points[j].get('block') for j in sites[k]))]
            pending.difference_update(matching)
            if all(str(j) in cache['rows'] for k in matching for j in sites[k]):continue
            extra=next((points[j].get('block',[]) for k in matching if k==key for j in sites[k]
                        if points[j].get('block')),[]) if not teacher else []
            input_ids=(*ids,*extra[:-1]) if extra else ids
            hidden=net.model(torch.tensor([input_ids],device=backend),use_cache=False).last_hidden_state
            for k in matching:
                logits=net.lm_head(hidden[0,len(k[1])-1]).float()
                if teacher:logits=logits[:len(tok)]
                prob=logits.softmax(0)
                stop=float(prob[stops].sum())
                stop_best=float(logits[stops].max())
                content=logits.clone();content[stops]=-torch.inf
                best=int(logits.argmax()); best_continue=int(content.argmax())
                for j in sites[k]:
                    p=points[j];actual=p['actual'];top_bytes=surfaces.get(best,b'')
                    observed=bytes.fromhex(p['observed_bytes'])
                    compatible=(best in stops) if actual in student_stops else bool(
                        top_bytes and observed and (observed.startswith(top_bytes) or top_bytes.startswith(observed)))
                    cache['rows'][str(j)]=dict(stop=stop,stop_margin=stop_best-float(content.max()),top=best,
                        top_text=tok.decode([best],clean_up_tokenization_spaces=False),top_is_stop=best in stops,
                        next_content=tok.decode([best_continue],clean_up_tokenization_spaces=False),byte_compatible=compatible,
                        actual_probability=None if teacher else float(prob[actual]),
                        actual_is_top=None if teacher else best==actual,context_tokens=len(k[1]))
                    block=p.get('block',[])
                    if block and not teacher:
                        assert k==key and block==extra
                        start=len(ids)-1
                        block_z=net.lm_head(hidden[0,start:start+len(block)]).float()
                        target=torch.tensor(block,device=backend)
                        chosen=block_z.log_softmax(-1).gather(1,target[:,None]).squeeze(1)
                        cache['rows'][str(j)]['block_mean_logprob']=float(chosen.mean())
            save(filename,cache)
            print(model_name,'scored',len(cache['rows']),'/',sum(map(len,sites.values())),flush=True)
    assert len(cache['rows'])==sum(map(len,sites.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=MODELS)
    p.add_argument('--backend',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--mass-census',action='store_true')
    args=p.parse_args();name=args.model
    work=WORK/'mass_census' if args.mass_census else WORK
    directory=work if args.backend=='cpu' else work/args.backend
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/(name+'.lock')).open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=directory/(name+'.json')
        points=design.read(work/'points.json')
        required={str(i) for i,point in enumerate(points) if name in point['models']}
        cached=design.read(path) if path.exists() else {}
        if (cached.get('panel')!=design.sha(work/'points.json') or cached.get('model')!=name or
                set(cached.get('rows',{}))!=required):
            score(name,args.backend,work)

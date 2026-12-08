import statistics
import time

import torch

from design import DATA, HERE, TEACHER, read, routing, save, surfaces
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM


def scatter(p, dest, size):
    return p.new_zeros((len(p),size)).scatter_add_(1,dest.expand_as(p),p)


def get_logits(rows):
    # Stage one module at a time to keep the concurrent CPU replay small.
    cfg=AutoConfig.from_pretrained(TEACHER,local_files_only=True)
    with init_empty_weights():
        net=AutoModelForCausalLM.from_config(cfg,attn_implementation='sdpa').eval()
    index=read(TEACHER/'model.safetensors.index.json')['weight_map']
    def stage(name,module):
        def load(_module,_inputs):
            state={}
            for key in module.state_dict():
                full=name+'.'+key
                with safe_open(TEACHER/index[full],framework='pt') as f:
                    state[key]=f.get_tensor(full).float()
            module.load_state_dict(state,assign=True)
        def release(mod, args, output):
            mod.to_empty(device='meta')

        module.register_forward_pre_hook(load)
        module.register_forward_hook(release)
    stage('model.embed_tokens',net.model.embed_tokens)
    for i,layer in enumerate(net.model.layers):
        stage(f'model.layers.{i}',layer)
    stage('model.norm',net.model.norm)
    stage('lm_head',net.lm_head)
    sites=torch.tensor([[r['nt']+b-1 for _,b in r['sites']] for r in rows])
    ids=[torch.tensor(r['t'][:max(js).item()+1]) for js,r in zip(sites,rows)]
    batch=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
    attn=torch.arange(batch.shape[1])[None,:]<torch.tensor(list(map(len,ids)))[:,None]
    h=net.model(input_ids=batch,attention_mask=attn,use_cache=False).last_hidden_state
    return net.lm_head(h[torch.arange(len(rows))[:,None],sites])


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    t,s=surfaces()
    mapping,unknown=routing(t,s)
    u=set(unknown)
    exact=torch.tensor([t[i]==s[j] for i,j in enumerate(mapping)])
    to_u=torch.tensor([j in u for j in mapping])
    assert not (exact & to_u).any()
    to_shared=~exact & ~to_u
    route=torch.tensor(mapping)-3
    kept=sorted(set(s)-u)
    compact={j:i for i,j in enumerate(kept)}
    coarse=torch.tensor([compact.get(j,len(kept)) for j in mapping])
    shared_full=torch.tensor(kept)-3
    unshared=torch.tensor(unknown)-3
    rows=read(DATA/'rows.json')
    all_logits=get_logits(rows[::4])
    records, timings=[],[]
    for n in range(0,len(rows),4):
        r=rows[n]
        p=all_logits[n//4].double()[:,:len(t)].softmax(-1)
        a=scatter(p,route,len(s))
        b=scatter(p,coarse,len(kept)+1)
        previous=torch.load(DATA/f't{n}.pt',weights_only=True)['probs']
        replay_error=(a-previous).abs().max().item()
        assert replay_error < 1e-3, replay_error
        assert torch.allclose(b[:,:-1],a[:,shared_full],atol=1e-12,rtol=0)
        assert torch.allclose(b[:,-1],a[:,unshared].sum(-1),atol=1e-12,rtol=0)
        weights=torch.stack([p[:,k].sum(-1) for k in (exact,to_shared,to_u)],dim=1)
        assert torch.allclose(weights.sum(1),torch.ones(len(p),dtype=torch.float64),atol=1e-12,rtol=0)
        exact_shared = scatter(p*exact,route,len(s))[:,shared_full]
        exact_shared /= exact_shared.sum(-1,keepdim=True)
        all_shared = a[:,shared_full]
        all_shared /= all_shared.sum(-1,keepdim=True)
        tv = .5*(exact_shared-all_shared).abs().sum(-1)
        exact_top = exact_shared.argmax(-1)
        routed_top = all_shared.argmax(-1)
        for k,site in enumerate(r['sites']):
            records.append(dict(id=r['id'],student_index=site[0],exact=float(weights[k,0]),
                                shorter_to_shared=float(weights[k,1]),shorter_to_u=float(weights[k,2]),
                                shared_tv=float(tv[k]),exact_top_id=kept[exact_top[k]],routed_top_id=kept[routed_top[k]],
                                exact_top_text=s[kept[exact_top[k]]].decode(errors='backslashreplace'),
                                routed_top_text=s[kept[routed_top[k]]].decode(errors='backslashreplace')))
        arm_times=[[],[]]
        for i in range(12):
            order=(0,1) if i%2==0 else (1,0)
            for arm in order:
                dest,size=(route,len(s)) if arm==0 else (coarse,len(kept)+1)
                start=time.perf_counter_ns()
                scatter(p,dest,size)
                if i>=2:
                    arm_times[arm].append((time.perf_counter_ns()-start)*1e-6)
        timings.append(dict(id=r['id'],max_probability_replay_error=replay_error,dense_ms=statistics.median(arm_times[0]),
                            merged_ms=statistics.median(arm_times[1])))
        print('accounted',n,flush=True)
    save(HERE/'routes.json',dict(questions=8,positions=records,scatter_timing=timings,
         teacher_content=len(t),dense_events=len(s),merged_events=len(kept)+1))


if __name__ == '__main__':
    main()

import argparse
import time

import torch
from transformers import AutoModelForCausalLM

from design import DATA, HERE, STUDENT, TEACHER, read, routing, sha, surfaces


def model(path):
    return AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32,
                                               attn_implementation='sdpa').eval()


@torch.inference_mode()
def score(side, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    t, s = surfaces()
    route, _ = routing(t, s)
    scatter = torch.tensor(route)
    teacher = side == 't'
    first, last = (0, len(t)) if teacher else (3, max(s)+1)
    assert sha(DATA/'rows.json') == read(HERE/'inventory.json')['design_sha256']
    net = model(TEACHER if teacher else STUDENT)
    start = time.monotonic()
    for n, r in enumerate(read(DATA/'rows.json')):
        sites = [r['n'+side] + pair[0 if side == 's' else 1] - 1 for pair in r['sites']]
        x = torch.tensor([r[side][:max(sites)+1]])
        h = net.model(input_ids=x, use_cache=False).last_hidden_state[0, sites]
        logits = net.lm_head(h).double()
        excluded = 1 - (logits[:,first:last].logsumexp(-1) - logits.logsumexp(-1)).exp()
        probs = logits[:,first:last].softmax(-1)
        if teacher:
            probs = probs.new_zeros((len(sites), max(s)+1)).scatter_add_(1, scatter.expand_as(probs), probs)[:,3:]
        assert torch.allclose(probs.sum(-1),torch.ones_like(excluded),atol=1e-12,rtol=0)
        out = dict(probs=probs.float(), excluded=excluded)
        if not teacher:
            out['h'] = h
        torch.save(out, DATA / f'{side}{n}.pt')
        print(side,n+1,round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('side', choices=('s','t'))
    parser.add_argument('--threads',type=int,default=12)
    args=parser.parse_args()
    score(args.side,args.threads)

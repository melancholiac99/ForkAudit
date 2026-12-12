"""Score frozen behavior probes at equal lengths along historical first updates."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freeze4 import base, digest, folds, load_model, log_probs, objective, panel

METHODS = ("adam", "graft", "momentum")
CHUNK = 1 << 20


def source_loss(model, row, frozen):
    ref, support, signal = (x.cuda() for x in frozen)
    ids = torch.tensor([row["prompt"] + row["answer"]], device="cuda")
    lp, _ = log_probs(model, ids, len(row["answer"]), support)
    return -objective(lp.double() - ref, signal).sum()


def log_sequences(model, probe, streams):
    prefix = probe["prefix"]
    n = len(prefix)
    largest = max(len(ids) for _, ids in streams)
    seqs = [prefix + ids + [0]*(largest-len(ids)) for _,ids in streams]
    t = torch.tensor(seqs, device=model.get_input_embeddings().weight.device)
    # Right padding lies strictly after the selected labels and causal attention cannot see it.
    h = model.model(input_ids=t, use_cache=False).last_hidden_state[:, n-1:n-1+largest]
    y = t[:,n:n+largest]
    lengths = torch.tensor([len(ids) for _,ids in streams],device=t.device)

    def selected_log_probs(hidden, weight, targets):
        logits = F.linear(hidden,weight)
        return logits.gather(-1,targets[...,None]).squeeze(-1)-logits.logsumexp(-1)

    args=(h,model.get_output_embeddings().weight,y)
    token_lp = checkpoint(selected_log_probs,*args,use_reentrant=False) if torch.is_grad_enabled() else selected_log_probs(*args)
    return (token_lp.double() * (torch.arange(largest,device=t.device)[None,:] < lengths[:,None])).sum(1)


def entries(probe):
    return [(name,suffix) for name,seqs in probe["options"].items() for suffix in seqs]


def option_logs(model, probe):
    streams = entries(probe)
    return torch.cat([log_sequences(model,probe,streams[j:j+2]) for j in range(0,len(streams),2)])


def slots(probe, logp):
    return {name:torch.logsumexp(torch.stack([p for (group,_),p in zip(entries(probe),logp,strict=True) if group==name]),0)
            for name in probe["options"]}


def metrics(values):
    if "correct" in values:
        return {"content": values["correct"] - values["incorrect"] + math.log(2)}
    return dict(values, stop=torch.logaddexp(values["eos"],values["submit"]),
                continuation=torch.logaddexp(values["verify"],values["search"]))


def calculate_scale(params):
    sums=torch.zeros((len(params),2),dtype=torch.double,device="cuda")
    for i,(_,p) in enumerate(params):
        for g in p.grad.flatten().split(CHUNK):
            sums[i,0]+=g.double().square().sum()
            sums[i,1]+=(g/(g.abs()+1e-8)).double().square().sum()
    gradient,adam=sums.sum(0).sqrt().tolist()
    graft=torch.where(sums[:,0]>0,(sums[:,1]/sums[:,0]).sqrt(),0.).tolist()
    return 1e-6*adam,1e-6*adam/gradient,graft


@torch.no_grad()
def candidate(method, original, gradient, graft_scale, alpha):
    # Same FP32 kernels and bias-correction ordering as the frozen first4 replay.
    weight = original.clone().mul_(1 - 1e-6*.01)
    moment = torch.zeros_like(gradient).lerp_(gradient, 1-.9)
    if method=="adam":
        denominator=torch.zeros_like(gradient).addcmul_(gradient,gradient,value=1-.999)
        denominator.sqrt_().div_((1-.999)**.5).add_(1e-8)
        return weight.addcdiv_(moment,denominator,value=-1e-6/(1-.9))
    if method=="graft":
        return weight.add_(moment*(graft_scale/(1-.9)),alpha=-1e-6)
    return weight.add_(moment,alpha=-alpha/(1-.9))


def main(fold):
    h,frozen=torch.load(ROOT/"first-frozen.pt",map_location="cpu",weights_only=True)
    probes_file=ROOT/"behavior/probes.json"
    probes=json.loads(probes_file.read_text())
    assert h==digest==probes["panel_sha256"]
    source,held=folds[fold],folds[1-fold]
    assert not set(source)&set(held)
    rows=[r for r in probes["rows"] if r["index"] in held]
    reports=[dict(qid=r["qid"],index=r["index"],family=r["family"],response_tokens=r["response_tokens"],subtype=r.get("subtype")) for r in rows]
    model=load_model(base,"cuda",torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params=list(model.named_parameters())
    assert len(params)==398
    initial=[p.detach().clone() for _,p in params]
    denominator=sum(len(panel[i]["answer"]) for i in source)
    for i in source:
        (source_loss(model,panel[i],frozen[i])/denominator).backward()
    norm=torch.nn.utils.clip_grad_norm_([p for _,p in params],1.,error_if_nonfinite=True).item()
    target,alpha,scales=calculate_scale(params)
    historical=json.loads((ROOT/f"first-fold{fold}.json").read_text())
    assert math.isclose(norm,historical["grad_norm"],rel_tol=2e-5)
    assert math.isclose(target,historical["target"],rel_tol=2e-5)
    gradients=[p.grad.detach().cpu() for _,p in params]
    model.zero_grad(set_to_none=True)
    move={}
    scores={}
    geometry={}
    base_options={}
    def measure(name):
        with torch.no_grad():
            for row,report in zip(rows,reports,strict=True):
                option_logp=option_logs(model,row)
                got=metrics(slots(row,option_logp))
                if name=="base":
                    base_options[id(row)]=option_logp.detach()
                report[name]={k:float(v) for k,v in got.items()}
            scores[name]={i:float(source_loss(model,panel[i],frozen[i])) for i in held}
        print(fold,"scored",name,flush=True)
    measure("base")
    for method in METHODS:
        with torch.no_grad():
            dist2=torch.zeros((),device="cuda",dtype=torch.double)
            for (_,p),orig,source_g,scale in zip(params,initial,gradients,scales,strict=True):
                for w,b,g in zip(p.flatten().split(CHUNK),orig.flatten().split(CHUNK),source_g.flatten().split(CHUNK),strict=True):
                    w.copy_(candidate(method,b,g.cuda(),scale,alpha))
                    dist2+=(w.double()-b.double()).square().sum()
            move[method]=dist2.sqrt().item()
            assert abs(move[method]/target-1)<2e-5
        measure(method)
        for i,item in zip(held,historical["rows"],strict=True):
            assert item["question"]==panel[i]["qid"]
            gain=scores["base"][i]-scores[method][i]
            assert abs((gain-item[method])/item["tokens"])<2e-6
    finite_path = ROOT / f"behavior/finite-fold{fold}.json"
    finite_tmp = finite_path.with_suffix(".tmp")
    finite_tmp.write_text(json.dumps(dict(fold=fold, moves=move, rows=reports,
        probes_sha256=hashlib.sha256(probes_file.read_bytes()).hexdigest()), allow_nan=False) + "\n")
    finite_tmp.replace(finite_path)
    with torch.no_grad():
        for (_,p),orig in zip(params,initial,strict=True):p.copy_(orig)
    for metric in ("stop","continuation","content"):
        applies=[r for r in rows if (r["family"]=="arithmetic") == (metric=="content")]
        counts=Counter(r["qid"] for r in applies)
        if not counts:
            continue
        model.zero_grad(set_to_none=True)
        groups = {"stop": [(("eos","submit"),1)], "continuation": [(("verify","search"),1)],
                  "content": [(("correct",),1), (("incorrect",),-1)]}[metric]
        for r in applies:
            streams=entries(r)
            for labels,sign in groups:
                included=[j for j,(label,_) in enumerate(streams) if label in labels]
                weights=base_options[id(r)][included].softmax(0) * (sign/(len(counts)*counts[r["qid"]]))
                for j,weight in zip(included,weights,strict=True):
                    # Derivative of logsumexp is the probability of each candidate within the group.
                    # Backpropagate each term separately at the same Base snapshot to bound memory.
                    v=log_sequences(model,r,[streams[j]])[0]
                    (v*weight).backward()
        with torch.no_grad():
            accum=torch.zeros(4,device="cuda",dtype=torch.double)
            for (_,p),orig,source_g,scale in zip(params,initial,gradients,scales,strict=True):
                if p.grad is None:continue
                for g,b,train in zip(p.grad.flatten().split(CHUNK),orig.flatten().split(CHUNK),source_g.flatten().split(CHUNK),strict=True):
                    g=g.double()
                    train=train.cuda()
                    accum[0]+=g.square().sum()
                    for j,method in enumerate(METHODS,1):
                        delta=candidate(method,b,train,scale,alpha).double()-b.double()
                        accum[j]+=(g*delta).sum()
            g2,*dots=accum.tolist()
            norm=math.sqrt(g2)
            assert math.isfinite(norm) and norm>0
            geometry[metric]={method:dict(directional=d,cosine=d/(norm*move[method]))
                              for method,d in zip(METHODS,dots,strict=True)}
        print(fold,"gradient",metric,geometry[metric],flush=True)
    final=dict(fold=fold, probes_sha256=hashlib.sha256(probes_file.read_bytes()).hexdigest(),
               source_questions=[panel[i]["qid"] for i in source],radius=target,moves=move,geometry=geometry,rows=reports)
    p=ROOT/f"behavior/fold{fold}.json"
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(final,allow_nan=False,indent=2)+"\n")
    tmp.replace(p)

if __name__=="__main__":
    main(int(sys.argv[1]))

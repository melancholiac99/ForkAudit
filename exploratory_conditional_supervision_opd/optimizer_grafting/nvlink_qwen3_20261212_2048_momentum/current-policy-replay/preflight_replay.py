"""Two-fold complete-A first-update replay on a frozen rollout batch."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

TOP_K = 16
LR = 1e-6
WEIGHT_DECAY = 0.01


def load_model(path, device, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, local_files_only=True, attn_implementation="sdpa"
    ).to(device).eval()
    inp, out = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    if (inp is out) != bool(model.config.tie_word_embeddings):
        raise ValueError("Loaded input embeddings and output head disagree with model tying configuration")
    return model


def log_probs(model, seq, response_length, support=None, bf16=False):
    def select(hidden, weight, ids):
        scores = F.linear(hidden, weight).float()
        if ids is None:
            ids = scores.detach().topk(TOP_K, dim=-1).indices
        return scores.gather(-1, ids) - scores.logsumexp(-1, keepdim=True), ids

    with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
        hidden = model.model(input_ids=seq, use_cache=False).last_hidden_state[0]
        hidden = hidden[-response_length - 1 : -1]
        weight = model.get_output_embeddings().weight
        values, indices = [], []
        for start in range(0, response_length, 64):
            end = start + 64
            args = (hidden[start:end], weight, None if support is None else support[start:end])
            result = checkpoint(select, *args, use_reentrant=False) if torch.is_grad_enabled() else select(*args)
            values.append(result[0])
            indices.append(result[1])
        return torch.cat(values), torch.cat(indices)


def objective(delta, advantage):
    ratio = delta.clamp(-20, 20).exp()
    clipped = torch.minimum(advantage * ratio, advantage * ratio.clamp(0.8, 1.2))
    return torch.where(advantage < 0, torch.maximum(3 * advantage, clipped), clipped)


def restore(params, initial):
    with torch.no_grad():
        for (name, p), original in zip(params, initial, strict=True):
            p.copy_(original)
            p.grad = None


@torch.no_grad()
def graft_update(params):
    records = []
    for name, p in params:
        g = p.grad
        adam_norm = sum((c / (c.abs() + 1e-8)).double().square().sum().item()
                        for c in g.flatten().split(1 << 20)) ** 0.5
        grad_norm = g.norm(dtype=torch.float64).item()
        scale = adam_norm / grad_norm if grad_norm else 0
        graft_norm = sum((v * scale).double().square().sum().item()
                         for v in g.flatten().split(1 << 20)) ** 0.5
        error = abs(graft_norm - adam_norm) / adam_norm if adam_norm else graft_norm
        if error >= 2e-6:
            raise ValueError(f"Adaptive norm mismatch for {name}: {error}")
        p.mul_(1 - LR * WEIGHT_DECAY).add_(g, alpha=-LR * scale)
        records.append(dict(name=name, shape=list(p.shape), adam=adam_norm,
                            graft=graft_norm, relative_error=error))
    return records


def finite_measure(model, holdout, device):
    result = []
    with torch.no_grad():
        for row, seq, support, _, advantages, old in holdout:
            got, _ = log_probs(model, seq, len(row["response_ids"]), support)
            delta = objective((got - old).double(), advantages.double()) - advantages.double()
            result.append(dict(index=row["index"], question=row["question"], gain=float(delta.sum()),
                               tokens=len(row["response_ids"])))
    return result


def summarize(folds, seed=42):
    rng = np.random.default_rng(seed)
    for fold in folds:
        adam = np.asarray([row["adam"] / row["tokens"] for row in fold["rows"]])
        graft = np.asarray([row["graft"] / row["tokens"] for row in fold["rows"]])
        counts = np.asarray([row["tokens"] for row in fold["rows"]])
        difference = graft - adam
        draws = rng.integers(0, len(adam), size=(10_000, len(adam)))
        sampled = (difference[draws] * counts[draws]).sum(1) / counts[draws].sum(1)
        fold.update(adam_gain=float(np.average(adam, weights=counts)),
                    graft_gain=float(np.average(graft, weights=counts)),
                    graft_minus_adam=float(np.average(difference, weights=counts)),
                    paired_ci=np.quantile(sampled, [0.025, 0.975]).tolist())


def run(student_path, teacher_path, capture, output, count, max_prompt, max_response):
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl")
    paths = sorted(capture.glob("rank-*.json"))
    rows = sorted((row for path in paths for row in json.loads(path.read_text())),
                  key=lambda row: row["index"])
    if (count < 2 or count % 2 or len(rows) != count
            or [r["index"] for r in rows] != list(range(count))
            or len({r["question"] for r in rows}) != count
            or [sum(r["fold"] == f for r in rows) for f in (0, 1)] != [count // 2] * 2):
        raise ValueError(f"Expected {count} distinct rollouts in two equal folds")
    for row in rows:
        ids = row["prompt_ids"] + row["response_ids"]
        if len(row["prompt_ids"]) > max_prompt or not 0 < len(row["response_ids"]) <= max_response:
            raise ValueError("Rollout length outside the configured budget")
        if min(ids) < 0:
            raise ValueError("Negative token ID in capture")
    student_tok, teacher_tok = [AutoTokenizer.from_pretrained(p, local_files_only=True)
                                for p in (student_path, teacher_path)]
    if student_tok.get_vocab() != teacher_tok.get_vocab():
        raise ValueError("Complete-A Top-16 replay requires a shared token-ID map")
    model = load_model(student_path, device, torch.float32)
    teacher = load_model(teacher_path, device, torch.bfloat16)
    student_tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    teacher_tied = teacher.get_input_embeddings().weight is teacher.get_output_embeddings().weight
    if model.config.vocab_size != teacher.config.vocab_size:
        raise ValueError("Teacher and student must share the complete normalization vocabulary")
    local = []
    with torch.no_grad():
        for row in rows[rank::world]:
            seq = torch.tensor([row["prompt_ids"] + row["response_ids"]], device=device)
            length = len(row["response_ids"])
            old, support = log_probs(model, seq, length, bf16=True)
            tq, _ = log_probs(teacher, seq, length, support)
            advantage = old.softmax(-1) * (tq - old)
            old_fp32, _ = log_probs(model, seq, length, support)
            local.append((row, seq, support, old, advantage, old_fp32))
    del teacher
    torch.cuda.empty_cache()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = list(model.named_parameters())
    for weight in (model.get_input_embeddings().weight, model.get_output_embeddings().weight):
        if sum(p is weight for _, p in params) != 1:
            raise ValueError("Each distinct input/output weight must be counted once")
    initial = [p.detach().cpu().clone() for _, p in params]
    totals = sum(len(row["response_ids"]) for row in rows)
    folds = []
    for fold in (0, 1):
        restore(params, initial)
        for row, seq, support, old, advantage, _ in local:
            if row["fold"] == fold:
                lp, _ = log_probs(model, seq, len(row["response_ids"]), support, bf16=True)
                (-objective(lp - old, advantage).sum() / totals).backward()
        for _, p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad)
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in params], 1, error_if_nonfinite=True).item()
        held = [t for t in local if t[0]["fold"] != fold]
        gradients = [p.grad.cpu().clone() for _, p in params]
        opt = torch.optim.AdamW([p for _, p in params], lr=LR, weight_decay=WEIGHT_DECAY, foreach=False)
        opt.step()
        del opt
        adam = finite_measure(model, held, device)
        restore(params, initial)
        for (_, p), g in zip(params, gradients, strict=True):
            p.grad = g.to(device)
        del gradients
        block_norms = graft_update(params)
        for _, p in params:
            p.grad = None
        graft = finite_measure(model, held, device)
        combined = [dict(index=a["index"], question=a["question"], tokens=a["tokens"],
                         adam=a["gain"], graft=b["gain"]) for a, b in zip(adam, graft, strict=True)]
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(combined, gathered, dst=0)
        if rank == 0:
            fold_rows = sorted((x for part in gathered for x in part), key=lambda row: row["index"])
            assert len(fold_rows) == count // 2
            folds.append(dict(source_fold=fold, source_grad_norm=norm, rows=fold_rows,
                              per_tensor_norms=block_norms))
            print("Completed fold", fold, flush=True)
    if rank == 0:
        summarize(folds)
        report = dict(student=str(student_path), teacher=str(teacher_path), student_tied=student_tied,
                      teacher_tied=teacher_tied, precision="BF16 source and FP32 finite replay",
                      global_response_tokens=totals, count=count, max_prompt=max_prompt, max_response=max_response,
                      normalization="full-batch valid response tokens",
                      capture_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                      folds=folds)
        temp = output.with_suffix(".partial")
        temp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        temp.replace(output)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("student", "teacher", "capture", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--max-prompt", type=int, default=1024)
    parser.add_argument("--max-response", type=int, default=2048)
    args = parser.parse_args()
    run(args.student, args.teacher, args.capture, args.output, args.count,
        args.max_prompt, args.max_response)

"""Prepare selected supervision on the driver before the native actor update."""
import hashlib
import json
import time
from pathlib import Path

import torch
from residual_objective import estimate, log_remaining, sample_rows


@torch.no_grad()
def apply(batch, original, step, arm, directory):
    start = time.monotonic()
    valid = batch.batch['response_mask'].bool()
    student = batch.batch['student_top_k_log_probs'][valid]
    weights = student.softmax(-1)
    seed = 20261230 + step - 1
    sampled = sample_rows(len(student), seed).to(student.device)
    ids = torch.cat((torch.arange(2, device=student.device).expand(len(student), 2), sampled), 1)
    observed = original[valid].gather(1, ids)
    correction = torch.zeros(len(student), device=student.device)
    fallback = 0
    if arm == 'Residual':
        teacher_anchor = batch.batch['teacher_on_student_log_probs'][valid][:, :2]
        teacher_rest, flag = log_remaining(teacher_anchor, batch.batch['teacher_other_lp'][valid])
        student_rest, _ = log_remaining(student[:, :2], batch.batch['student_other_lp'][valid])
        correction = teacher_rest - student_rest
        fallback = int(flag.sum())
    sparse = estimate(observed[:, :2], observed[:, 2:], sampled, weights, correction, arm == 'Residual')
    result = torch.zeros_like(original)
    result[valid] = sparse
    stats = dict(step=step, seed=seed, positions=len(student), teacher_entries=4*len(student),
                 teacher_fallback=fallback, seconds=time.monotonic()-start,
                 mask_hash=hashlib.sha256(sampled.cpu().numpy().tobytes()).hexdigest())
    with (Path(directory)/'feedback.jsonl').open('a') as log:
        print(json.dumps(stats, allow_nan=False), file=log)
    return result

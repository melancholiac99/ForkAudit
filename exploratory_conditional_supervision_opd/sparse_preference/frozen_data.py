import hashlib
import json

import torch
from runtime_common import HERE, ROOT, VOL, sha
from pathlib import Path

BASE_CAPTURE = Path('/tmp/opd-student-spectrum-ca')
SCORES = VOL / 'conditional-supervision/B/smoke/diagnostic_input.pt'


def digest(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def load(stage):
    if stage == 'base':
        upstream = json.loads((HERE.parent / 'residual_recovery/c_training_sources/inputs.json').read_text())
        assert sha(BASE_CAPTURE/'batch.pt') == upstream['capture']['batch.pt']
        assert sha(SCORES) == upstream['scores']
        b = torch.load(BASE_CAPTURE/'batch.pt', map_location='cpu')
        ids, lp, lq = torch.load(SCORES, map_location='cpu')
        valid = b['response_mask'].bool()
        assert torch.equal(ids, b['student_top_k_ids'][valid])
        for key, raw in [('student_top_k_log_probs', lp), ('teacher_on_student_log_probs', lq)]:
            full = raw.new_zeros(b['student_top_k_ids'].shape)
            full[valid] = raw[:, :16]
            b[key] = full
        b['responses'] = b['input_ids'][:, -valid.shape[1]:]
        b['position_ids'] = (b['attention_mask'].long().cumsum(1) - 1).clamp_min(0)
        # The single-minibatch on-policy actor uses detached current logp as ratio reference.
        b['old_log_probs'] = torch.zeros_like(valid, dtype=torch.float32)
    elif stage == 'A25':
        b = torch.load(ROOT/'capture-A25/batch.pt', map_location='cpu')
    else:
        raise ValueError(stage)
    ref = json.loads((HERE.parent/'mechanism/aggregation/results.json').read_text())[stage]['batch']
    for key in ('input_ids', 'response_mask', 'student_top_k_ids'):
        assert digest(b[key]) == ref[key], key
    if stage == 'A25':
        for key in ('student_top_k_log_probs', 'teacher_on_student_log_probs'):
            assert digest(b[key]) == ref[key], key
    valid = b['response_mask'].bool()
    assert list(valid.shape) == [ref['trajectories'], 2048] and int(valid.sum()) == ref['states']
    return b

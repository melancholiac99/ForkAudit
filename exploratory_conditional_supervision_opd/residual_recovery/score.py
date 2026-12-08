"""Score fixed candidates on exactly the archived holdout prefixes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
VOL = Path('/mnt/data3/ForkAudit/fork-branched-opd')
TMP = Path('/dev/shm/opd-residual-recovery')
MODELS = {'Base': VOL/'selfrl-opd/student', 'Teacher': VOL/'selfrl-opd/teacher',
          'A': TMP/'A', 'C': TMP/'C', 'G': VOL/'conditional-mechanism/G/formal/export50',
          'F': VOL.parent/'functional-only-export50', 'R': VOL/'a-minus-beta/export50',
          'M': VOL/'mu-only/export50'}
PROBE_SHA = '727d39ec99567a28fd58d2b75184de970beccdad657b3786ef68f3db9d3ff83a'


@torch.inference_mode()
def score(arm):
    path = VOL/'conditional-feedback/diagnostic.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PROBE_SHA
    rows = torch.load(path, map_location='cpu')
    assert len(rows) == len({r['qid'] for r in rows}) == 32
    assert all(len(r['answer']) == 64 for r in rows)
    candidates = None if arm == 'Base' else np.load(HERE/'Base.npz')['ids']
    arrays = {}
    for dtype, tag in [(torch.bfloat16, 'bf16'), (torch.float32, 'fp32')]:
        model = AutoModelForCausalLM.from_pretrained(MODELS[arm], dtype=dtype, attn_implementation='sdpa').eval().cuda()
        gathered, normalizers, selected = [], [], []
        for index, row in enumerate(rows):
            seq = torch.tensor([row['prompt'] + row['answer'].tolist()], device='cuda')
            z = model(seq, use_cache=False, logits_to_keep=65).logits[0, :-1].float()
            assert z.shape[0] == 64
            ids = z.topk(16).indices if candidates is None else torch.as_tensor(candidates[index], device='cuda').long()
            selected.append(ids.cpu().numpy().astype(np.int32))
            gathered.append(z.gather(-1, ids).cpu().numpy())
            normalizers.append(z.logsumexp(-1).cpu().numpy())
        if candidates is None:
            candidates = np.stack(selected)
        arrays[tag] = np.stack(gathered)
        arrays[tag + '_logZ'] = np.stack(normalizers)
        assert all(np.isfinite(v).all() for v in arrays.values())
        del model
        torch.cuda.empty_cache()
    arrays['ids'] = candidates
    arrays['qid'] = np.asarray([str(r['qid']) for r in rows])
    temporary = HERE / f'{arm}.partial.npz'
    np.savez_compressed(temporary, **arrays)
    temporary.replace(HERE / f'{arm}.npz')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arms', nargs='+', choices=MODELS)
    for arm in parser.parse_args().arms:
        score(arm)

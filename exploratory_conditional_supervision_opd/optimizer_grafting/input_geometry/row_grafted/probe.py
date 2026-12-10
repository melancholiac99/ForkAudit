"""Apply one head update from other response positions of each original trajectory."""
import hashlib
import json
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from budgets import HERE, ROOT, row_direction

EXP = HERE.parents[2]
sys.path.insert(0, str(EXP))
from objective import basis_rows, moments, reconstruct, uniform_head

from pathlib import Path
SOURCE = Path('/mnt/data4/ForkAudit/sparse-preference-v1/frozen/base')
BASE = Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd/student')
TARGETS = EXP/'residual_recovery/c_training_sources'
FEATURES = ROOT.parents[1]/'input-geometry/1/features.pt'
ARMS = ('graft', 'full', 'row')


def match(lp, prob, shift, target):
    d = shift.double()
    d -= (prob*d).sum(1, keepdim=True)
    scale = (2*target/(prob*d.square()).sum(1).mean()).sqrt()
    for _ in range(20):
        z = lp+scale*d
        kl = z.logsumexp(1).mean()
        if abs(float(kl)-target) < 1e-10:
            return float(scale), float(kl)
        scale -= (kl-target)/(z.softmax(1)*d).sum(1).mean()
    raise RuntimeError('KL failed to converge')


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    original = json.loads((TARGETS/'inputs.json').read_text())
    for file, expected in [('batch.pt', original['capture']['batch.pt']), ('diagnostic_input.pt', original['scores'])]:
        assert hashlib.sha256((SOURCE/file).read_bytes()).hexdigest() == expected
    batch = torch.load(SOURCE/'batch.pt', map_location='cpu')
    ids, lp, lq = torch.load(SOURCE/'diagnostic_input.pt', map_location='cpu')
    targets = np.load(TARGETS/'targets.npz')['targets']
    targets = targets[targets[:,4] == 1]
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation='sdpa').eval().cuda()
    weight = model.lm_head.weight
    table = torch.load('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt', map_location='cuda')
    feature = torch.load(FEATURES, map_location='cpu')
    panel = json.loads((HERE.parents[1]/'gen2_preflight/fresh-panel.json').read_text())
    assert [r['qid'] for r in panel] == feature['qids']
    held = {tuple(r['prompt']) for r in panel}
    cal = feature['student'][4096::8].cuda()
    logcal = (cal@weight.T).double().log_softmax(1)
    prob = logcal.exp()
    inv = torch.load(ROOT/'geometry_states/1.pt', map_location='cpu')['inverse'].to(weight)
    target = json.loads((ROOT/'geometry.jsonl').read_text().splitlines()[0])['target_kl']
    rec = []
    offset = 0
    for q, mask in enumerate(batch['response_mask'].bool()):
        n = int(mask.sum())
        ix, p, teacher = (x[offset:offset+n].cuda() for x in (ids, lp, lq))
        offset += n
        tt = targets[targets[:,0] == q]
        if not len(tt):
            continue
        seq = batch['input_ids'][q][batch['attention_mask'][q].bool()].long()
        assert tuple(seq[:-n].tolist()) not in held
        assert torch.equal(ix.cpu(),batch['student_top_k_ids'][q][mask])
        h = model.model(seq[:-1].cuda()[None],use_cache=False).last_hidden_state[0,-n:]
        times, win, lose = torch.tensor(tt[:,1:4], device='cuda', dtype=torch.long).T
        donor = torch.ones(n, device='cuda', dtype=torch.bool)
        donor[times] = False
        basis = basis_rows(table, ix, 8)
        fit, residual, _ = reconstruct(uniform_head(p.double().log_softmax(1)), basis, moments(basis, teacher.double().log_softmax(1)))
        assert residual.max() < 1e-7
        adv = p[:,:16].double().softmax(1)*(fit[:,:16]-p[:,:16])
        local = adv-p[:,:16].double().exp()*adv.sum(1,keepdim=True)
        def local_value(token):
            sel = ix[times] == token[:,None]
            assert torch.all(sel.sum(1)==1)
            return local[times][sel]
        error = float((local_value(win)-local_value(lose)-torch.tensor(tt[:,6],device='cuda')).abs().max())
        assert error < 2e-5, error
        moment = torch.zeros_like(weight)
        for positions in donor.nonzero().flatten().split(128):
            x, a = h[positions], adv[positions].float()
            dz = (x@weight.T).softmax(1)*(-a.sum(1,keepdim=True))
            dz.scatter_add_(1, ix[positions], a)
            moment.addmm_(dz.T, x, alpha=1/int(donor.sum()))
        full = moment @ inv
        row = row_direction(moment, full)
        record = dict(q=q, donors=int(donor.sum()), positions=int((~donor).sum()), local_error=error,
                      pairs=tt[:,1:4].astype(int).tolist(), arms={})
        for name, u in zip(ARMS,(moment,full,row)):
            scale, actual = match(logcal, prob, cal@u.T, target)
            margin = ((u[win]-u[lose])*h[times]).sum(1)*scale
            record['arms'][name] = dict(scale=scale, kl=actual, margin=margin.tolist())
        rec.append(record)
        print(q,len(tt),flush=True)
    assert offset == len(ids) and sum(len(r['pairs']) for r in rec)==665 and len(rec)==63
    (HERE/'probe.json').write_text(json.dumps(dict(target_kl=target, records=rec), separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()

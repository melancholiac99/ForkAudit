"""First-order leave-one-question-out transfer along the frozen Phi output head."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import design
from transformers import AutoTokenizer


def normalize(x):
    return x / x.sum(dim=-1, keepdim=True)


def event_targets(target, direct, p, shared, buckets):
    # Probability outside the intervention keeps its original supervision.
    fixed = target.clone()
    fixed[:, shared] = direct[:, shared]
    delta = target[:, shared] - direct[:, shared]
    assert delta.min() > -3e-6
    extra = delta.clamp_min(0.)
    classes = buckets[shared].expand_as(extra)
    sums = torch.zeros((len(p), int(classes.max())+1), dtype=p.dtype)
    extra_by_group = sums.scatter_add(1, classes, extra)
    p_by_group = sums.scatter_add(1, classes, p[:, shared])
    # This is the exact first derivative of -B log(P_G) at the current p.
    shares = p[:, shared] / p_by_group.gather(1, classes)
    fixed[:, shared] += shares * extra_by_group.gather(1, classes)
    assert torch.allclose(fixed.sum(1), target.sum(1), atol=3e-6, rtol=0)
    return fixed


def direct_pairs(rows, p, direct, surfaces):
    teacher_surfaces, _ = design.surfaces()
    teacher_id = {v:k for k,v in teacher_surfaces.items()}
    pt, qt = [AutoTokenizer.from_pretrained(folder,local_files_only=True)
              for folder in (design.STUDENT,design.TEACHER)]
    pairs = {}
    index = 0
    for row in rows[::4]:
        for j,k in row['sites']:
            sp = row['s'][:row['ns']+j]
            tp = row['t'][:row['nt']+k]
            render = lambda tok, ids: tok.decode(ids, skip_special_tokens=False,clean_up_tokenization_spaces=False)
            sh, th = render(pt,sp), render(qt,tp)
            valid = []
            for compact in p[index].topk(16).indices.tolist():
                sid = compact+3
                raw = surfaces[sid]
                if not direct[index,compact] > 0 or raw not in teacher_id:
                    continue
                try:
                    text = raw.decode()
                except UnicodeDecodeError:
                    continue
                if pt.encode(sh+text,add_special_tokens=False) != sp+[sid]:
                    continue
                if qt.encode(th+text,add_special_tokens=False) != tp+[teacher_id[raw]]:
                    continue
                a = next((x for x,b in valid if b[0]==raw[0] and not b.startswith(raw)
                          and not raw.startswith(b)), None)
                if a is not None:
                    pairs[index] = (a, compact)
                    break
                valid.append((compact, raw))
            index += 1
    return pairs


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    cache = torch.load(sys.argv[1], weights_only=True)
    cache = {(r['id'], r['index']): r for r in cache}
    rows = design.read(design.DATA / 'rows.json')
    teacher_bytes, targets, probs, states, folds = [], {'BPM': [], 'Mass': []}, [], [], []
    direct_rows = []
    for i in range(0, len(rows), 4):
        row = rows[i]
        frozen = torch.load(design.DATA / f's{i}.pt', weights_only=True)
        states.append(frozen['h'])
        probs.append(frozen['probs'])
        for j, _ in row['sites']:
            v = cache[row['id'], j]
            folds.append(i)
            teacher_bytes.append(v['byte_target'])
            direct_rows.append(v['direct'])
            for arm in targets:
                targets[arm].append(v[arm])
    h = torch.cat(states).double()
    p = normalize(torch.cat(probs).double())
    gram = h @ h.T
    q = normalize(torch.stack(teacher_bytes))
    _, surfaces = design.surfaces()
    buckets = torch.tensor([surfaces[i][0] for i in range(3, 32000)])
    pbytes = torch.zeros_like(q).scatter_add_(1, buckets.expand_as(p), p)
    assert pbytes.min() > 0 and q.min() > 0
    first, second = q.topk(2, dim=1).indices.T
    odds = lambda x: (x.gather(1,first[:,None])/x.gather(1,second[:,None])).log().flatten()
    teacher_margin = odds(q)
    gap = teacher_margin - odds(pbytes)
    reports = []
    direct = torch.stack(direct_rows)
    target_rows = {arm:torch.stack(data).double() for arm,data in targets.items()}
    shared = direct.gt(0).any(0)
    pairs = direct_pairs(rows, p, direct, surfaces)
    target_rows['shared_event'] = event_targets(target_rows['BPM'],direct,p,shared,torch.zeros_like(buckets))
    target_rows['byte_events'] = event_targets(target_rows['BPM'],direct,p,shared,buckets)
    reference = normalize(target_rows['BPM']) - p
    reference_head = ((reference @ reference.T) * gram).sum().sqrt()
    distortions = {}
    # Directional interpolation is fitted on the seven training questions in each fold.
    matched = {}
    dot_heads = lambda x,y,k: float(((x @ y.T)*k).sum())
    for fold in sorted(set(folds)):
        train = torch.tensor(folds) != fold
        k = gram[train][:, train]
        ref = reference[train]
        diff = (normalize(target_rows['Mass'])-p-reference)[train]
        coarse = (normalize(target_rows['byte_events'])-p)[train]
        ref_sq = dot_heads(ref,ref,k)
        cross = dot_heads(ref,diff,k)
        diff_sq = dot_heads(diff,diff,k)
        desired = dot_heads(ref,coarse,k)/(ref_sq*dot_heads(coarse,coarse,k))**.5
        def cosine(lam):
            return (ref_sq+lam*cross)/(ref_sq*(ref_sq+2*lam*cross+lam**2*diff_sq))**.5
        assert cosine(1)-1e-9 <= desired <= 1+1e-9
        lo,hi=0.,1.
        for _ in range(45):
            mid=(lo+hi)/2
            if cosine(mid)>desired:
                lo=mid
            else:
                hi=mid
        matched[fold]=(lo+hi)/2
        assert abs(cosine(matched[fold])-desired)<1e-9
    target_rows['matched_blend'] = target_rows['BPM']
    for arm, row_targets in target_rows.items():
        direction = normalize(row_targets) - p
        delta = direction - reference
        distortions[arm] = dict(
            relative_local=float(delta.norm()/reference.norm()),
            relative_aggregated_head=float((((delta @ delta.T)*gram).sum().clamp_min(0).sqrt())/reference_head),
        )
        inner = direction @ direction.T
        for fold in sorted(set(folds)):
            held = torch.tensor(folds) == fold
            train = ~held
            # Head ascent step proportional to sum(delta_i outer h_i); normalize before evaluating.
            if arm == 'matched_blend':
                lam = matched[fold]
                direction = reference + lam*(normalize(target_rows['Mass'])-p-reference)
                inner = direction @ direction.T
            norm = (inner[train][:, train] * gram[train][:, train]).sum().sqrt()
            dz = (gram[held][:, train] @ direction[train]) / norm
            held_p = p[held]
            dp = held_p * (dz - (held_p*dz).sum(1, keepdim=True))
            db = torch.zeros_like(q[held]).scatter_add_(1, buckets.expand_as(dp), dp)
            db_log = db / pbytes[held]
            ce_gain = (q[held] * db_log).sum(1)
            da = db_log.gather(1, first[held,None]).flatten()
            db_second = db_log.gather(1, second[held,None]).flatten()
            mask = (gap[held] != 0) & (teacher_margin[held] > 0)
            margin_gain = (gap[held].sign() * (da - db_second))[mask]
            # Check a central difference of held-out first-byte cross entropy.
            epsilon = 1e-4
            shifted = [normalize(held_p * (sign * epsilon * dz).exp()) for sign in (1,-1)]
            bplus,bminus = [torch.zeros_like(db).scatter_add_(1,buckets.expand_as(dp),v) for v in shifted]
            diff = (q[held] * (bplus.log()-bminus.log())).sum(1)/(2*epsilon)
            assert torch.allclose(diff, ce_gain, atol=1e-6, rtol=1e-5)
            same_byte_gain, near_gain = [], []
            for local, site in enumerate(held.nonzero().flatten().tolist()):
                if site not in pairs:
                    continue
                a,b = pairs[site]
                base_margin = (p[site,a]/p[site,b]).log()
                residual = (direct[site,a]/direct[site,b]).log() - base_margin
                if residual == 0:
                    continue
                value = float(residual.sign() * (dz[local,a] - dz[local,b]))
                same_byte_gain.append(value)
                if base_margin.abs() <= 2.302585092994046:
                    near_gain.append(value)
            reports.append(dict(blend_weight=matched[fold] if arm=='matched_blend' else None, same_byte_gains=same_byte_gain, near_same_byte_gains=near_gain,
                                arm=arm, held=rows[fold]['id'], train_sites=int(train.sum()),
                                held_sites=int(held.sum()), ce_gain_per_unit_head=float(ce_gain.mean()),
                                margin_sites=int(mask.sum()), margin_gain_per_unit_head=float(margin_gain.mean()),
                                margin_towards=int((margin_gain>0).sum())))
    design.save(HERE / 'head.json', reports)
    distortions.pop('matched_blend')  # The interpolation weight is fold-specific.
    design.save(HERE / 'distortions.json', distortions)


if __name__ == '__main__':
    main()

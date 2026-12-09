"""Off-policy GLM teacher audit on archived math text retokenized by Qwen3.5."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import design, eval_msg


def load_bytes(folder):
    spec = design.read(folder / 'tokenizer.json')
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inverse = {ch: i for i, ch in bytes_to_unicode().items()}
    vocab = spec['model']['vocab']
    surfaces = {i: bytes(inverse[ch] for ch in txt) for txt, i in vocab.items()}
    assert len(surfaces) == len(set(surfaces.values()))
    return Tokenizer.from_file(str(folder / 'tokenizer.json')), surfaces


def strict_sites(student, teacher, pbytes, qbytes):
    by_span = design.positions(teacher, qbytes)
    candidates = [(start, j, by_span[start, end]) for (start, end), j in design.positions(student, pbytes).items()
                  if (start, end) in by_span and pbytes[student[j]].strip(b' \t')]
    count = min(24, len(candidates))
    return [candidates[round(k * (len(candidates)-1)/(count-1))] for k in range(count)] if count > 1 else candidates


def first_tokens(history, token, suffixes, student_prefix, teacher_prefix, pt, qt):
    alternatives = []
    for tail in suffixes:
        text = history + token + tail
        teacher = qt.encode(text, add_special_tokens=False).ids
        if teacher[:len(teacher_prefix)] != teacher_prefix:
            continue
        student = pt.encode(text, add_special_tokens=False).ids
        cut = len(student_prefix)
        if student[:cut] == student_prefix and len(student) > cut:
            alternatives.append(student[cut])
    return alternatives


def witnesses(corpus, qt, qbytes):
    result = defaultdict(list)
    for name, text in corpus.items():
        ids = qt.encode(text, add_special_tokens=False).ids
        assert b''.join(qbytes[i] for i in ids) == text.encode()
        for (_, end), i in design.positions(ids, qbytes).items():
            try:
                tail = text.encode()[end:].decode()[:16]
            except UnicodeDecodeError:
                continue
            key = (name, tail)
            if tail and key not in result[ids[i]]:
                result[ids[i]].append(key)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, default=Path('/mnt/data5/ForkAudit/mass-audit'))
    parser.add_argument('--paths-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(8)
    tdir = args.assets / 'GLM-Z1-9B-0414'
    sdir = args.assets / 'Qwen3.5-2B'
    pt, pb = load_bytes(sdir)
    qt, qb = load_bytes(tdir)
    canonical = {b:i for i,b in pb.items()}
    route = []
    for i in range(len(qb)):
        b = qb[i]
        while b not in canonical:
            b = b[:-1]
        route.append(canonical[b])
    exact = torch.tensor([qb[i] == pb[s] for i,s in enumerate(route)])
    shared = set(qb.values()) & set(pb.values())
    extra = torch.tensor([not exact[i] and pb[s] in shared for i,s in enumerate(route)])
    # Qwen3.5 pretokenizes each digit separately. No BPE merge can cross this boundary.
    import re
    splitter = design.read(sdir/'tokenizer.json')['pre_tokenizer']['pretokenizers'][0]
    assert r'|\p{N}|' in splitter['pattern']['Regex'] and splitter['behavior'] == 'Isolated'
    digits = torch.tensor([bool(re.fullmatch(rb'[0-9]{2,}', qb[i])) for i in range(len(qb))]) & extra
    assert all(pb[route[i]] == qb[i][:1] for i in digits.nonzero().flatten().tolist())
    student_other = ~exact & ~extra
    dest = torch.tensor(route)
    first_byte = torch.tensor([pb[i][0] for i in range(len(pb))])
    _, old_bytes = design.surfaces()
    rows = design.read(design.DATA / 'rows.json')
    corpus = {r['id']: b''.join(old_bytes[i] for i in r['s'][r['ns']:]).decode() for r in rows}
    prompts = {r['unique_id']:r for r in map(json.loads, design.MATH.read_text().splitlines())}
    tails = witnesses(corpus, qt, qb)
    # Use the pinned GLM chat template; encode the response separately at the assistant control boundary.
    chat = PreTrainedTokenizerFast(tokenizer_object=qt, chat_template=design.read(tdir/'tokenizer_config.json')['chat_template'])
    panel = []
    for row in rows[::4]:
        name = row['id']
        txt = corpus[name]
        ps = pt.encode(txt, add_special_tokens=False).ids
        ts = qt.encode(txt, add_special_tokens=False).ids
        assert b''.join(pb[i] for i in ps) == b''.join(qb[i] for i in ts) == txt.encode()
        prefix = chat.apply_chat_template(eval_msg(prompts[name]), tokenize=True, add_generation_prompt=True)
        assert qt.decode(prefix+ts, skip_special_tokens=False) == qt.decode(prefix,skip_special_tokens=False)+txt
        panel.append((name, ps, ts, prefix, strict_sites(ps,ts,pb,qb)))
    if args.paths_only:
        realized = []
        for name, ps, ts, prefix, sites in panel:
            s_spans = {a:j for (a,_),j in design.positions(ps,pb).items()}
            for (offset,end), k in design.positions(ts,qb).items():
                tid = ts[k]
                if offset not in s_spans or not extra[tid]:
                    continue
                j = s_spans[offset]
                try:
                    history = corpus[name].encode()[:offset].decode()
                    token = qb[tid].decode()
                except UnicodeDecodeError:
                    continue
                suffixes = list(dict.fromkeys(tail for src,tail in tails[tid] if src != name))[:4]
                seen = first_tokens(history, token, suffixes, ps[:j], ts[:k+1], pt, qt)
                realized.append(dict(id=name, byte_offset=offset, token=token, bpm_id=route[tid],
                                     realized_first=ps[j], witnesses=len(seen), first_ids=sorted(set(seen))))
        design.save(HERE/'new_pair_paths.json',realized)
        return
    print('strict sites',sum(len(e[-1]) for e in panel),flush=True)
    model = AutoModelForCausalLM.from_pretrained(tdir, dtype=torch.bfloat16, local_files_only=True).eval()
    details = []
    valid = len(qt.get_vocab(with_added_tokens=True))
    assert sorted(qt.get_vocab().values()) == list(range(valid))
    for name, ps, ts, prefix, sites in panel:
        hidden = model.model(torch.tensor([prefix+ts]),use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[0, [len(prefix)+k-1 for _,_,k in sites]]).float()
        probs = logits[:, :valid].double().softmax(-1)
        for (offset,j,k), q in zip(sites, probs):
            content = q[:len(qb)]
            bmass = float(content[extra].sum())
            rec = dict(id=name, byte_offset=offset, student_index=j, teacher_index=k,
                       A=float(content[exact].sum()), B=bmass, fixed_digit_B=float(content[digits].sum()), nonshared=float(content[student_other].sum()),
                       special=float(q[len(qb):].sum()), inspected=0., stable_route_agree=0.,
                       stable_route_disagree=0., multi_path=0., distinct_sources=0)
            leader = int(content.masked_fill(~extra,-1.).argmax())
            rec['leading_extra'] = dict(teacher_id=leader, teacher_bytes_hex=qb[leader].hex(),
                                        student_id=route[leader], student_bytes_hex=pb[route[leader]].hex(),
                                        mass=float(content[leader]))
            assert abs(sum(rec[x] for x in ['A','B','nonshared','special'])-1) < 1e-10
            # Signed change in the raw target on shared candidates. Common complement cancels.
            raw_change = torch.zeros(len(pb), dtype=torch.float64)
            raw_change.scatter_add_(0, dest[extra], content[extra])
            raw_change.scatter_add_(0, dest[exact], -bmass * (content[exact] / rec['A']))
            by_byte = torch.zeros(256, dtype=torch.float64).scatter_add_(0, first_byte, raw_change)
            rec['target_tv'] = .5 * float(raw_change.abs().sum())
            rec['byte_tv'] = .5 * float(by_byte.abs().sum())
            try:
                history = corpus[name].encode()[:offset].decode()
            except UnicodeDecodeError:
                details.append(rec)
                continue
            # Other archived problems supply actual suffixes for the same teacher token.
            # Skip suffixes which change previously committed student tokens.
            for tid in torch.where(extra,content,-1.).topk(32).indices.tolist():
                mass = float(content[tid])
                suffixes = list(dict.fromkeys(tail for src,tail in tails[tid] if src != name))[:4]
                if len(suffixes) < 2:
                    continue
                try:
                    token = qb[tid].decode()
                except UnicodeDecodeError:
                    continue
                firsts = first_tokens(history, token, suffixes, ps[:j], ts[:k]+[tid], pt, qt)
                if len(firsts)<2:
                    continue
                rec['distinct_sources'] += 1
                rec['inspected'] += mass
                choices = set(firsts)
                if len(choices)>1:
                    rec['multi_path'] += mass
                elif route[tid] in choices:
                    rec['stable_route_agree'] += mass
                else:
                    rec['stable_route_disagree'] += mass
            details.append(rec)
        print(name, len(details),flush=True)
    design.save(HERE/'new_pair.json',details)


if __name__ == '__main__':
    main()

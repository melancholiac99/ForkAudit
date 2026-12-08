import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path('/mnt/data4/ForkAudit/bpm-candidates')
PILOT = Path('/mnt/data4/ForkAudit/cross-vocab-pilot')
TEACHER = Path('/mnt/data3/ForkAudit/models/Qwen3-8B')
STUDENT = PILOT / 'Phi-3.5-mini-instruct'
ARCHIVE = PILOT / 'Phi/generation.json'
MATH = Path('/mnt/data2/ForkAudit/math-opsd/math500/test.jsonl')


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def surfaces():
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extras = sorted(set(range(256)) - set(alphabet))
    inverse = {chr(b): b for b in alphabet}
    inverse.update({chr(256 + i): b for i, b in enumerate(extras)})
    tv = read(TEACHER / 'tokenizer.json')['model']['vocab']
    sv = read(STUDENT / 'tokenizer.json')['model']['vocab']
    teacher = {i: bytes(inverse[ch] for ch in s) for s, i in tv.items()}
    student = {}
    for s, i in sv.items():
        if i < 3:
            continue
        student[i] = bytes.fromhex(s[3:5]) if re.fullmatch(r'<0x[0-9A-F]{2}>', s) else s.replace('▁', ' ').encode()
    return teacher, student


def routing(teacher, student):
    # Fallback IDs precede ordinary spellings in Phi. Last ID prefers the spelling.
    canonical = {student[i]: i for i in sorted(student)}
    route = []
    for i in range(len(teacher)):
        b = teacher[i]
        while b and b not in canonical:
            b = b[:-1]
        assert b
        route.append(canonical[b])
    shared = set(teacher.values())
    unknown = [i for i in student if student[i] not in shared]
    return route, unknown


def positions(ids, vocab):
    cursor = 0
    out = {}
    for j, i in enumerate(ids):
        end = cursor + len(vocab[i])
        out[(cursor, end)] = j
        cursor = end
    return out


def main():
    from transformers import AutoTokenizer

    DATA.mkdir(parents=True, exist_ok=True)
    t, s = surfaces()
    route, u = routing(t, s)
    qt, pt = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in (TEACHER, STUDENT)]
    math = {r['unique_id']: r for r in map(json.loads, MATH.read_text().splitlines())}
    rows = []
    for r in read(ARCHIVE):
        msg = [{'role': 'user', 'content': math[r['id']]['problem'] + '\n\n' + r'Please reason step by step, and put your final answer within \boxed{}.'}]
        sp = pt.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
        tp = qt.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        ids = []
        for i in r['ids'][:128]:
            if i not in s:
                break
            ids.append(i)
        while ids:
            try:
                content = b''.join(s[i] for i in ids).decode()
                break
            except UnicodeDecodeError:
                ids.pop()
        assert ids and pt.decode(sp + ids, clean_up_tokenization_spaces=False) == pt.decode(sp, clean_up_tokenization_spaces=False) + content
        ti = qt.encode(content, add_special_tokens=False)
        assert b''.join(t[i] for i in ti) == content.encode()
        assert qt.decode(tp+ti, clean_up_tokenization_spaces=False) == qt.decode(tp, clean_up_tokenization_spaces=False) + content
        ts = positions(ti, t)
        common = [(j, ts[span]) for span, j in positions(ids, s).items() if span in ts]
        eligible = [(a, b) for a, b in common if s[ids[a]].strip(b' \t')]
        n = min(24, len(eligible))
        assert n >= 4
        chosen = [eligible[round(k*(len(eligible)-1)/(n-1))] for k in range(n)]
        rows.append(dict(id=r['id'], s=sp+ids, t=tp+ti, ns=len(sp), nt=len(tp), strict=len(common),
                         eligible=len(eligible), sites=chosen))
    save(DATA/'rows.json', rows)
    save(HERE/'inventory.json', dict(questions=len(rows), response_tokens=sum(len(r['s'])-r['ns'] for r in rows),
         strict=sum(r['strict'] for r in rows), eligible=sum(r['eligible'] for r in rows), sites=sum(len(r['sites']) for r in rows),
         student_content=len(s), teacher_content=len(t), student_duplicate_bytes=len(s)-len(set(s.values())),
         nonshared=len(u), nonshared_receiving_teacher=len(set(u)&set(route)), archive_sha256=sha(ARCHIVE),
         questions_sha256=sha(MATH), design_sha256=sha(DATA/'rows.json'),
         teacher_tokenizer=sha(TEACHER/'tokenizer.json'), student_tokenizer=sha(STUDENT/'tokenizer.json')))
    print((HERE/'inventory.json').read_text())


if __name__ == '__main__':
    main()

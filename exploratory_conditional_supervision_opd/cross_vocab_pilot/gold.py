"""Immutable teacher-independent gold targets; group labels use only the two tokenizers."""
from collections import Counter
from alignment import SpanCodec
from segments import common_segments, matched_pairs
from common import HERE, STORE, STUDENT, TEACHER, MATH, digest, math_rows, question, save, tokenizer, tokens


def main():
    s, t = tokenizer(STUDENT), tokenizer(TEACHER)
    assert s.get_vocab() != t.get_vocab()
    codec = SpanCodec(t)
    rows = []
    for r in math_rows():
        msg = question(r['problem'])
        ids = s.encode(r['solution'], add_special_tokens=False)[:128]
        text,_,spans = common_segments(s,codec,ids)
        pairs = matched_pairs(spans)
        rows.append(dict(id=r['unique_id'], prompt=tokens(s,msg), ids=ids, spans=spans, pairs=pairs))
    save(STORE/'gold_segments.json',rows)
    save(HERE/'gold_manifest.json',dict(source_sha256=digest(MATH),selection='SHA256(cv1:+unique_id)',
        gold_sha256=digest(STORE/'gold_segments.json'), groups=dict(Counter(u['kind'] for r in rows for u in r['spans'])),
        pairs=sum(len(r['pairs']) for r in rows), paired_questions=sum(bool(r['pairs']) for r in rows),
        ids=[r['id'] for r in rows]))
    print('gold masks ready',flush=True)


if __name__ == '__main__':
    main()

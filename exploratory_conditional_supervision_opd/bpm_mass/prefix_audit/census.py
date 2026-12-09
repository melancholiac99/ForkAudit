"""Describe the complete paired failure cohorts; no extra model fitting or panel selection."""
from collections import Counter
from panel import ARMS, HERE, ROOT, design, first_repeat, last_box, lcp, save


def main():
    _,surfaces=design.surfaces()
    base=design.read(ROOT/'engine/Base-eval.out.json')['rows']
    stats={}
    for arm in ARMS:
        rows=design.read(ROOT/arm/'evaluation.json')['rows']
        cases=[]
        for b,r in zip(base,rows,strict=True):
            assert b['id']==r['id']
            if b['reason']!='stop' or r['reason']!='length':continue
            ids=r['ids']; rep=first_repeat(ids)
            last=last_box(ids,surfaces)
            cases.append(dict(id=r['id'],base_length=len(b['ids']),base_box=last_box(b['ids'][:-1],surfaces),
                              lcp=lcp(b['ids'],ids),repeat_start=rep[0] if rep else None,
                              boxed_before_repeat=last_box(ids[:rep[0]],surfaces) is not None if rep else None,
                              last_box=last))
        stats[arm]=cases
        print(arm,len(cases),'boxed',sum(c['last_box'] is not None for c in cases),'repeat',
              Counter(c['boxed_before_repeat'] for c in cases))
    save(HERE/'census.json',stats)


if __name__=='__main__':
    main()

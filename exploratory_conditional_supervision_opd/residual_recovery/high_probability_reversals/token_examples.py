"""Post-hoc descriptive check of digit pairs and typical agreements/disagreements."""
import csv
import json

from transformers import AutoTokenizer
from forward import HERE, MODELS, trajectories


def run():
    tok=AutoTokenizer.from_pretrained(MODELS['Base'])
    with (HERE/'matches_5pct.csv').open() as f:
        rows=list(csv.DictReader(f))
    records=list(zip(rows[::2],rows[1::2]))
    words={int(r[k]):tok.decode([int(r[k])]) for r in rows for k in ('lo','hi')}
    def is_digit(r):
        return all(words[int(r[k])].strip() in list('0123456789') for k in ('lo','hi'))
    digits=[(p,n) for p,n in records if is_digit(p)]
    detail={'digit_pairs':len(digits),'digit_identities':len({(p['lo'],p['hi']) for p,n in digits}),
            'strict_on_digits':{arm:sum(float(p[f'{arm}_shift'])>0 and float(n[f'{arm}_shift'])<0 for p,n in digits)
                                  for arm in ('A','F','M')},'examples':{}}
    trajectories_by_id={(q,src):p+a for q,_,src,p,a,_ in trajectories()}
    prompt_lengths={q:len(p) for q,_,_,p,_,_ in trajectories()}
    for direction in (True,False):
        pool=[(p,n) for p,n in digits if (float(p['F_shift'])>0 and float(n['F_shift'])<0)==direction]
        if not pool:
            continue
        pool.sort(key=lambda pair:float(pair[0]['teacher_gap'])-float(pair[1]['teacher_gap']))
        chosen=pool[len(pool)//2]
        example=[]
        for r in chosen:
            q=r['qid']
            ids=trajectories_by_id[(q,int(r['archive']))]
            end=prompt_lengths[q]+int(r['depth'])
            example.append(dict(**r,lo_text=words[int(r['lo'])],hi_text=words[int(r['hi'])],
                                prefix_end=tok.decode(ids[max(0,end-30):end])))
        detail['examples']['both_correct' if direction else 'not_both_correct']=example
    (HERE/'token_examples.json').write_text(json.dumps(detail,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run()

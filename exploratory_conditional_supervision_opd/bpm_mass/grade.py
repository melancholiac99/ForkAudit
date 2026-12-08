import argparse
import os
import sys

from transformers import AutoTokenizer

from common import HERE,ROOT,STUDENT,data,design,save

sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
from benchmark import graders


def grade(arm):
    src=ROOT/arm/'evaluation.json' if arm!='Base' else ROOT/'engine/Base-eval.out.json'
    scored=[]
    _,gold=data()
    tok=AutoTokenizer.from_pretrained(STUDENT)
    extract,correct=graders()
    for ref,r in zip(gold,design.read(src)['rows']):
        assert ref['unique_id']==r['id']
        text=tok.decode(r['ids'],skip_special_tokens=True)
        answer=extract(text)
        scored.append(dict(id=r['id'],answer=answer,correct=bool(correct(answer,ref['answer'])),
                           missing=not bool(answer),length=r['length'],reason=r['reason']))
    assert len(scored)==468
    save(ROOT/arm/'graded.json',scored)
    print(arm,sum(x['correct'] for x in scored),len(scored))


if __name__=='__main__':
    grade(sys.argv[1])

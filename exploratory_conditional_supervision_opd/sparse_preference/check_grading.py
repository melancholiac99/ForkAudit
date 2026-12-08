"""Time the CPU decode/extract loop and verify each answer and graded budget on archived outputs."""
import gzip
import json
from pathlib import Path
import sys
import time

from runtime_common import BASE,HERE,VOL,save

sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
import benchmark


def main():
    tok=benchmark.AutoTokenizer.from_pretrained(BASE/'student',local_files_only=True)
    extract,grade=benchmark.graders()
    result={}
    for task in ('aime24','math500'):
        path=VOL/'functional-only/evaluation/Functional-only'/task/'0.jsonl.gz'
        with gzip.open(path,'rt') as f:
            rows=list(map(json.loads,f))
        budgets=sorted(map(int,rows[0]['budget_accuracy']))
        qs=benchmark.questions(task)
        expected=[]
        start=time.monotonic()
        for row in rows:
            expected.append([extract(tok.decode(row['ids'][:b],skip_special_tokens=True)) for b in budgets])
        old=time.monotonic()-start
        start=time.monotonic()
        actual=[benchmark.answers_at_budgets(tok,r['ids'],budgets,extract) for r in rows]
        new=time.monotonic()-start
        assert actual==expected
        for answers,row in zip(actual,rows):
            gold=str(qs[row['question']]['answer'])
            assert answers[-1]==row['answer']
            assert all(grade(a,gold)==row['budget_accuracy'][str(b)] for a,b in zip(answers,budgets))
        raw=gzip.decompress(path.read_bytes())
        compression={}
        for level in (9,1):
            start=time.monotonic()
            packed=gzip.compress(raw,compresslevel=level)
            compression[level]=dict(seconds=time.monotonic()-start,bytes=len(packed))
            assert gzip.decompress(packed)==raw
        result[task]=dict(compression=compression,rows=len(rows),budget_scores=len(rows)*len(budgets),old_seconds=old,
                         new_seconds=new,decode_calls_before=len(rows)*len(budgets),
                         decode_calls_after=sum(len({min(len(r['ids']),b) for b in budgets}) for r in rows))
    save(HERE/'grading_check.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()

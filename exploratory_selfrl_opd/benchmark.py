"""Generate an independently resumable, hashed evaluation shard and score exact ID prefixes."""
import argparse
import ast
from functools import lru_cache
import gzip
import json
from pathlib import Path
import os
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from assets import ROOT
from prepare_data import BENCH,MATH
from receipts import sha

TASKS=('aime24','aime25','hmmt25','math500')
MODELS=('B','T','50','100','200','300')
GRADER=Path('/mnt/data/ForkAudit/math-opsd/source/eval/evaluate_math.py')
INSTRUCTION=r'Please reason step by step, and put your final answer within \boxed{}.'

def graders():
    from math_verify import parse,verify
    ns={'parse':parse,'verify':verify}
    nodes=[n for n in ast.parse(GRADER.read_text()).body if getattr(n,'name','') in ('grade_answer','extract_boxed_answer')]
    assert len(nodes)==2
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(GRADER),'exec'),ns)
    return ns['extract_boxed_answer'],lru_cache(maxsize=4096)(ns['grade_answer'])

def model_path(state):
    if state in ('B','T'):return ROOT/('student' if state=='B' else 'teacher')
    return ROOT/'export'/state

def questions(task):
    if task=='math500':return [json.loads(line) for line in MATH.read_text().splitlines()]
    return pq.read_table(next((BENCH/task/'data').glob('*.parquet'))).to_pylist()

def answers_at_budgets(tokenizer, token_ids, budgets, extract):
    answers = []
    previous_end = None
    for budget in budgets:
        end = min(budget, len(token_ids))
        if end != previous_end:
            answer = extract(tokenizer.decode(token_ids[:end], skip_special_tokens=True))
            previous_end = end
        answers.append(answer)
    return answers

def shard(state,task,lane,*,compression_level=9,allow_final_aime25=False):
    from vllm import LLM,SamplingParams
    assert state!='50' or task=='aime24' or (allow_final_aime25 and task=='aime25')
    if len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))!=1:raise ValueError('one TP1 engine per lane')
    path=model_path(state)
    tok=AutoTokenizer.from_pretrained(ROOT/'student',local_files_only=True)
    assert AutoTokenizer.from_pretrained(path).get_vocab()==tok.get_vocab()
    dest=ROOT/'evaluation'/state/task/f'{lane}.jsonl.gz';dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.partial')
    done=dest.with_suffix('.receipt.json')
    if done.exists():
        assert sha(dest)==json.loads(done.read_text())['sha256']
        return
    qs=questions(task);k=2 if task=='math500' else 12;cap=32768 if task=='math500' else 38912
    indices=list(range(lane,len(qs),4))
    prompt_ids=[tok.apply_chat_template([dict(role='user',content=qs[i]['problem']+'\n\n'+INSTRUCTION)],add_generation_prompt=True) for i in indices]
    llm=LLM(model=str(path),tokenizer=str(ROOT/'student'),dtype='bfloat16',max_model_len=cap+max(map(len,prompt_ids)),
            seed=1001,tensor_parallel_size=1,enable_prefix_caching=True)
    outputs=llm.generate([{'prompt_token_ids':ids} for ids in prompt_ids],
            [SamplingParams(n=k,seed=1001+i,temperature=.7,top_p=.95,top_k=-1,max_tokens=cap) for i in indices])
    extract,grade=graders()
    budgets=sorted(set(min(b,cap) for b in (4096,8192,16384,24576,32768,cap)))
    with gzip.open(tmp,'wt',compresslevel=compression_level) as f:
        for idx,ids,res in zip(indices,prompt_ids,outputs,strict=True):
            assert list(res.prompt_token_ids)==ids and len(res.outputs)==k
            for j,o in enumerate(res.outputs):
                y=list(o.token_ids);gold=str(qs[idx]['answer'])
                answers=answers_at_budgets(tok,y,budgets,extract)
                row=dict(question=idx,sample=j,seed=1001+idx,prompt_ids=ids,ids=y,text=o.text,
                         length=len(y),finish=o.finish_reason,answer=answers[-1],correct=grade(answers[-1],gold),
                         budget_accuracy={b:grade(a,gold) for b,a in zip(budgets,answers)})
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
    tmp.replace(dest)
    receipt_tmp=done.with_suffix('.partial')
    receipt_tmp.write_text(json.dumps(dict(sha256=sha(dest),grader_sha256=sha(GRADER),model=str(path),
                                   rows=k*len(indices),weight_files={p.name:sha(p) for p in path.glob('*.safetensors')}),indent=2))
    receipt_tmp.replace(done)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('state',choices=MODELS);p.add_argument('task',choices=TASKS);p.add_argument('lane',type=int,choices=range(4))
    a=p.parse_args();shard(a.state,a.task,a.lane)

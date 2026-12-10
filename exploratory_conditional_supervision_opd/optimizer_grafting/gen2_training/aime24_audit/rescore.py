from pathlib import Path
import sys,json,gzip,hashlib,re
import numpy as np
base=Path('/root/ForkAudit')
sys.path.insert(0,str(base/'exploratory_selfrl_opd'))
import benchmark as bench
from transformers import AutoTokenizer
R=Path('/mnt/data5/ForkAudit/gen2-training');S=Path('/mnt/data3/ForkAudit/fork-branched-opd')
sha=bench.sha
qs=bench.questions('aime24');assert len(qs)==30
tok=AutoTokenizer.from_pretrained(S/'selfrl-opd/student')
extract,grade=bench.graders()
prompts=[tok.apply_chat_template([{'role':'user','content':r['problem']+'\n\n'+bench.INSTRUCTION}],add_generation_prompt=True) for r in qs]
data=json.loads((base/'exploratory_selfrl_opd/data_audit.json').read_text());assert sha(S/'selfrl-opd/train.parquet')==data['parquet_sha256']['train']
f=next((bench.BENCH/'aime24/data').glob('*.parquet'));assert sha(f)==data['test_files'][str(f)]
all_scores={}
for arm,folder in [('B0',S/'short-prefix-opd'),('short50',S/'short-prefix-opd'),('GraftA',Path('/mnt/data4/ForkAudit/graft-A')),('budget',R/'budget'),('fixed',R/'fixed')]:
 scores={}; strict=0; unique=set(); w=None
 if arm in ('budget','fixed','GraftA'):w=sha(folder/'export/model.safetensors')
 for i in range(4):
  f=folder/'evaluation'/arm/'aime24'/f'{i}.jsonl.gz';rc=json.loads(f.with_suffix('.receipt.json').read_text());assert sha(f)==rc['sha256'] and rc['grader_sha256']==sha(bench.GRADER)
  if w:assert rc['weight_files']['model.safetensors']==w and Path(rc['model']).resolve()==(folder/'export').resolve()
  with gzip.open(f,'rt') as fh:
   for line in fh:
    r=json.loads(line);j,k=r['question'],r['sample'];assert (j,k) not in scores and j%4==i and r['seed']==1001+j and r['prompt_ids']==prompts[j] and len(r['ids'])==r['length']<=38912
    ans=extract(tok.decode(r['ids'],skip_special_tokens=True));assert ans==r['answer']
    gold=str(qs[j]['answer']); val=bool(grade(ans,gold));assert val==r['correct']==r['budget_accuracy']['38912']
    strict+=bool(ans and re.fullmatch('[0-9]+',ans) and int(ans)==int(gold)); scores[j,k]=val
    unique.add((j,hashlib.sha256(np.asarray(r['ids'],dtype='int32').tobytes()).digest()))
 assert set(scores)=={(j,k) for j in range(30) for k in range(12)}
 all_scores[arm]=np.array([sum(scores[j,k] for k in range(12)) for j in range(30)])
 print(arm,'hits',sum(scores.values()),'strict',strict,'unique',len(unique),'weight',w[:12] if w else None,flush=True)
for arm in ('fixed','GraftA','short50'):
 d=all_scores['budget']-all_scores[arm]; draws=np.random.default_rng(42).choice(d,(10000,30)).mean(1)*100/12
 print(arm,d.sum(),(d>0).sum(),(d<0).sum(),np.quantile(draws,[.025,.975]),'largest',d.max(),flush=True)

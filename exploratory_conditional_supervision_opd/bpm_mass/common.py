import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'bpm_candidates'))
import design

ROOT = Path(os.environ.get('BPM_MASS_ROOT','/mnt/data4/ForkAudit/bpm-mass'))
UPSTREAM = Path(os.environ.get('BPM_SOURCE','/mnt/data4/ForkAudit/bpm-upstream'))
TRAIN = Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd/train.parquet')
STUDENT,TEACHER = design.STUDENT, design.TEACHER


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def data():
    import pyarrow.parquet as pq
    assert hashlib.sha256(TRAIN.read_bytes()).hexdigest()=='e574f66a0dbdf96acc2c871ccd977731f9cb90ef127c276db5b66f99ff3da9aa'
    train=pq.read_table(TRAIN).to_pylist()
    assert len(train)>=3200
    excluded={r['id'] for r in design.read(design.ARCHIVE)}
    test=[r for r in map(json.loads,design.MATH.read_text().splitlines()) if r['unique_id'] not in excluded]
    assert len(test)==468
    return train[:3200],test


def template(tok,msg,teacher=False):
    opts={'enable_thinking':False} if teacher else {}
    return tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,**opts)


def eval_msg(r):
    return [{'role':'user','content':r['problem']+'\n\n'+r'Please reason step by step, and put your final answer within \boxed{}.'}]


def hash_ids(rows):
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()

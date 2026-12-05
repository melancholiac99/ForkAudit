"""Check per-rank checkpoints and prepare the receipt for the strictly separate smoke job."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from assets import ROOT

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def manifest(out,steps):
    result={}
    for n in steps:
        ck=out/'checkpoints'/f'global_step_{n}'
        files=[ck/'data.pt']
        for rank in range(4):
            for typ in ['model','extra_state']+(['optim'] if n==1 or n%100==0 else []):
                files.append(ck/'actor'/f'{typ}_world_size_4_rank_{rank}.pt')
        assert all(f.stat().st_size>0 for f in files)
        result[n]={str(f.relative_to(out)):sha(f) for f in files}
    return result

def smoke():
    out=ROOT/'gpu-smoke'
    metrics=[json.loads(l) for l in (out/'training_log.jsonl').read_text().splitlines() if l]
    row=next(x['data'] for x in reversed(metrics) if x['step']==1 and 'actor/grad_norm' in x['data'])
    for name in ('actor/grad_norm','selfrl/parameter_move_l2','selfrl/peak_allocated_bytes','selfrl/response_tokens'):
        assert math.isfinite(row[name]) and row[name]>0,name
    assert row['selfrl/natural_eos']+row['selfrl/cap_without_eos']<=1.00001
    assert sha(ROOT/'teacher/model.safetensors')==json.loads(Path(__file__).with_name('asset_manifest.json').read_text())['teacher']['model_sha256']
    assert not list((out/'checkpoints').glob('global_step_*'))
    record=dict(step=1,metrics=row,teacher_sha256=sha(ROOT/'teacher/model.safetensors'))
    (out/'verified.json').write_text(json.dumps(record,indent=2)+'\n')
    print('GPU smoke verified, formal initialization remains the original student.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['smoke','formal'])
    if ap.parse_args().stage=='smoke':smoke()
    else:
        (ROOT/'checkpoint_manifest.json').write_text(json.dumps(manifest(ROOT/'formal',range(25,301,25)),indent=2)+'\n')

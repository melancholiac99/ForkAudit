"""Evaluate the actual 10-step pilot, using the original short-run panels."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
OPT=HERE.parent
ROOT=Path('/root/.local/share/ForkAudit/momentum-pilot10')
def fixed():
    sys.path.insert(0,str(OPT/'input_geometry/onpolicy'))
    from curve import load_net,BASE,score,torch
    torch.set_num_threads(4)
    bank=torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt',map_location='cpu')
    result=score(load_net(ROOT/'export/10','cpu'),load_net(BASE,'cpu'),load_net(BASE.parent/'teacher','cpu'),bank)
    ref=json.loads((OPT/'input_geometry/onpolicy/learning_curve/curve-10.json').read_text())['graft']
    assert len(ref)==32 and [x['qid'] for x in ref]==[x['qid'] for x in result]
    (ROOT/'fixed10.json').write_text(json.dumps({'global':result,'graft':ref},allow_nan=False))
def main():
    while not (ROOT/'completed.json').exists():
        if subprocess.run(['systemctl','--user','is-active','--quiet','opd-global-momentum-pilot10']).returncode:
            raise RuntimeError('Pilot stopped before checkpoint receipt')
        time.sleep(10)
    sys.path.insert(0,str(OPT/'long_response/paired50'))
    from run import prepare_export,evaluate,PYTHON
    prepare_export(ROOT,10)
    cpu=subprocess.Popen([PYTHON,__file__,'fixed'])
    try:
        evaluate(ROOT,10,(0,1,2,3))
    finally:
        rc=cpu.wait()
    assert rc==0
    (ROOT/'evaluation-complete.json').write_text('{"step":10,"aime_shards":8,"fixed_questions":32}')
if __name__=='__main__':
    fixed() if sys.argv[1:]==['fixed'] else main()

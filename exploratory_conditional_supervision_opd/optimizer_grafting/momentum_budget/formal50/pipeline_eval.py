"""Continue across checkpoint boundaries as each existing step-10 GPU lane drains."""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import evaluate as formal
from run import EVAL, hist, prepare_export, run
import run as paired

root = formal.root
steps = (10, 25, 50)
years = ('aime24', 'aime25')
ready = {step:Event() for step in steps[1:]}
def lane_work(lane):
    while not hist.verified(root, '10', 'aime25', lane):
        time.sleep(2)
    for step in steps[1:]:
        ready[step].wait()
        for year in years:
            if not hist.verified(root, str(step), year, lane):
                run([EVAL, paired.__file__, str(root), str(step), year, str(lane)],
                    root/f'{step}-{year}-{lane}.log', str(lane))
            assert hist.verified(root, str(step), year, lane)

def finalize(step):
    scores=json.loads((root/f'fixed{step}.json').read_text())
    assert len(scores['global_momentum']) == 32
    assert all(hist.verified(root,str(step),year,lane) for year in years for lane in range(4))
    receipt=root/f'evaluated-{step}.json'
    receipt.write_text(json.dumps(dict(step=step,shards=8,fixed_questions=32)))
    for name in ('verified.json','model.safetensors'):
        (root/f'export/{step}'/name).unlink(missing_ok=True)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        workers=[pool.submit(lane_work,i) for i in range(4)]
        try:
            for step in steps[1:]:
                prepare_export(root, step)
                ready[step].set()
        except BaseException:
            import os
            import traceback
            traceback.print_exc()
            os._exit(1)
        while not all(hist.verified(root,'10','aime25',i) for i in range(4)):
            time.sleep(3)
        # All original generation processes have published their atomic receipts.
        subprocess.run(['systemctl','--user','stop','opd-momentum-formal50-eval'],check=True)
        finalize(10)
        for w in workers:
            w.result()
        for step in steps[1:]:
            finalize(step)

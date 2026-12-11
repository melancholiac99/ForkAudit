"""Check native momentum state loading and sequentially score this run's checkpoints."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

opt = Path(__file__).resolve().parents[2]
root = Path.home() / '.local/share/ForkAudit/momentum-formal50'
sys.path.insert(0, str(opt/'long_response/paired50'))
from run import checkpoint, evaluate, prepare_export

def wait_checkpoint(step):
    marker = root/'checkpoints/latest_checkpointed_iteration.txt'
    while not (marker.exists() and int(marker.read_text().strip() or '0') >= step and checkpoint(root, step, world=4)):
        if subprocess.run(['systemctl','--user','is-active','--quiet','opd-momentum-formal50']).returncode:
            raise RuntimeError(f'Training stopped before complete step {step}')
        time.sleep(15)

def verify_state(path):
    saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    group, = saved['param_groups']
    states = [saved['state'][key] for key in group['params']]
    params = [torch.nn.Parameter(torch.empty_like(s['exp_avg'])) for s in states]
    optimizer = torch.optim.AdamW(params)
    optimizer.load_state_dict(saved)
    for param, state in zip(params, states, strict=True):
        actual = optimizer.state[param]
        assert set(actual) == {'exp_avg','step'} and int(actual['step']) == 10
        m = actual['exp_avg']
        assert m.dtype == torch.float32 and torch.isfinite(m).all() and torch.equal(m, state['exp_avg'])

def fixed(step):
    sys.path.insert(0,str(opt/'input_geometry/onpolicy'))
    from curve import BASE, load_net, score
    bank = torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt',map_location='cpu',weights_only=False)
    rows = score(load_net(root/'export'/str(step),'cpu'),load_net(BASE,'cpu'),load_net(BASE.parent/'teacher','cpu'),bank)
    reference = json.loads((opt/f'input_geometry/onpolicy/learning_curve/curve-{step}.json').read_text())['graft']
    assert len(rows) == 32 and [r['qid'] for r in rows] == [r['qid'] for r in reference]
    (root/f'fixed{step}.json').write_text(json.dumps(dict(global_momentum=rows,graft=reference), allow_nan=False))

def main():
    torch.set_num_threads(4)
    wait_checkpoint(10)
    for rank in range(4):
        verify_state(root/f'checkpoints/global_step_10/actor/optim_world_size_4_rank_{rank}.pt')
    (root/'restore-check10.json').write_text(json.dumps(dict(ranks=4,step=10,optimizer_state=['step','exp_avg'],device='cpu')))
    wait_checkpoint(50)
    while subprocess.run(['systemctl','--user','is-active','--quiet','opd-momentum-formal50']).returncode == 0:
        time.sleep(10)
    logs = [json.loads(line) for line in (root/'driver.jsonl').read_text().splitlines()]
    assert [r['step'] for r in logs] == list(range(1,51))
    hours = tokens = 0
    with (root/'dynamics.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['step','training_gpu_hours_cumulative','response_tokens_cumulative','parameter_move','entropy','grad_norm','online_loss'])
        for row in logs:
            d = row['data']
            hours += 4*d['timing_s/step']/3600
            tokens += d['selfrl/response_tokens']
            writer.writerow([row['step'],hours,tokens,d['selfrl/parameter_move_l2'],d['actor/entropy'],d['actor/grad_norm'],d['opd/loss_token_mean']])
    for step in (10,25,50):
        assert checkpoint(root,step,world=4)
        prepare_export(root,step)
        fixed(step)
        evaluate(root,step,(0,1,2,3))
        (root/f'evaluated-{step}.json').write_text(json.dumps(dict(step=step,shards=8,fixed_questions=32)))
        # Only the derived safetensors copy is disposable after scoring.
        (root/f'export/{step}/model.safetensors').unlink()
        (root/f'export/{step}/verified.json').unlink()

if __name__ == '__main__':
    main()

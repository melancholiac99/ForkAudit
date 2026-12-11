"""Matched short-trajectory pilot; use the original formal launch arguments."""
import json,math,os,shutil,subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
src=Path('/mnt/data4/ForkAudit/graft-A/formal')
root=Path('/root/.local/share/ForkAudit/momentum-pilot10')
root.mkdir(parents=True,exist_ok=True)
assert not (root/'driver.jsonl').exists()
backend=root/'backend'
shutil.copytree(src/'backend',backend,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile(here/'momentum_step.py',backend/'graft.py')
short=Path('/tmp/opd-m10')
if not short.exists():short.symlink_to(root)
assert short.resolve()==root
argv=[s.replace(str(src),str(root)).replace('/tmp/agraft-formal',str(short)) for s in json.loads((src/'argv.json').read_text())]
for key in ('trainer.total_training_steps','trainer.save_freq'):
    idx,=[i for i,a in enumerate(argv) if a.startswith(key+'=')]
    argv[idx]=key+'=10'
alpha=json.loads((here/'base.json').read_text())['scale_on_bias_corrected_m']
for name in ('cache','tmp','hf'): (root/name).mkdir(exist_ok=True)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3',OPD_FIXED_MOMENTUM_LR=str(alpha),GRAFT_RUN=str(root),PYTHONPATH=str(backend)+':'+str(Path(argv[1]).parent),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',VERL_FILE_LOGGER_PATH=str(root/'driver.jsonl'),TMPDIR=str(root/'tmp'),XDG_CACHE_HOME=str(root/'cache'),HF_HOME=str(root/'hf'),OPD_MIN_FREE_GB='0.25')
(root/'config.json').write_text(json.dumps(dict(alpha=alpha,argv=argv),indent=2))
with (root/'launch.log').open('a') as f:
    subprocess.run(argv,env=env,cwd=Path(argv[1]).parents[2],stdout=f,stderr=subprocess.STDOUT,check=True)
rows=[json.loads(l) for l in (root/'driver.jsonl').read_text().splitlines()]
assert [r['step'] for r in rows]==list(range(1,11)) and all(math.isfinite(r['data']['actor/grad_norm']) and r['data']['selfrl/parameter_move_l2']>0 for r in rows)
assert len(list((root/'checkpoints/global_step_10/actor').glob('model_world_size_4_rank_*.pt')))==4
(root/'completed.json').write_text('{"steps":10}')

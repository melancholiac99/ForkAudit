"""Replay the original first microbatch only; unconditional exit before backward."""
import os
import subprocess
import shutil
from train import WORK,ROOT,HERE

dst=WORK/'preflight-source'
out=WORK/'preflight-failures'
out.mkdir(exist_ok=True)
shutil.copytree(WORK/'source',dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
p=dst/'objective.py'
s=p.read_text()
anchor="                raise ArithmeticError(f'TCR unresolved geometry"
i=s.index(anchor)
s=s[:i]+'''                import os
                from pathlib import Path
                target=Path(os.environ['OPSD_OUTPUT'])/('initial-rank-'+os.environ['RANK']+'.pt')
                torch.save(dict(z=detached[bad][failed].cpu(),t=t[bad][failed].cpu(),mask=mask[bad][failed].cpu(),stats=measures[failed].cpu()),target)
'''+s[i:]
p.write_text(s)
p=dst/'runtime.py'
s=p.read_text().replace("    return (value,{'loss':value}) if return_outputs else value","    raise RuntimeError('Diagnostic first forward complete; no backward or optimizer step')")
p.write_text(s)
cmd=['bash','scripts/run_opsd_1b.sh','--stop_after_updates','100','--seed','42','--data_seed','42',
     '--local_train_glob',str(ROOT/'datasets/train/data/*.parquet'),'--vllm_gpu_memory_utilization','0.20','--save_only_model','false']
env=dict(os.environ,OPSD_ARM='R-TCR',OPSD_MODEL=str(ROOT/'models/Qwen3-1.7B'),OPSD_OUTPUT=str(out))
with (out/'replay.log').open('w') as f:
    status=subprocess.run(cmd,cwd=dst,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
assert status and not list(out.glob('checkpoint-*')) and list(out.glob('initial-rank-*.pt'))

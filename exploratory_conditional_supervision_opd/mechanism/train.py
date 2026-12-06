"""Launch the pinned, already smoke-verified baseline runtime in an isolated copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BASE=Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd')
ROOT=BASE.parent/'conditional-mechanism'
BASELINE=BASE.parent/'short-prefix-opd/baseline-2048'
SOURCE=BASELINE/'backend'
PYTHON=Path('/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def launch(arm,smoke,execute):
    run=ROOT/arm/('smoke' if smoke else 'formal')
    run.mkdir(exist_ok=True,parents=True)
    vendor=run/'backend'
    cmd=json.loads((BASELINE/'argv.json').read_text())
    assert 'data.max_response_length=2048' in cmd
    assert 'algorithm.adv_estimator=token_reward_direct' in cmd and 'actor_rollout_ref.rollout.top_k_strategy=only_stu' in [s.lstrip('+') for s in cmd]
    if (run/'training_log.jsonl').exists():raise FileExistsError('Preserve previous run before retry: '+str(run))
    shutil.copytree(SOURCE,vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    driver=vendor/'verl/trainer/ppo/ray_trainer.py'
    src=driver.read_text()
    marker='                            metrics.update(score_metrics(batch, reward_tensor))'
    assert src.count(marker)==1
    driver.write_text(src.replace(marker, marker+'\n                            from compressed_runtime import apply\n'+
        f'                            reward_tensor = apply(batch, reward_tensor, self.global_steps, {arm!r}, {str(run)!r})'))
    shutil.copyfile(HERE/'runtime.py',vendor/'compressed_runtime.py')
    shutil.copyfile(HERE.parent/'objective.py',vendor/'objective.py')
    shutil.copyfile(HERE/'directions.py',vendor/'directions.py')
    head = vendor/'selfrl_chunked_head.py'
    def patch(path, search, replacement):
        src = path.read_text()
        assert src.count(search)==1, (path,search)
        path.write_text(src.replace(search,replacement))
    patch(head, '        return torch.cat(cols, dim=-1)',
          '        if teacher or (ids is None and not torch.is_grad_enabled()):\n'
          '            cols.append(lp.scatter(-1,chosen,-torch.inf).logsumexp(-1,keepdim=True))\n'
          '        return torch.cat(cols, dim=-1)')
    worker = vendor/'verl/workers/fsdp_workers.py'
    patch(worker, '                tensors["student_top_k_log_probs"] = topk_log_probs',
          '                assert topk_log_probs.shape[-1]==17\n'
          '                tensors["student_other_lp"] = topk_log_probs[..., -1].contiguous()\n'
          '                topk_log_probs = topk_log_probs[..., :16].contiguous()\n'
          '                tensors["student_top_k_log_probs"] = topk_log_probs')
    patch(worker, '                tensors["teacher_top_k_log_probs"] = teacher_top_k_logp',
          '                assert teacher_top_k_logp.shape[-1]==17\n'
          '                tensors["teacher_other_lp"] = teacher_top_k_logp[..., -1].contiguous()\n'
          '                tensors["teacher_top_k_log_probs"] = teacher_top_k_logp[..., :16].contiguous()')
    short=Path('/tmp')/('cm-'+arm+'-'+run.name)
    if not short.exists():short.symlink_to(run,target_is_directory=True)
    assert short.resolve()==run
    options={'trainer.total_training_steps':str(1 if smoke else 50),'trainer.save_freq':str(-1 if smoke else 50),
             'trainer.resume_mode':'disable','trainer.default_local_dir':str(run/'checkpoints'),
             'trainer.validation_data_dir':str(run/'validation'),'hydra.run.dir':str(run/'hydra'),
             '+ray_kwargs.ray_init._temp_dir':str(short/'ray')}
    for k,v in options.items():
        i,=[i for i,arg in enumerate(cmd) if arg.startswith(k+'=')]
        cmd[i]=k+'='+v
    # Historical model shards use 6.7 GiB and the evaluation export uses 3.4 GiB.
    # Reserve space for both on the actual checkpoint filesystem before rollout.
    storage_gib = 12
    if execute and not smoke and shutil.disk_usage(run).free < storage_gib * 2**30:
        raise RuntimeError(f'Checkpoint and export require {storage_gib} GiB free on {run}')
    env=dict(os.environ,OPD_MIN_FREE_GB=str(storage_gib),PYTHONPATH=str(vendor)+os.pathsep+str(Path(cmd[1]).parent),
        VERL_FILE_LOGGER_PATH=str(run/'training_log.jsonl'),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
        TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache'),HF_HOME=str(BASE/'hf-cache'),
        MPLCONFIGDIR=str(BASE/'cache/mpl'))
    (run/'argv.json').write_text(json.dumps(cmd,indent=2))
    tracked=['verl/trainer/ppo/ray_trainer.py','verl/workers/actor/dp_actor.py','verl/workers/fsdp_workers.py',
             'verl/trainer/ppo/core_algos.py','selfrl_chunked_head.py','selfrl_diagnostics.py']
    (run/'sources.json').write_text(json.dumps({x:digest(SOURCE/x) for x in tracked},indent=2))
    if not execute:
        with (run/'resolved.yaml').open('w') as f:subprocess.run(cmd+['--cfg','job','--resolve'],cwd=Path(cmd[1]).parents[2],env=env,stdout=f,check=True)
        return
    if not (HERE/'h1_independent.json').exists():raise RuntimeError('Frozen diagnostic pending')
    if not smoke and not (ROOT/arm/'smoke/verified.json').exists():raise RuntimeError('Real smokes pending')
    with (run/'launch.log').open('a') as log:
        subprocess.run(cmd,cwd=Path(cmd[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    logs=[json.loads(l) for l in (run/'training_log.jsonl').read_text().splitlines()]
    samples=[json.loads(l) for l in (run/'feedback.jsonl').read_text().splitlines()]
    end=1 if smoke else 50
    assert [r['step'] for r in logs]==list(range(1,end+1))==[r['step'] for r in samples]
    for record in logs:
        import math
        m=record['data']
        for k in ['actor/grad_norm','selfrl/parameter_move_l2','selfrl/peak_allocated_bytes','timing_s/step','selfrl/response_tokens']:
            assert m[k]>0 and math.isfinite(m[k])
        assert math.isfinite(m['opd/loss_token_mean'])
    for step in ([] if smoke else [50]):
        assert len(list((run/f'checkpoints/global_step_{step}/actor').glob('model_world_size_4_rank_*.pt')))==4
    (run/'verified.json').write_text(json.dumps(dict(step=end,metrics=logs[-1]['data'],basis_sha256=digest(Path('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt'))),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=['E','F','G','Entropy']);ap.add_argument('--smoke',action='store_true');ap.add_argument('--execute',action='store_true')
    a=ap.parse_args();launch(a.arm,a.smoke,a.execute)

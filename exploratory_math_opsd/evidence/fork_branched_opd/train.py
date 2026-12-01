import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data/ForkAudit/math-opsd')
WORK=Path('/mnt/data3/ForkAudit/fork-branched-opd')
ARMS=('OPD-UnionRKL','FB-OPD-64','TRD-Prefix-Full')


def train(arm):
    assert arm in ARMS
    src=WORK/arm/'source'
    out=WORK/arm
    alias=ROOT/'run'/arm
    out.mkdir(parents=True,exist_ok=True)
    if not alias.exists(): alias.symlink_to(out,target_is_directory=True)
    assert alias.resolve()==out
    shutil.copytree(ROOT/'source',src,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.git','__pycache__'))
    for f in ('objective.py','runtime.py'): shutil.copy(HERE/f,src)
    def patch(file,old,new):
        p=src/file
        text=p.read_text()
        assert text.count(old)==1,old
        p.write_text(text.replace(old,new))
    patch('opsd_train.py','    trainer.train(resume_from_checkpoint=', '    from runtime import Window\n    trainer.add_callback(Window(trainer))\n    trainer.train(resume_from_checkpoint=')
    patch('opsd_trainer.py','        # Get batch-level prompt lengths','        from runtime import ordinary_loss\n        return ordinary_loss(self,model,inputs,return_outputs,num_items_in_batch)\n        # Get batch-level prompt lengths')
    patch('opsd_trainer.py','            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]\n\n            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:\n                # Slice completions','            from runtime import capture\n            capture(self,all_outputs)\n            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]\n\n            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:\n                # Slice completions')
    cmd=['bash','scripts/run_opsd_1b.sh','--stop_after_updates','200','--seed','42','--data_seed','42',
         '--question_only_teacher','true','--teacher_thinking','false','--jsd_token_clip','0','--save_only_model','false',
         '--vllm_gpu_memory_utilization',os.environ.get('ORDINARY_VLLM_MEMORY','.20'),'--local_train_glob',str(ROOT/'datasets/train/data/*.parquet')]
    existing=sorted(out.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    if existing:
        last=existing[-1]
        k=int(last.name.split('-')[-1])
        assert (last/'trainer_state.json').exists() and len(list((last/f'global_step{k}').glob('*optim_states.pt')))==4
        if k==200:return
        cmd+=['--resume_from_checkpoint',str(last)]
    env=dict(os.environ,OPSD_ARM=arm,OPSD_OUTPUT=str(out),OPSD_MODEL=str(ROOT/'models/Qwen3-1.7B'))
    with (out/'train.log').open('a') as f:subprocess.run(cmd,cwd=src,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':train(sys.argv[1])

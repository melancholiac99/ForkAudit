"""Resume completed stages and verify the scientific delivery before provider release."""
import json
import os
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from train import HERE,WORK,ROOT,save
sys.path.insert(0,str(HERE.parent/'fc_opd_fkl'))
from publish import milestone

def job(name,*args,gpu=None):
    env=os.environ.copy()
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    cmd=[sys.executable,str(HERE/name),*args]
    with (WORK/('post-'+Path(name).stem+'-'+'-'.join(args)+'.log')).open('a') as f:
        subprocess.run(cmd,cwd=HERE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
    job('monitoring.py')
    milestone(HERE,'Archive both clip factorial training runs and first-batch diagnostics',
              ['first_batch.json','training.json',*[p.name for p in sorted(HERE.glob('R-*.gz'))]])
    # Each independent GPU starts the audit as soon as its fixed probe ends.
    def lane(i):
        if not (WORK/f"probe-{('R-WeightOnly','R-TargetOnly')[i]}@100.json").exists():
            job('fixed.py',str(i),gpu=i)
        job('parameter_audit.py',('Base','R@100')[i],gpu=i)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lane,range(2)))
    job('evaluate.py')
    job('analysis.py')
    files=['PROTOCOL.md','DECISIONS.md','objective.py','test_gradient.py','config.json','runtime.py','train.py','train.sh',
           'fast_events.py','monitoring.py','fixed.py','parameter_audit.py','evaluate.py','analysis.py','finish.py','finish.sh','retire_instance.py',
           'first_batch.json','training.json','parameter_gradients.json','fixed_probe.json','per_question.json','final.json','budget_curves.png','REPORT.md']
    files.extend(p.name for p in sorted(HERE.glob('*.gz')))
    milestone(HERE,'Report clip weight and target factorial endpoints and real LoRA gradients',files)
    def git(*args):return subprocess.check_output(['git','-C',HERE,*args],text=True).strip()
    git('fetch','-q','origin','refs/heads/credit-grok')
    head=git('rev-parse','FETCH_HEAD')
    prefix=git('rev-parse','--show-prefix')
    blobs={f:git('hash-object',f) for f in files}
    assert all(git('rev-parse',head+':'+prefix+f)==h for f,h in blobs.items())
    save(WORK/'delivery.json',dict(commit=head,blobs=blobs))
    print('Verified final delivery',head,flush=True)
    # Give the research session the immutable report link while the host is still reachable.
    message = ('本实验已完成，远端文件已逐项核验。请把最终结果和固定链接告知研究者。'
               '收尾脚本随后自动保盘退租。链接 https://github.com/melancholiac99/ForkAudit/blob/'
               + head + '/' + prefix + 'REPORT.md')
    try:
        subprocess.run(['/root/.local/bin/codex', 'exec', 'resume',
                        (WORK/'report-thread').read_text().strip(),message],
                       cwd='/root/ForkAudit',timeout=90,check=True)
    except (OSError, subprocess.SubprocessError) as err:
        print('Completion notification:',type(err).__name__,flush=True)

if __name__=='__main__':main()

import json,os,shutil,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from train import ARM,ROOT,VOL,BASE,CKPT,HERE,PYTHON

sys.path.insert(0,str(HERE.parent))
import run_sequence as hist
EXPORT=ROOT/'export50'


def merge(source,out):
    subprocess.run([PYTHON,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',source,
                    '--target_dir',out],check=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'formal/backend')))


def export():
    from safetensors import safe_open
    from safetensors.torch import save_file
    receipt=ROOT/'formal/export.json'
    if receipt.exists():
        assert all(hist.sha(EXPORT/name)==digest for name,digest in json.loads(receipt.read_text()).items())
        return
    tmp=Path('/dev/shm/mu-only-export')
    merge(CKPT/'global_step_50/actor',tmp)
    EXPORT.mkdir(exist_ok=True)
    for file in tmp.iterdir():
        if file.is_file() and file.suffix!='.safetensors':
            shutil.copy2(file,EXPORT/file.name)
    weights=list(tmp.glob('*.safetensors'))
    assert len(weights)==1
    # Keep all large tensors on persistent disks. Leave room on each for logs and evaluation.
    folders=[Path('/mnt/data/ForkAudit/mu-only-weights'),Path('/mnt/data2/ForkAudit/mu-only-weights'),
             Path('/mnt/data3/ForkAudit/mu-only-weights'),ROOT/'weights']
    for folder in folders:folder.mkdir(exist_ok=True)
    names=[f'model-{i:05d}-of-00004.safetensors' for i in range(1,5)]
    with safe_open(weights[0],framework='pt') as f:
        sizes=[0]*4
        groups=[[] for _ in folders]
        free=[shutil.disk_usage(folder).free-256*1024**2 for folder in folders]
        for key in sorted(f.keys(),key=lambda k:f.get_tensor(k).numel(),reverse=True):
            t=f.get_tensor(key)
            n=t.numel()*t.element_size()
            i=max(range(4),key=lambda j:free[j]-sizes[j])
            if sizes[i]+n>free[i]:raise RuntimeError('Insufficient persistent capacity for model export')
            sizes[i]+=n
            groups[i].append(key)
        assert all(groups),sizes
        index={}
        for folder,name,keys in zip(folders,names,groups):
            out=folder/name
            part=out.with_suffix('.partial')
            save_file({key:f.get_tensor(key) for key in keys},str(part),metadata={'format':'pt'})
            part.replace(out)
            link=EXPORT/name
            if not link.is_symlink():link.symlink_to(out)
            assert link.resolve()==out
            index.update({key:name for key in keys})
    (EXPORT/'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=sum(sizes)),weight_map=index)))
    receipt.write_text(json.dumps({k:hist.sha(EXPORT/k) for k in names}))


def lane(i):
    for task in hist.TASKS:
        if hist.verified(ROOT,ARM,task,i):continue
        with (ROOT/f'eval-{task}-{i}.log').open('a') as log:
            p=subprocess.Popen([hist.EP,__file__,task,str(i)],stdout=log,stderr=subprocess.STDOUT,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),HF_HUB_OFFLINE='1',
                                        TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache')))
            while p.poll() is None:
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if hist.verified(ROOT,ARM,task,i):p.terminate()
            assert hist.verified(ROOT,ARM,task,i),(task,i,p.returncode)


def main():
    assert (ROOT/'formal/verified.json').exists()
    export()
    link=ROOT/'student'
    if not link.exists():link.symlink_to(BASE/'student')
    with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
    subprocess.run([hist.EP,HERE/'behavior.py'],check=True,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false'))
    subprocess.run([PYTHON,HERE/'report.py'],check=True)


if __name__=='__main__':
    if len(sys.argv)==3:
        sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
        import benchmark
        benchmark.ROOT=ROOT
        benchmark.model_path=lambda _:EXPORT
        benchmark.shard(ARM,sys.argv[1],int(sys.argv[2]))
    else:main()

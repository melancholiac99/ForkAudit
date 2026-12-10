"""Each block/arm has an exclusive lease. Rows are saved as soon as EOS is observed."""
from contextlib import ExitStack
import time
import fcntl,gzip,json,os,sys
from pathlib import Path
import numpy as np
import torch
from calibrate_selective import HERE,ARMS
sys.path.insert(0,str(HERE.parent/'long_budget'))
from run import BASE,CACHE,load_model,AutoTokenizer,questions,graders,INSTRUCTION
from batch_decode import decode_batch

@torch.inference_mode()
def configure(model,arm,spec,weights):
    modules={n:spec['amplitudes'][i,ARMS.index(arm)] for i,n in enumerate(spec['modules'])}
    sq=0.
    for name,param in model.named_parameters():
        if param.ndim!=2:continue
        base=weights.get('B',name).cuda().float()
        f=torch.load(CACHE/'rows'/(name+'.pt'),mmap=True)
        key=name.removesuffix('.weight')
        if key in modules:
            u,v=[q[:,:16].cuda() for q in f['axes64']]
            a=torch.as_tensor(modules[key],device='cuda',dtype=param.dtype)
            param.copy_(base+(u*a)@v.T)
        else:
            assert name in ['model.embed_tokens.weight','lm_head.weight']
            u,c,v=f['oracle'];param.copy_(base+(u.cuda()@c.cuda())@v.cuda().T)
        sq+=sum(float(x.double().square().sum()) for x in (param-base).reshape(-1).split(1<<20))
    assert abs(sq**.5-json.loads((HERE.parent/'panel.json').read_text())['oracle']['norm'])<2e-5

def main():
    from weights import Weights
    torch.set_float32_matmul_precision('highest');model=load_model('Base')
    tok=AutoTokenizer.from_pretrained(BASE); qs=questions('math500');extract,grade=graders()
    with np.load(HERE/'amplitudes.npz') as f:spec={k:f[k] for k in f.files}
    ids=json.loads((HERE/'manifest.json').read_text())['ids']
    out=HERE/'rows';out.mkdir(exist_ok=True)
    locks=CACHE/'selective_locks';locks.mkdir(exist_ok=True)
    live=None
    verified={}
    for block in range(0,16,2):
        for offset in range(5):
            arm=ARMS[(block+offset)%5]
            pair=ids[block*2:block*2+4]
            with ExitStack() as stack:
                try:
                    for k in [block,block+1]:
                        lock=stack.enter_context((locks/f'{k}-{arm}').open('a'))
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                group=[i for i in pair if not (out/f'{arm}-{i}.json.gz').exists()]
                if not group:continue
                if live!=arm:
                    configure(model,arm,spec,Weights(['B']));live=arm;torch.cuda.empty_cache()
                if arm not in verified:
                    paths=sorted(out.glob(f'{arm}-*.json.gz'))[:4]
                    verified[arm]=False
                    if len(paths)==4:
                        controls=[json.loads(gzip.decompress(f.read_bytes())) for f in paths]
                        cap=min(128,min(len(r['tokens']) for r in controls))
                        t=time.monotonic()
                        replay=list(decode_batch(model,tok,[r['prompt'] for r in controls],cap))
                        verified[arm]=all(seq==r['tokens'][:cap] for seq,r in zip(replay,controls,strict=True))
                        print('4-way replay',arm,verified[arm],cap,'seconds',time.monotonic()-t,flush=True)
                width=4 if verified[arm] else 2
                pending=[group[i:i+width] for i in range(0,len(group),width)]
                while pending:
                    group=[i for i in pending.pop(0) if not (out/f'{arm}-{i}.json.gz').exists()]
                    if not group:continue
                    prompts=[tok.apply_chat_template([dict(role='user',content=qs[i]['problem']+'\n\n'+INSTRUCTION)],add_generation_prompt=True) for i in group]
                    def save(j,tokens):
                        i=group[j];path=out/f'{arm}-{i}.json.gz'
                        if path.exists():return
                        ans=extract(tok.decode(tokens,skip_special_tokens=True));eos=model.generation_config.eos_token_id
                        stopped=tokens[-1] in (eos if isinstance(eos,list) else [eos])
                        assert stopped or len(tokens)==16384
                        rec=dict(batch_size=len(group),id=i,arm=arm,tokens=tokens,prompt=prompts[j],stopped=stopped,answer=ans,correct=bool(ans and grade(ans,str(qs[i]['answer']))))
                        tmp=path.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(rec).encode(),mtime=0));tmp.replace(path)
                    print('start',arm,group,flush=True)
                    try:
                        for j,tokens in enumerate(decode_batch(model,tok,prompts,16384,save)):save(j,tokens)
                    except torch.OutOfMemoryError:
                        if len(group)==1:raise
                        retry=True
                    else:retry=False
                    if retry:
                        torch.cuda.empty_cache()
                        k=(len(group)+1)//2
                        pending[:0]=[group[:k],group[k:]]
if __name__=='__main__':main()

import os
import time
import traceback
from pathlib import Path

from common import ROOT,STUDENT,data,design,eval_msg,hash_ids,save,template

QUEUE=ROOT/'engine'


def request(key,arm,step,mode,weights=None):
    req=dict(arm=arm,step=step,mode=mode,weights=weights,key=key)
    out=QUEUE/(key+'.out.json')
    if out.exists():
        return design.read(out)
    save(QUEUE/(key+'.request.json'),req)
    while not out.exists():
        error=QUEUE/(key+'.error.json')
        if error.exists():
            raise RuntimeError(design.read(error))
        time.sleep(1)
    return design.read(out)


def main(memory_fraction=.86, max_sequences=96, ready_path=None):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    QUEUE.mkdir(parents=True,exist_ok=True)
    train,test=data()
    tok=AutoTokenizer.from_pretrained(STUDENT)
    stops=design.read(STUDENT/'generation_config.json')['eos_token_id']
    engine=LLM(model=str(STUDENT),dtype='bfloat16',max_model_len=8192,
               worker_extension_cls='engine_weights.PolicyWeights',
               gpu_memory_utilization=memory_fraction,enforce_eager=True,enable_prefix_caching=False,
               disable_log_stats=True,max_num_seqs=max_sequences,seed=42)
    if ready_path is not None:
        save(ready_path, dict(pid=os.getpid(), memory_fraction=memory_fraction))
    current='Base'
    def generate(req):
        nonlocal current
        key,step,arm=req['key'],req['step'],req['arm']
        state=req.get('weights')
        if state:
            info=design.read(Path(state))
            assert info['arm']==arm and info['step']==step
            if current!=(arm,step):
                restored=engine.collective_rpc('load_bpm_policy',args=(info,))
                assert restored==[len(info['layout'])], restored
                current=(arm,step)
        else:
            assert current=='Base'
        ev=req['mode']=='eval'
        batch=test if ev else train[64*step:64*(step+1)]
        prompts=[template(tok,eval_msg(r) if ev else r['prompt']) for r in batch]
        outputs=[]
        for i in range(0,len(batch),64):
            inp=[{'prompt_token_ids':ids} for ids in prompts[i:i+64]]
            opts=[SamplingParams(temperature=0. if ev else 1.,top_k=-1,top_p=1.,max_tokens=2048,
                                stop_token_ids=stops,seed=42+step*64+i+j) for j in range(len(inp))]
            for r,result in zip(batch[i:i+64],engine.generate(inp,opts,use_tqdm=False)):
                o=result.outputs[0]
                ids=list(o.token_ids)
                outputs.append(dict(id=r['unique_id'] if ev else r['extra_info']['index'],ids=ids,
                                    length=len(ids),reason=o.finish_reason))
        return dict(key=key,prompt_hash=hash_ids(prompts),rows=outputs)
    base=[dict(key='first',arm='Base',step=0,mode='train'),dict(key='Base-eval',arm='Base',step=0,mode='eval')]
    while True:
        if base:
            req=base.pop(0)
        else:
            work=sorted(p for p in QUEUE.glob('*.request.json') if not (QUEUE/(p.name.replace('.request.','.out.'))).exists())
            if not work:
                if (QUEUE/'done').exists():return
                time.sleep(1);continue
            req=design.read(work[0])
        key=req['key']
        if (QUEUE/(key+'.out.json')).exists():continue
        try:
            save(QUEUE/(key+'.out.json'),generate(req))
            print('completed',key,flush=True)
        except Exception:
            save(QUEUE/(key+'.error.json'),traceback.format_exc())
            raise


if __name__=='__main__':
    main()

import hashlib,json,random
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM,SamplingParams
from vllm.lora.request import LoRARequest

def main():
    root=Path('/mnt/data/ForkAudit/math-opsd')
    base=root/'models/Qwen3-1.7B'
    ck=root/'run/R-MassOnly/checkpoint-100'
    digest=hashlib.sha256((ck/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert digest==json.loads((ck.parent/'trained.json').read_text())['adapters']['100']
    ds=pd.read_parquet(next((root/'datasets/aime24/data').glob('*.parquet')))
    indices=random.Random(1001).sample(range(len(ds)),8)
    tok=AutoTokenizer.from_pretrained(base)
    model=LLM(model=str(base),enable_lora=True,max_lora_rank=64,enforce_eager=True,max_model_len=40960,gpu_memory_utilization=.75,tensor_parallel_size=1)
    req=LoRARequest('MassOnly',1,str(ck))
    params=SamplingParams(temperature=1.,top_p=.95,top_k=-1,seed=1001,max_tokens=38912)
    for i in indices:
        problem=ds.iloc[i]['problem']
        prompt=tok.apply_chat_template([dict(role='user',content=problem+'\n\nPlease reason step by step, and put your final answer within \\boxed{}.')],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        model.llm_engine.add_request(str(i),prompt,params,lora_request=req)
        Path(f'q{i}.txt').write_text(problem)
    while model.llm_engine.has_unfinished_requests():
        for out in model.llm_engine.step():
            seq=out.outputs[0]
            n=len(seq.token_ids)
            if n%128==0 or out.finished:
                row=dict(question=int(out.request_id),tokens=n,finished=out.finished,reason=seq.finish_reason,text=seq.text,adapter=digest)
                dest=Path(f'r{out.request_id}.json')
                tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(row));tmp.replace(dest)
if __name__=='__main__':main()

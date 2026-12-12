import sys
from common import BASE,WORK,json,save
from vllm import LLM, SamplingParams
step=int(sys.argv[1])
bank=json.loads((WORK/'panel.json').read_text())
engine=LLM(model=str(WORK/'export'/str(step)),tokenizer=str(BASE/'student'),dtype='bfloat16',
           seed=42,max_model_len=3072,max_num_batched_tokens=32768,tensor_parallel_size=1,gpu_memory_utilization=.65)
params=SamplingParams(n=1,temperature=1.,top_p=1.,top_k=-1,repetition_penalty=1.,max_tokens=2048)
results=[]
for start in [0,64]:
    batch=bank[start:start+64]
    output=engine.generate([dict(prompt_token_ids=r['prompt']) for r in batch],params)
    for row,obj in zip(batch,output,strict=True):
        assert list(obj.prompt_token_ids)==row['prompt'] and len(obj.outputs)==1
        ans=list(obj.outputs[0].token_ids)
        assert 0<len(ans)<=2048
        results.append(dict(**row,answer=ans,finish=obj.outputs[0].finish_reason))
save(WORK/f'rollouts-{step}.json',results)

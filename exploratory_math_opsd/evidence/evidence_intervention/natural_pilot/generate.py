import hashlib,json,sys
from pathlib import Path
import torch
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data/ForkAudit/math-opsd')
BASE=ROOT/'models/Qwen3-1.7B'
def sha(path):
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(path.read_bytes()).hexdigest()
def prompts():
    cases=json.loads((HERE.parent/'cases.json').read_text())
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    lead=tok.apply_chat_template([dict(role='user',content='Continue the reasoning from the current work below.')],tokenize=False,add_generation_prompt=True,enable_thinking=True)
    if not lead.rstrip().endswith('<think>'):lead+='<think>\n'
    out=[]
    for c in cases:
        if c['id']%25>=5:continue
        for pol in ('support','refute'):
            for shown in (False,True):
                s=(f"Preliminary constraints: x is an integer from 1 to 99.\nCurrent candidate: x = {c['x']}.\n"
                   f"Final constraint: {c['expr']} {c['op']} {c[pol]}.\n")
                if shown:s+=f"Calculation at x = {c['x']}: {c['expr'].replace('x',str(c['x']))} = {c['value']}.\n"
                out.append(dict(id=c['id'],polarity=pol,shown=shown,prompt=lead+s))
    assert len(out)==80 and len(set(v['prompt'] for v in out))==80
    return out
def main(name):
    entries=prompts(); request=None; digest=None
    if name!='B':
        k=name.split('@')[1]
        ck=ROOT/'run'/('R' if k=='100' else 'R-extension')/('checkpoint-'+k)
        digest=sha(ck/'adapter_model.safetensors')
        assert digest==json.loads((HERE.parent/'identity.json').read_text())['adapters'][k]
        assert json.loads((ck/'trainer_state.json').read_text())['global_step']==int(k)
        request=LoRARequest(name,1,str(ck))
    llm=LLM(model=str(BASE),enable_lora=request is not None,max_lora_rank=64,enforce_eager=True,
            gpu_memory_utilization=.45,max_model_len=2048,tensor_parallel_size=1)
    if request:
        llm.llm_engine.add_lora(request)
        assert request.lora_int_id in llm.llm_engine.list_loras()
    outputs=llm.generate([v['prompt'] for v in entries],SamplingParams(temperature=0,max_tokens=256,seed=1001),lora_request=request)
    assert len(outputs)==80
    for item,result in zip(entries,outputs):
        assert result.prompt==item['prompt']
        seq,=result.outputs
        item.update(text=seq.text,n=len(seq.token_ids),reason=seq.finish_reason,adapter=digest,model=name)
    (HERE/f'raw-{name}.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])

"""Compare single-device execution with the historical multiprocessing executor."""
from contextlib import contextmanager
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


@contextmanager
def executor(official, backend):
    original = official.LLM

    def create(**kwargs):
        assert kwargs['tensor_parallel_size'] == 1 and kwargs['distributed_executor_backend'] == 'mp'
        kwargs['distributed_executor_backend'] = backend
        return original(**kwargs)

    with patch.object(official, 'LLM', create):
        yield


def benchmark(backend):
    from expand import pilot
    import evaluate_math as official
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    ck = pilot.ROOT / 'run/R-extension/checkpoint-200'
    receipt = pilot.read(pilot.ROOT/'run/evaluation/R-extension@200/aime24/1001.receipt.json')
    assert pilot.sha(ck/'adapter_model.safetensors') == receipt['adapter_sha256']
    with executor(official, backend):
        llm, _ = official.load_vllm_model(str(pilot.BASE),str(ck),gpu_memory_utilization=.90,
                                          tensor_parallel_size=1,max_model_len=40960,enable_thinking=True)
    req = LoRARequest('checkpoint_lora',1,str(ck))
    llm.llm_engine.add_lora(req)
    assert 1 in llm.llm_engine.list_loras()
    records = pilot.read(HERE/'prefixes.json')['records'][::32][:6]
    inputs = [dict(prompt_token_ids=r['prompt_ids']+r['prefix_ids']) for r in records for _ in range(2)]
    times, hashes = [], []
    for length in (32, 512, 512):
        configs = [SamplingParams(n=1, seed=2002 if i%2==0 else 3003,temperature=1.,top_p=.95,top_k=-1,
                                  min_p=0.,max_tokens=length,ignore_eos=True) for i in range(len(inputs))]
        start = time.monotonic()
        out = llm.generate(inputs, configs, lora_request=req, use_tqdm=False)
        elapsed = time.monotonic()-start
        ids = [list(o.outputs[0].token_ids) for o in out]
        assert all(len(s)==length for s in ids)
        if length==512:
            times.append(elapsed)
            hashes.append(hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    pilot.put(HERE/f'speed-{backend}.json',dict(tokens_per_second=2*len(inputs)*512/sum(times),
              elapsed_seconds=times, output_hashes=hashes, adapter_sha256=receipt['adapter_sha256']))


def choose(model, lane):
    files = [HERE/f'speed-{b}.json' for b in ('mp','uni')]
    if model == 'R-extension@200':
        backend = ('mp','uni')[lane]
        if not files[lane].exists():
            try:
                subprocess.run([sys.executable,__file__,backend],check=True,timeout=240)
            except (subprocess.SubprocessError,OSError) as exc:
                tmp=files[lane].with_suffix('.pending')
                tmp.write_text(json.dumps(dict(error=str(exc))))
                tmp.replace(files[lane])
        deadline = time.monotonic()+250
        while not all(p.exists() for p in files) and time.monotonic()<deadline:
            time.sleep(1)
    choice = 'mp'
    if all(p.exists() for p in files):
        a,b = [json.loads(p.read_text()) for p in files]
        if ('error' not in a and 'error' not in b and len(set(a['output_hashes']+b['output_hashes']))==1
                and a['adapter_sha256']==b['adapter_sha256'] and b['tokens_per_second']>1.03*a['tokens_per_second']):
            choice='uni'
    print(f'{model} lane={lane} decode executor={choice}',flush=True)
    return choice


if __name__=='__main__':
    benchmark(sys.argv[1])

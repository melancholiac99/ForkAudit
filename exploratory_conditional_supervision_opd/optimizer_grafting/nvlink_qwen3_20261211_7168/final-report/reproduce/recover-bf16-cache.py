"""Recover local inference exports from durable FP32 safetensors."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parent
CACHE = Path('/root/localstorage/forkaudit/aime-7168')
ARMS = ('adam', 'graft')


def checkpoint_tensors(directory):
    index = json.loads((directory/'model.safetensors.index.json').read_text())['weight_map']
    observed = set()
    for shard in sorted(set(index.values())):
        with safe_open(directory/shard, framework='pt', device='cpu') as f:
            for key in f.keys():
                assert index[key] == shard and key not in observed
                tensor = f.get_tensor(key)
                assert tensor.dtype == torch.float32
                observed.add(key)
                yield key, tensor.to(torch.bfloat16)
    assert observed == set(index)


def verify_reference(arm):
    directory = ROOT/'eval-step10'
    with safe_open(directory/arm/'model.safetensors', framework='pt', device='cpu') as original:
        seen = set()
        for key, bf16 in checkpoint_tensors(directory/f'{arm}-fp32'):
            known = original.get_tensor(key)
            assert known.dtype == torch.bfloat16
            assert known.shape == bf16.shape and torch.equal(known.view(torch.int16), bf16.view(torch.int16)), key
            seen.add(key)
        assert seen == set(original.keys())
    print('matched original BF16 export tensor by tensor', arm, len(seen), flush=True)
    return seen


def export(step, arm, expected):
    source = ROOT/f'eval-step{step}'/f'{arm}-fp32'
    target = CACHE/f'step{step}'/arm
    if (target/'.complete').is_file():
        return
    target.mkdir(parents=True, exist_ok=True)
    state = dict(checkpoint_tensors(source))
    assert set(state) == expected
    output = target/'model.safetensors'
    temporary = target/'model.partial'
    save_file(state, temporary, metadata={'format': 'pt'})
    temporary.replace(output)
    del state

    for path in source.iterdir():
        if path.is_file() and not path.name.startswith('model'):
            shutil.copy2(path, target/path.name)
    config = json.loads((target/'config.json').read_text())
    config['dtype'] = 'bfloat16'
    (target/'config.json').write_text(json.dumps(config, indent=2)+'\n')

    with output.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    (target/'.complete').write_text(digest+'\n')
    assert (ROOT/f'eval-step{step}'/arm/'model.safetensors').is_file()
    print('recovered BF16 export', step, arm, digest, flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        expected = dict(zip(ARMS, pool.map(verify_reference, ARMS), strict=True))
        jobs = [pool.submit(export, step, arm, expected[arm]) for step in (25, 50) for arm in ARMS]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()

"""Warm the offline replay files while the AIME workers are decoding."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from replay import ASSETS, CACHE, WORLD


def copy(job):
    name, source = job
    final = CACHE / name
    if (final / '.complete').is_file():
        return
    with tempfile.TemporaryDirectory(dir=CACHE, prefix=f'.{name}.') as temp:
        staged = Path(temp) / name
        staged.mkdir()
        digests = {}
        index = json.loads((source / 'model.safetensors.index.json').read_text())
        required = set(index['weight_map'].values())
        for path in sorted(source.iterdir()):
            if not path.is_file() or (path.suffix == '.safetensors' and path.name not in required) or path.suffix in ('.part', '.log'):
                continue
            target = staged / path.name
            digest = hashlib.sha256()
            with path.open('rb') as incoming, target.open('wb') as outgoing:
                while block := incoming.read(8 << 20):
                    outgoing.write(block)
                    digest.update(block)
            with target.open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest.hexdigest()
            digests[path.name] = digest.hexdigest()
        assert required.issubset(digests)
        (staged / '.complete').write_text(json.dumps(digests, sort_keys=True) + '\n')
        staged.rename(final)
    print(name, 'verified on NVMe', flush=True)


def read_checkpoint(path):
    with path.open('rb') as stream:
        shutil.copyfileobj(stream, DISCARD, 8 << 20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    items = [(name, ASSETS / name) for name in ('Qwen3-1.7B-boot', 'Qwen3-4B-Non-Thinking-RL-Math-Step500')]
    targets = [(arm, k) for k in (10, 25, 50) for arm in ('adam', 'graft')]
    items.extend((f'{arm}-{k}-fp32', args.run / f'eval-step{k}' / f'{arm}-fp32') for arm, k in targets)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(copy, items):
            pass
        paths = [args.run / f'{arm}-{10 if k == 10 else 50}' / 'checkpoints' / f'global_step_{k}' /
                 'actor' / f'optim_world_size_{WORLD}_rank_{rank}.pt' for arm, k in targets for rank in range(WORLD)]
        with open('/dev/null', 'wb', buffering=0) as DISCARD:
            for _ in pool.map(read_checkpoint, paths):
                pass
    print('Optimizer files read sequentially', flush=True)

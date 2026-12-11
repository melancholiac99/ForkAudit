"""Make exact FP32 and derived BF16 inference exports from the native training checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from restore_weights import checkpoint_tensors

ROOT = Path(__file__).resolve().parent
VENDOR = Path('/root/data/forkaudit/src/opd-reference-fast/vendor/.build/verl-full')
NVME = Path('/root/localstorage/forkaudit/aime-2048-momentum')


def files_match(directory):
    path = directory/'model.safetensors'
    if not path.is_file() or not (directory/'.complete').is_file():
        return False
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest() == (directory/'.complete').read_text().strip()


def export(step):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    arm = 'momentum'
    CACHE = NVME / f'step{step}'
    trained = ROOT/'momentum-50'
    checkpoint = trained/'checkpoints'/f'global_step_{step}'
    assert (checkpoint/'data.pt').stat().st_size > 0
    source = checkpoint/'actor'
    destination = ROOT/f'eval-step{step}'
    fp32 = destination/f'{arm}-fp32'
    bf16 = destination/arm
    if not fp32.is_dir():
        with TemporaryDirectory(dir=destination, prefix=f'.{arm}-export-') as folder:
            temp = Path(folder)
            shutil.copytree(VENDOR/'verl', temp/'verl', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            merger = temp/'verl/model_merger'
            f = merger/'fsdp_model_merger.py'
            text = f.read_text()
            assert text.count('.bfloat16()') == 2
            f.write_text(text.replace('.bfloat16()', '.float()'))
            f = merger/'base_model_merger.py'
            text = f.read_text()
            assert text.count('torch_dtype=torch.bfloat16') == 1
            f.write_text(text.replace('torch_dtype=torch.bfloat16', 'torch_dtype=torch.float32'))
            target = temp/'fp32'
            env = dict(os.environ, PYTHONPATH=str(temp), CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            subprocess.run([sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
                            '--local_dir', str(source), '--target_dir', str(target)], env=env, check=True)
            assert (target/'model.safetensors.index.json').is_file()
            target.rename(fp32)
    if not files_match(bf16):
        assert not bf16.exists(), f'Incomplete BF16 destination requires inspection: {bf16}'
        with TemporaryDirectory(dir=destination, prefix=f'.{arm}-bf16-') as folder:
            temp = Path(folder)/'bf16'
            temp.mkdir()
            state = dict(checkpoint_tensors(fp32))
            assert len(state) == 311
            for path in fp32.iterdir():
                if path.is_file() and not path.name.startswith('model'):
                    shutil.copy2(path, temp/path.name)
            config = json.loads((temp/'config.json').read_text())
            assert config['tie_word_embeddings']
            config['dtype'] = 'bfloat16'
            (temp/'config.json').write_text(json.dumps(config, indent=2)+'\n')
            output = temp/'model.safetensors'
            save_file(state, output, metadata={'format':'pt'})
            with safe_open(output, framework='pt', device='cpu') as handle:
                assert set(handle.keys()) == set(state) and len(handle.keys()) == 311
            with output.open('rb') as stream:
                (temp/'.complete').write_text(hashlib.file_digest(stream, 'sha256').hexdigest()+'\n')
            temp.rename(bf16)
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE/arm
    if not files_match(cached):
        assert not cached.exists(), f'Incomplete local cache requires inspection: {cached}'
        with TemporaryDirectory(dir=CACHE, prefix=f'.{arm}-') as folder:
            temp = Path(folder)/arm
            shutil.copytree(bf16,temp)
            assert files_match(temp)
            temp.rename(cached)
    print(f'{arm}: validated FP32 and BF16 step {step} inference exports',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', type=int, choices=(10,25,50))
    export(parser.parse_args().step)

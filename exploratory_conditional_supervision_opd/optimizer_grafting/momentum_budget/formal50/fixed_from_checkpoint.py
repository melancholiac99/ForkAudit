"""Score a saved checkpoint on CPU while AIME uses the original export on GPU."""
import os
import sys
import tempfile
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
import evaluate as pilot

step = int(sys.argv[1])
assert step in (10, 25, 50)
source = pilot.root
with tempfile.TemporaryDirectory(prefix=f'fixed-{step}-', dir=source) as temporary:
    work = Path(temporary)
    for name in ('backend', 'checkpoints'):
        (work/name).symlink_to(source/name, target_is_directory=True)
    torch.set_num_threads(4)
    pilot.prepare_export(work, step)
    pilot.root = work
    pilot.fixed(step)
    (work/f'fixed{step}.json').replace(source/f'fixed{step}.json')

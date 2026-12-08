"""Resume from the completed frozen and training stages."""
import os
from pathlib import Path
import subprocess
import sys

from runtime_common import HERE, ROOT


def run(name, *args, **env):
    subprocess.run([sys.executable,HERE/name,*args], env=dict(os.environ, **env), check=True)


def main():
    for stage in ('base','A25'):
        if not (HERE/f'local_{stage}.json').is_file():
            run('local.py',stage)
        if not (HERE/f'frozen_{stage}.json').is_file():
            run('freeze.py',stage)
    for arm, directory in [('Direct-1','/dev/shm'),('Functional-1','/run/user/0')]:
        if not (ROOT/arm/'verified.json').exists():
            run('training.py',arm,SPARSE_CHECKPOINT_ROOT=str(Path(directory)/'sparse-opd-checkpoints'))
    run('evaluate.py',OPENBLAS_NUM_THREADS='2')
    run('report.py')
    run('publish.py')


if __name__=='__main__':
    main()

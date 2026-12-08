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
    def train(arm, directory):
        if not (ROOT/arm/'verified.json').exists():
            run('training.py',arm,SPARSE_CHECKPOINT_ROOT=str(Path(directory)/'sparse-opd-checkpoints'))
    train('Direct-1','/dev/shm')
    with subprocess.Popen([sys.executable,HERE/'evaluate.py','--export','Direct-1'],
                          env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')) as exporter:
        train('Functional-1','/run/user/0')
        if exporter.wait():
            raise RuntimeError('Direct-1 weight export failed')
    run('evaluate.py',OPENBLAS_NUM_THREADS='2')
    run('report.py')
    run('publish.py')


if __name__=='__main__':
    main()

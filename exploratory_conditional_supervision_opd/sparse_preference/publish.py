"""Publish this experiment alone from the remote credit-grok tree, preserving the local index."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from runtime_common import HERE

REPO = HERE.parents[1]
PREFIX = HERE.relative_to(REPO)


def git(*args, env=None):
    return subprocess.check_output(['git','-C',str(REPO),*args],env=env,text=True).strip()


def main():
    for name in ('REPORT.md','frozen_base.json','frozen_A25.json','panel_results.json','task_results.json',
                 'local_base.json','local_A25.json','run_hashes.json'):
        assert (HERE/name).is_file()
    for arm in ('Direct-1','Functional-1'):
        assert len(json.loads((HERE/'logs'/arm/'driver.json').read_text()))==50
    with tempfile.TemporaryDirectory() as tmp:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/'index'))
        git('fetch','origin','refs/heads/credit-grok')
        parent=git('rev-parse','FETCH_HEAD')
        git('read-tree',parent,env=env)
        shared = 'exploratory_selfrl_opd/benchmark.py'
        git('add','--',str(PREFIX),shared,env=env)
        tree=git('write-tree',env=env)
        if tree==git('rev-parse',parent+'^{tree}'):
            commit=parent
        else:
            files=git('diff','--cached','--name-only',parent,env=env).splitlines()
            assert files and all((f == shared or Path(f).is_relative_to(PREFIX)) and Path(f).suffix in
                {'.md','.py','.json','.npz'} for f in files)
            commit=git('-c','user.name=Codex','-c','user.email=codex@users.noreply.github.com','commit-tree',tree,'-p',parent,'-m','Measure candidate preference transfer with one teacher score per position',env=env)
            git('push','origin',commit+':refs/heads/credit-grok')
        assert git('ls-remote','origin','refs/heads/credit-grok').split()[0]==commit
        print(f'https://github.com/melancholiac99/ForkAudit/blob/{commit}/{PREFIX}/REPORT.md',flush=True)


if __name__=='__main__':
    main()

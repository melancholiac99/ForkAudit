"""Publish named artifacts without staging unrelated work."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
sys.path.insert(0, '/mnt/data3/ForkAudit')
from retained_publish import publish


def milestone(directory, message, files):
    directory = Path(directory).resolve()
    repo = Path(subprocess.check_output(['git','-C',directory,'rev-parse','--show-toplevel'],text=True).strip())
    prefix = str(directory.relative_to(repo))
    assert files and all(Path(f).name == f and (directory/f).is_file() for f in files)
    env = dict(os.environ, GIT_AUTHOR_NAME='ForkAudit', GIT_AUTHOR_EMAIL='forkaudit@localhost',
               GIT_COMMITTER_NAME='ForkAudit', GIT_COMMITTER_EMAIL='forkaudit@localhost')
    with open('/mnt/data3/ForkAudit/fc-milestones.lock','a') as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX)
        env['GIT_INDEX_FILE'] = tmp+'/index'
        def git(*args):
            return subprocess.check_output(['git','-C',repo,*args],env=env,text=True).strip()
        for attempt in range(5):
            try:
                git('fetch','-q','origin','credit-grok')
                parent=git('rev-parse','FETCH_HEAD')
                git('read-tree',parent)
                for name in files:
                    obj=git('hash-object','-w',str(directory/name))
                    git('update-index','--add','--cacheinfo','100644',obj,prefix+'/'+name)
                tree=git('write-tree')
                if tree==git('rev-parse',parent+'^{tree}'): return
                commit=git('commit-tree',tree,'-p',parent,'-m',message)
                print(message,publish(repo,commit,prefix),flush=True)
                return
            except Exception:
                if attempt==4: raise
                time.sleep(10)


if __name__=='__main__':
    milestone(Path.cwd(),sys.argv[1],sys.argv[2:])

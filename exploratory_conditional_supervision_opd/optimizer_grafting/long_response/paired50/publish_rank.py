"""Release verified borrowed-rank result without waiting for batch128."""
import json
import os
import tempfile
import time
import numpy as np
from deliver import BATCH, ROOT, REPO, read, sha, git

raw=ROOT/'batch-scale-v1'
prior=ROOT/'training-publication.json'
while not (prior.is_file() and (raw/'rank_transfer.json').is_file()):
    time.sleep(15)
r=read(raw/'rank_transfer.json'); panel=read(ROOT/'8192/panel.json')
assert [v['qid'] for v in panel]==r['qids'] and len(panel)==32
length=np.array([len(v['answer']) for v in panel]); np.testing.assert_array_equal(length,r['held_lengths'])
draw=np.random.default_rng(7128).integers(32,size=(10000,32))
for fold in ('A','B','mean'):
    def vals(arm):
        return np.mean([r['rows'][f+'_'+arm] for f in ('AB' if fold=='mean' else fold)],axis=0)
    for a,b,k in [('borrow','random','borrow_minus_random'),('graft','random','original_minus_random'),('borrow','graft','borrow_minus_original')]:
        d=vals(a)-vals(b)
        np.testing.assert_allclose(r['contrasts'][fold][k],[d.sum()/length.sum(),*np.percentile(d[draw].sum(axis=1)/length[draw].sum(axis=1),[2.5,97.5])])
(BATCH/'rank_transfer.json').write_bytes((raw/'rank_transfer.json').read_bytes())
c=r['contrasts']['mean']
(BATCH/'RANK_REPORT.md').write_text(f"""# Does magnitude order transfer across prompts?

Two disjoint 64-question gradient batches swap rankings and share 32 held-out Base trajectories.
The contrasts below average swaps before paired question bootstrap. They are conditional on this split.

- Borrowed minus random: {c['borrow_minus_random']} (estimate, 95% interval).
- Borrowed minus original: {c['borrow_minus_original']}.
- Recovery of the original-minus-random gap: {c['recovery']}.

[Protocol](PROTOCOL.md) · [Per-prompt outcomes and block audits](rank_transfer.json).
""")
paths=[str((BATCH/f).relative_to(REPO)) for f in ['PROTOCOL.md','panel.py','queue.sh','replay.py','rank_transfer.py','test_rank.py','RANK_REPORT.md','rank_transfer.json']]
with tempfile.TemporaryDirectory() as t:
    env=dict(os.environ,GIT_INDEX_FILE=t+'/index')
    git('fetch','origin','refs/heads/credit-grok'); p=git('rev-parse','FETCH_HEAD')
    assert not git('diff','--name-only',read(prior)['commit'],p,'--',*paths)
    git('read-tree',p,env=env);git('add','-f','--',*paths,env=env)
    c=git('commit-tree',git('write-tree',env=env),'-p',p,'-m','Report cross-batch transfer of parameter magnitude rankings')
    git('push','origin',c+':refs/heads/credit-grok')
    assert git('ls-remote','origin','refs/heads/credit-grok').split()[0]==c
    (ROOT/'rank-publication.json').write_text(json.dumps(dict(commit=c,report=paths[-2])))

"""Equal-question means and paired question bootstrap intervals."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def summarize():
    probe = json.loads((HERE/'probe.json').read_text())
    records = probe['records']
    assert len({r['q'] for r in records}) == len(records) == 63
    assert sum(r['positions'] for r in records) == 319
    assert sum(len(r['pairs']) for r in records) == 665
    for r in records:
        assert all(abs(a['kl']-probe['target_kl']) < 1e-10 for a in r['arms'].values())
    rng = np.random.default_rng(42)
    draw = rng.integers(len(records),size=(10000,len(records)))
    out = {}
    for metric in ('margin', 'positive_fraction'):
        scores = {}
        for arm in ('graft','full','row'):
            per_question = []
            for r in records:
                x = np.array(r['arms'][arm]['margin'])
                assert np.isfinite(x).all()
                per_question.append(np.mean(x if metric=='margin' else x>0))
            scores[arm] = np.array(per_question)
        for a,b in [('full','graft'),('row','full'),('row','graft')]:
            scores[a+'-'+b] = scores[a]-scores[b]
        out[metric] = {k:dict(mean=float(v.mean()), ci=np.quantile(v[draw].mean(1),[.025,.975]).tolist()) for k,v in scores.items()}
    return out


if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(summarize(), indent=2)+'\n')

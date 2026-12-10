from pathlib import Path
import numpy as np,json
h=Path(__file__).resolve().parent
used=set(json.loads((h.parent/'long_budget/manifest.json').read_text())['ids'])
used.update(r['id'] for r in json.loads((h.parent/'task.json').read_text())['base']['rows'])
assert len(used)==96
ids=np.random.default_rng(20261213).choice(sorted(set(range(500))-used),32,replace=False).tolist()
(h/'manifest.json').write_text(json.dumps(dict(ids=ids,seed=20261213,budget=16384,excluded_ids=sorted(used))))

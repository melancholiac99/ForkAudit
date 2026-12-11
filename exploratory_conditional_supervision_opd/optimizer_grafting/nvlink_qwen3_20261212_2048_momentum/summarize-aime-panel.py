import json
from pathlib import Path
import sys

from metrics import panel

folder = Path(sys.argv[1])
values, _, _ = panel(folder, sys.argv[2] if len(sys.argv) > 2 else 'momentum')
assert values['total'] == 720
out = folder/'aime-results.json'
tmp = out.with_suffix('.writing')
tmp.write_text(json.dumps(values,indent=2,allow_nan=False)+'\n')
tmp.replace(out)
print(folder.name,values['correct'],values['total'],flush=True)

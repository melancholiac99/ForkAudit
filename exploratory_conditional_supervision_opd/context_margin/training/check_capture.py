"""Dry run both channels on the authentic training capture using CPU only."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import torch
from channel import apply

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'sparse_preference'))
from frozen_data import load

b=load('base')
res={}
for arm in ('Mean','Difference'):
    out,metrics=apply(SimpleNamespace(batch=b),1,arm)
    assert out.isfinite().all() and not out[~b['response_mask'].bool()].any()
    res[arm]=metrics
assert res['Mean']['margin/pairs']==res['Difference']['margin/pairs']
(here/'capture_check.json').write_text(json.dumps(res,indent=2)+'\n')

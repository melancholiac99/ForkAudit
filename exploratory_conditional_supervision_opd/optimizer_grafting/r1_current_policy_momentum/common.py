from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
TRAIN=Path.home()/'.local/share/ForkAudit/momentum-formal50'
WORK=Path('/mnt/data5/ForkAudit/r1-current-policy-momentum')
BASE=Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd')
def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

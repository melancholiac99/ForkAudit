import hashlib
import sys
from common import BASE, HERE, TRAIN, WORK, json
sys.path.insert(0,str(HERE.parent/'long_response/paired50'))
from run import prepare_export
step=int(sys.argv[1])
WORK.mkdir(exist_ok=True)
for name in ('checkpoints','backend'):
    if not (WORK/name).exists():
        try: (WORK/name).symlink_to(TRAIN/name)
        except FileExistsError: pass
prepare_export(WORK,step)
receipt=json.loads((HERE.parent/'momentum_budget/formal50/aime_receipts.json').read_text())[f'{step}/aime24/0']
assert json.loads((WORK/f'export/{step}/verified.json').read_text())==receipt['weight_files']

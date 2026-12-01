import json
import time
from train import ARMS, HERE, WORK
from publish import milestone

arm, = ARMS
source = WORK/arm/'windows.jsonl'
archive = HERE/'windows.jsonl'
for step in (1,*range(25,201,25)):
    while True:
        lines=source.read_text().splitlines() if source.exists() else []
        rows=[json.loads(line) for line in lines if line.endswith('}')]
        kept=[row for row in rows if row['step']<=step]
        if kept and kept[-1]['step']==step: break
        time.sleep(5)
    archive.write_text(''.join(json.dumps(row)+'\n' for row in kept))
    milestone(HERE,f'Record FC-OPD-FKL window through update {step}',[archive.name])

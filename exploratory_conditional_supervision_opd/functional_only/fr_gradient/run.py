import json
import math
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOL = Path('/mnt/data3/ForkAudit/fork-branched-opd')
BASE = VOL / 'selfrl-opd'
for stage in ('base', 'A25'):
    source = VOL / 'functional-only' / stage
    run = VOL / 'fr-gradient' / stage
    run.mkdir(parents=True, exist_ok=True)
    if (HERE / f'{stage}.json').exists():
        continue
    backend = run / 'backend'
    shutil.copytree(source/'backend', backend, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    for path in (backend/'verl/trainer/ppo/ray_trainer.py', backend/'verl/workers/actor/dp_actor.py'):
        code = path.read_text()
        assert str(source) in code
        path.write_text(code.replace(str(source), str(run)))
    shutil.copy2(HERE/'diagnostic.py', backend/'diagnostic.py')
    shutil.copy2(source/'expected_batch.json', run/'expected_batch.json')
    short = Path('/tmp') / ('frg-' + stage)
    if not short.exists():
        short.symlink_to(run)
    assert short.resolve() == run and not (run/'pairs.jsonl').exists()
    args = [x.replace(str(source), str(run)).replace('/tmp/func-'+stage, str(short))
            for x in json.loads((source/'argv.json').read_text())]
    env = dict(os.environ, PYTHONPATH=str(backend)+':'+str(Path(args[1]).parent),
               HF_HUB_OFFLINE='1', WANDB_MODE='disabled', OPD_MIN_FREE_GB='0.25',
               VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'), TMPDIR=str(BASE/'tmp'),
               XDG_CACHE_HOME=str(BASE/'cache'), HF_HOME=str(BASE/'hf-cache'))
    with (run/'launch.log').open('a') as log:
        subprocess.run(args, cwd=Path(args[1]).parents[2], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(line) for line in (run/'pairs.jsonl').read_text().splitlines()]
    assert [r['label'] for r in rows] == ['A','F','R']
    norms = {r['label']:math.sqrt(r['norm2']) for r in rows}
    pairs = {}
    for row in rows:
        name = row['label']
        for ref, stats in row['pairs'].items():
            distance = math.sqrt(stats['distance2'])
            pairs[name+'-'+ref] = dict(**stats, cosine=stats['dot']/(norms[name]*norms[ref]),
                                       distance=distance, error_over_A=distance/norms['A'])
    old = json.loads((source/'gradient.json').read_text())
    for actual, expected in [(norms['A'],old['reference_norm']), (pairs['F-A']['distance'],old['error_norm'])]:
        assert abs(actual/expected-1) < .002
    batch = json.loads((run/'batch.json').read_text())
    assert batch == json.loads((source/'expected_batch.json').read_text())
    (HERE/f'{stage}.json').write_text(json.dumps(dict(batch=batch, norms=norms, pairs=pairs),indent=2)+'\n')

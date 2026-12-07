"""Print only completed receipts and verified numerical outputs for this experiment."""
import json
from launch import ROOT

for stage in ('base','A25','smoke','formal'):
    run=ROOT/stage
    if not run.exists():
        continue
    print(stage,'verified' if (run/'verified.json').is_file() else 'started')
    if (run/'local.json').exists():
        print('removed_energy_fraction',json.loads((run/'local.json').read_text())['strata']['all']['removed_fraction'])
    if (run/'gradient.json').exists():
        print('relative_parameter_error',json.loads((run/'gradient.json').read_text())['relative_error'])
    if (run/'driver.jsonl').is_file():
        print('logged_updates',sum(1 for _ in (run/'driver.jsonl').open()))
print('evaluation receipts',len(list((ROOT/'evaluation').glob('*/*/*.receipt.json'))))

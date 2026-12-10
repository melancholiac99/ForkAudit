"""Regrade the selected output-head run and audit the matched 50-step AIME comparisons on CPU."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GRAFT = HERE.parents[3]
REPO = GRAFT.parents[1]
sys.path.insert(0, str(REPO/'exploratory_selfrl_opd'))
import benchmark
from transformers import AutoTokenizer

DATA = Path('/mnt/data5/ForkAudit')
CONTROLS = {
    'Grafting': (Path('/mnt/data4/ForkAudit/graft-A'), 'GraftA'),
    'Fusion+budget': (DATA/'gen2-training/budget', 'budget'),
    'Full Gram': (DATA/'head-full-gram/formal', 'formal'),
}
TASKS = ('aime24', 'aime25')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(folder, name, data):
    (folder/name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('row-graft', 'cap3'), default='row-graft')
    arm = parser.parse_args().arm
    cap = arm == 'cap3'
    label = 'Cap-3' if cap else 'Row-Graft'
    folder = HERE.parent/'cap3_evaluation' if cap else HERE
    root = DATA/arm/'formal'
    runs = {label: (root, 'formal'), **CONTROLS}
    assert read(root/'completed.json')['steps'] == 50
    assert int((root/'checkpoints/latest_checkpointed_iteration.txt').read_text()) == 50
    assert all((root/f'checkpoints/global_step_50/actor/model_world_size_2_rank_{i}.pt').stat().st_size for i in (0, 1))
    train, geometry = ([json.loads(x) for x in (root/f'{f}.jsonl').read_text().splitlines()]
                       for f in ('driver', 'geometry'))
    assert all([r['step'] for r in series] == list(range(1, 51)) for series in (train, geometry))
    for r in geometry:
        assert abs(r['actual_kl']-r['target_kl']) <= max(1e-13, 1.01e-5*r['target_kl'])
    implementation = (root/'backend/head_update.py').read_text()
    if cap:
        assert 'ridge=torch.maximum(c.diag().mean(),(spectrum[-1]-3*spectrum[0].clamp_min(0))/2)' in implementation
        assert 'assert ((spectrum[-1]+ridge)/(spectrum[0]+ridge)).item() <= 3.000001' in implementation
        assert 'revised=moment@inverse' in implementation
    else:
        assert 'row_direction(moment,moment@inverse)' in implementation
    grader_hash = sha(benchmark.GRADER)
    extract, grade = benchmark.graders()
    tok = AutoTokenizer.from_pretrained(root/'student', local_files_only=True)
    driver = read(root/'task_results.json')
    first = read(GRAFT/'training/per_question.json')
    mid = read(GRAFT/'gen2_training/per_question.json')
    full = read(GRAFT/'input_geometry/onpolicy/task_evaluation/results.json')
    weights = {name: sha(run/'export/model.safetensors') for name, (run, _) in runs.items()}
    assert len(set(weights.values())) == len(weights)
    assert read(root/'export/verified.json')['model.safetensors'] == weights[label]
    receipts, questions, totals = {}, {}, {}
    for task in TASKS:
        gold = benchmark.questions(task)
        assert len(gold) == 30
        prompts = [tok.apply_chat_template([dict(role='user', content=row['problem']+'\n\n'+benchmark.INSTRUCTION)],
                                           add_generation_prompt=True) for row in gold]
        assert len(set(map(tuple, prompts))) == 30
        questions[task] = [dict(question=q, prompt_sha256=hashlib.sha256(json.dumps(p).encode()).hexdigest(),
                                correct={}) for q,p in enumerate(prompts)]
        totals[task] = {}
        receipts[task] = {}
        for name, (run, arm) in runs.items():
            seen = {}
            receipts[task][name] = []
            for lane in range(4):
                path = run/f'evaluation/{arm}/{task}/{lane}.jsonl.gz'
                rec = read(path.with_suffix('.receipt.json'))
                assert rec['sha256'] == sha(path) and rec['grader_sha256'] == grader_hash
                assert Path(rec['model']).resolve() == (run/'export').resolve()
                assert rec['weight_files'] == {'model.safetensors': weights[name]}
                n = 0
                with gzip.open(path, 'rt') as stream:
                    for row in map(json.loads, stream):
                        q, k = row['question'], row['sample']
                        assert q % 4 == lane and (q, k) not in seen and row['seed'] == 1001+q
                        assert row['prompt_ids'] == prompts[q] and type(row['correct']) is bool
                        assert row['length'] == len(row['ids']) <= 38912
                        assert row['budget_accuracy']['38912'] == row['correct']
                        if name == label:
                            answer = extract(tok.decode(row['ids'], skip_special_tokens=True))
                            assert answer == row['answer'] and grade(answer, str(gold[q]['answer'])) == row['correct']
                        seen[q, k] = int(row['correct'])
                        n += 1
                assert n == rec['rows'] == 12*len(range(lane, 30, 4))
                receipts[task][name].append(dict(lane=lane, **rec))
            assert set(seen) == {(q,k) for q in range(30) for k in range(12)}
            counts = [sum(seen[q,k] for k in range(12)) for q in range(30)]
            expected = {label: driver[task]['per_question'],
                        'Full Gram': full['tasks'][task]['correct_by_question'],
                        'Grafting': [12*x[0] for x in first[task]['GraftA']],
                        'Fusion+budget': [12*x for x in mid[task]['budget']]}[name]
            np.testing.assert_allclose(counts, expected, atol=1e-12, rtol=0)
            totals[task][name] = sum(counts)
            for item, count in zip(questions[task], counts):
                item['correct'][name] = count
        assert totals[task][label] == driver[task]['correct'] and driver[task]['total'] == 360
    macro = {name: sum(totals[t][name] for t in TASKS)/720 for name in runs}
    assert macro[label] == driver['aime_macro']
    rng = np.random.default_rng(42)
    draws = {t: rng.integers(30, size=(10000,30)) for t in TASKS}
    paired = {}
    for name in list(runs)[1:]:
        samples = {}
        paired[name] = {}
        for t in TASKS:
            diff = np.array([q['correct'][label] - q['correct'][name] for q in questions[t]]) * (100/12)
            samples[t] = diff[draws[t]].mean(axis=1)
            paired[name][t] = [diff.mean(), *np.percentile(samples[t], [2.5, 97.5])]
        paired[name]['macro'] = [100*(macro[label]-macro[name]),
                                 *np.percentile((samples['aime24']+samples['aime25'])/2, [2.5, 97.5])]
    inputs = {f:sha(root/f) for f in ('argv.json','driver.jsonl','geometry.jsonl','completed.json','task_results.json','backend/head_update.py', 'backend/graft.py' if cap else 'backend/budgets.py')}
    save(folder, 'receipts.json', dict(shards=receipts, training_files_sha256=inputs))
    save(folder, 'per_question.json', questions)
    save(folder, 'results.json', dict(steps=50, correct=totals, aime_macro=macro, **{('cap3_minus_control_pp' if cap else 'row_minus_control_pp'): paired}))
    print(json.dumps(dict(correct=totals, macro=macro, paired=paired), indent=2))


if __name__ == '__main__':
    main()

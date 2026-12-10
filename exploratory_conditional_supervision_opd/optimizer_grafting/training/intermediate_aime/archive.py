"""Verify long AIME shards and compare matched post-update checkpoints on CPU."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'exploratory_selfrl_opd'))
import benchmark

MID = Path('/mnt/data5/ForkAudit/first-generation-aime')
GRAFT = Path('/mnt/data4/ForkAudit/graft-A')
SHORT = Path('/mnt/data3/ForkAudit/fork-branched-opd/short-prefix-opd')
ARMS = {
    'G10': (MID/'10', '10', 'export'), 'G25': (MID/'25', '25', 'export'),
    'Adam50': (SHORT, 'short50', 'export50'), 'G50': (GRAFT, 'GraftA', 'export'),
}
YEARS = ('aime24', 'aime25')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    historical = read(HERE.parent/'per_question.json')
    driver = read(MID/'results.json')
    tokenizer = AutoTokenizer.from_pretrained(GRAFT/'student', local_files_only=True)
    extract, grade = benchmark.graders()
    grader = sha(benchmark.GRADER)
    weights, stamps, counts, receipts, prompt_hashes = {}, {}, {}, {}, {}
    for arm, (root, label, export) in ARMS.items():
        path = root/export/'model.safetensors'
        if arm == 'Adam50':
            weights[arm] = read(SHORT/'merge_receipt.json')[str(path)]
            if path.exists():
                assert sha(path) == weights[arm]
        else:
            weights[arm] = sha(path)
        if arm in ('G10', 'G25'):
            stamps[arm] = read(root/'verified.json')
            assert stamps[arm] == dict(step=int(label), field='graft', sha256=weights[arm])
            assert read(root/'task_results.json') == driver[label]
    assert len(set(weights.values())) == 4
    for year in YEARS:
        qs = benchmark.questions(year)
        prompts = [tokenizer.apply_chat_template([dict(role='user', content=q['problem']+'\n\n'+benchmark.INSTRUCTION)],
                                                  add_generation_prompt=True) for q in qs]
        assert len(set(map(tuple, prompts))) == len(qs) == 30
        prompt_hashes[year] = [hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts]
        counts[year], receipts[year] = {}, {}
        for arm, (root, label, export) in ARMS.items():
            marks = {}
            receipts[year][arm] = []
            for lane in range(4):
                shard = root/'evaluation'/label/year/f'{lane}.jsonl.gz'
                rec = read(shard.with_suffix('.receipt.json'))
                assert sha(shard) == rec['sha256'] and grader == rec['grader_sha256']
                assert rec['weight_files'] == {'model.safetensors': weights[arm]}
                assert Path(rec['model']).resolve() == (root/export).resolve()
                n = 0
                with gzip.open(shard, 'rt') as stream:
                    for row in map(json.loads, stream):
                        q, j = row['question'], row['sample']
                        assert q % 4 == lane and (q,j) not in marks and row['seed'] == 1001+q
                        assert row['prompt_ids'] == prompts[q] and type(row['correct']) is bool
                        assert len(row['ids']) == row['length'] <= 38912
                        assert row['budget_accuracy']['38912'] == row['correct']
                        if arm in ('G10', 'G25'):
                            ans = extract(tokenizer.decode(row['ids'], skip_special_tokens=True))
                            assert row['answer'] == ans and grade(ans, str(qs[q]['answer'])) == row['correct']
                        marks[q,j] = int(row['correct'])
                        n += 1
                assert n == rec['rows'] == 12*len(range(lane, 30, 4))
                receipts[year][arm].append(dict(lane=lane, **rec))
            assert set(marks) == {(q,j) for q in range(30) for j in range(12)}
            values = [sum(marks[q,j] for j in range(12)) for q in range(30)]
            if arm in ('G10', 'G25'):
                assert driver[label][year] == dict(correct=sum(values), total=360, per_question=values)
            else:
                key = 'A' if arm == 'Adam50' else 'GraftA'
                np.testing.assert_allclose(values, [12*r[0] for r in historical[year][key]], atol=1e-12, rtol=0)
            counts[year][arm] = values
    totals = {a: {y: sum(counts[y][a]) for y in YEARS} for a in ARMS}
    macro = {a: sum(t.values())/720 for a,t in totals.items()}
    for a in ('G10','G25'):
        assert macro[a] == driver[ARMS[a][1]]['aime_macro']
    rng = np.random.default_rng(42)
    indices = {y:rng.integers(30, size=(10000,30)) for y in YEARS}
    paired = {}
    for a,b in [('G10','Adam50'),('G25','Adam50'),('G10','G50'),('G25','G50'),('G25','G10')]:
        values = {}
        samples = []
        for y in YEARS:
            d = np.subtract(counts[y][a], counts[y][b]) * (100/12)
            draws = d[indices[y]].mean(axis=1)
            values[y] = [d.mean(), *np.percentile(draws, [2.5,97.5])]
            samples.append(draws)
        values['macro'] = [100*(macro[a]-macro[b]), *np.percentile(np.mean(samples,axis=0), [2.5,97.5])]
        paired[a+'-'+b] = values
    save('per_question.json', dict(questions=list(range(30)), prompt_sha256=prompt_hashes, correct=counts))
    save('receipts.json', dict(snapshot_exports=stamps, weights=weights, shards=receipts,
                               historical_per_question_sha256=sha(HERE.parent/'per_question.json'),
                               adam_merge_receipt_sha256=sha(SHORT/'merge_receipt.json')))
    save('results.json', dict(correct=totals, macro=macro, paired_delta_pp=paired))
    print(json.dumps(paired), flush=True)


if __name__ == '__main__':
    main()

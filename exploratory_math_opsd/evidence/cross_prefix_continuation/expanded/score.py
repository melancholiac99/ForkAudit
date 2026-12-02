"""Grade every completion, then resample complete questions jointly across cells."""
import gzip
import json
import subprocess
import sys
from statistics import mean

from expand import HERE, SEEDS, np, pilot, scoring


def main(r100_only=False):
    models = (pilot.MODELS[0],) if r100_only else pilot.MODELS
    tok = pilot.AutoTokenizer.from_pretrained(pilot.BASE, local_files_only=True)
    metric = pilot.grader()
    prefixes = {r['id']: r for r in pilot.read(HERE/'prefixes.json')['records']}
    # Store byte-exact manifest chunks within the GitHub connector upload limit.
    manifest_parts = []
    with (HERE/'prefixes.json').open('rb') as stream:
        while block := stream.read(800_000):
            name = f'prefixes.json.part{len(manifest_parts):03}.gz'
            (HERE/name).write_bytes(gzip.compress(block, mtime=0))
            manifest_parts.append(name)
    rows = []
    seen = set()
    parts = sorted(path for m in models for path in HERE.glob(f'{m}-*-*.jsonl.gz'))
    for path in parts:
        with gzip.open(path, 'rt') as f:
            for line in f:
                row = json.loads(line)
                key = (row['id'], row['model'], row['seed'])
                assert key not in seen
                seen.add(key)
                r = prefixes[row['id']]
                assert row['input_hash'] == r['input_hash']
                text = r['prefix'] + row['suffix']
                events, _ = metric.events(text, range(1, len(text)+1), r['gold'])
                hits = [i for i, _, ok in events if ok]
                assert all(i > len(r['prefix']) for i in hits)
                first = scoring.through(row['ids'],row['suffix'],hits[0]-len(r['prefix']),tok) if hits else None
                pred = scoring.extract_boxed_answer(text)
                rows.append(dict(id=r['id'],question=r['question'],source=r['source'],model=row['model'],seed=row['seed'],
                                 correct=bool(scoring.grade_answer(pred,r['gold'])),hit=bool(hits),first_hit_tokens=first,
                                 remaining=len(row['ids']),missing=pred is None,cap=row['finish']=='length',natural=row['finish']=='stop'))
    assert seen == {(i,m,s) for i in prefixes for m in models for s in SEEDS}
    questions = {s:{r['question'] for r in rows if r['source']==s} for s in pilot.SRC}
    shared = sorted(set.intersection(*questions.values()))
    cells = {}
    report = ['# Expanded AIME24 crossed continuation', '', 'Two independent continuations per model and prefix. Token distances start at the 16,384-token cut.', '',
              '| Source | Model | First hits / 200 | Correct / 200 | Mean remaining | Mean distance among hits | Missing | Capped |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for source in pilot.SRC:
        for model in models:
            cell = [r for r in rows if (r['source'],r['model'])==(source,model)]
            hits = [r['first_hit_tokens'] for r in cell if r['hit']]
            d = {k:sum(r[k] for r in cell) for k in ('hit','correct','missing','cap','natural')}
            cells[source+' / '+model] = dict(**d,n=len(cell),mean_remaining=mean(r['remaining'] for r in cell),hit_distances=hits)
            hmean = f'{mean(hits):.1f}' if hits else 'NA'
            report.append(f"| {source} | {model} | {len(hits)} | {d['correct']} | {mean(r['remaining'] for r in cell):.1f} | {hmean} | {d['missing']} | {d['cap']} |")
    report += ['',f'Eligible prefixes selected from {len(set.union(*questions.values()))}/30 questions, including {len(shared)} shared across sources. Comparative intervals below weight shared questions equally and sources equally within question. Each prefix contributes both samples.','']
    if r100_only:
        assert len(rows) == 400 and len(prefixes) == 200
        report[0] += ' — R@100 interim results'
        report = report[:-2]
        report += ['', 'All 400 R@100 continuations are accounted for. The two rows condition on different prefix sources. Cross-model comparisons will follow when the other models finish. Reconstruct the original prefix manifest with `gzip -dc prefixes.json.part*.gz > prefixes.json`; its SHA-256 is recorded in r100_results.json.']
        pilot.put(HERE/'r100_results.json',dict(cells=cells,rows=rows,prefixes_sha256=pilot.sha(HERE/'prefixes.json'),archives={p.name:pilot.sha(p) for p in parts}))
        (HERE/'R100_REPORT.md').write_text('\n'.join(report)+'\n')
        subprocess.run([sys.executable,str(HERE.parent.parent/'fc_opd_fkl/publish.py'),'Publish all 400 expanded R@100 long-prefix continuations and scores','R100_REPORT.md','r100_results.json','score.py',*manifest_parts,*[p.name for p in parts]],cwd=HERE,check=True)
        return
    paired = {}
    for field in ('hit','correct'):
        for model in pilot.MODELS[1:]:
            def avg(q,s,m):
                return mean(r[field] for r in rows if (r['question'],r['source'],r['model'])==(q,s,m))
            ds=np.array([mean(avg(q,s,pilot.MODELS[0])-avg(q,s,model) for s in pilot.SRC) for q in shared])
            rng=np.random.default_rng(20261124)
            ci=np.quantile(rng.choice(ds,(10000,len(ds))).mean(1),[.025,.975])
            lookup={(r['id'],r['seed'],r['model']):r[field] for r in rows}
            flips={}
            for s in pilot.SRC:
                diffs=[int(lookup[i,seed,pilot.MODELS[0]])-int(lookup[i,seed,model]) for i,r in prefixes.items() if r['source']==s for seed in SEEDS]
                flips[s]=[diffs.count(1),diffs.count(-1)]
            label=f'{field}: R@100 minus {model}'
            paired[label]=dict(difference=float(ds.mean()),interval=ci.tolist(),same_seed_disagreements=flips)
            report.append(f'- {label}, {100*ds.mean():+.2f} pp (95% question interval {100*ci[0]:+.2f} to {100*ci[1]:+.2f}).')
    report.extend(['', '## Paired disagreements', '',
                   'Each count is for a shared prefix and seed. Columns count outcomes in opposite directions. The intervals above resample whole questions.', '',
                   '| Endpoint and comparison | Prefix source | R@100 only | Comparator only |',
                   '|---|---|---:|---:|'])
    for label, result in paired.items():
        for source, (left, right) in result['same_seed_disagreements'].items():
            report.append(f'| {label} | {source} | {left} | {right} |')
    report.extend(['', 'Two matched examples show correction of a counting multiplicity and a failure in final arithmetic. [Case review](DISCORDANT_CASES.md)'])
    report.extend(['', '[Interpretation of the expanded study](INTERPRETATION.md)'])
    pilot.put(HERE/'results.json',dict(cells=cells,paired=paired,rows=rows,prefixes_sha256=pilot.sha(HERE/'prefixes.json'),archives={p.name:pilot.sha(p) for p in parts}))
    (HERE/'REPORT.md').write_text('\n'.join(report)+'\n')
    subprocess.run([sys.executable,str(HERE.parent.parent/'fc_opd_fkl/publish.py'),'Archive expanded crossed continuations and paired question-level results','REPORT.md','INTERPRETATION.md','DISCORDANT_CASES.md','results.json','run.sh','score.py',*manifest_parts,*[p.name for p in sorted(HERE.glob('speed-*.json'))],*[p.name for p in parts]],cwd=HERE,check=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--r100-only", action="store_true")
    main(parser.parse_args().r100_only)

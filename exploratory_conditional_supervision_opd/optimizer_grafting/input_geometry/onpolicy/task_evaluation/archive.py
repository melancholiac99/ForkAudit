"""Verify completed task shards and publish question-level counts for Full Gram."""
from pathlib import Path
import gzip
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data5/ForkAudit/head-full-gram/formal')
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    driver=json.loads((ROOT/'task_results.json').read_text())
    assert json.loads((ROOT/'completed.json').read_text())['steps']==50
    weights=sha(ROOT/'export/model.safetensors')
    grader=sha(Path('/mnt/data/ForkAudit/math-opsd/source/eval/evaluate_math.py'))
    results={}
    receipts={}
    for task,(questions,samples) in {'aime24':(30,12),'aime25':(30,12),'math500':(500,2)}.items():
        if task not in driver:
            continue
        scores={}
        receipts[task]=[]
        for lane in range(4):
            path=ROOT/'evaluation/formal'/task/f'{lane}.jsonl.gz'
            receipt=json.loads(path.with_suffix('.receipt.json').read_text())
            assert sha(path)==receipt['sha256'] and receipt['grader_sha256']==grader
            assert receipt['weight_files']=={'model.safetensors':weights}
            assert Path(receipt['model']).resolve()==(ROOT/'export').resolve()
            with gzip.open(path,'rt') as f:
                rows=0
                for line in f:
                    r=json.loads(line)
                    q,k=r['question'],r['sample']
                    assert q%4==lane and (q,k) not in scores and isinstance(r['correct'],bool)
                    scores[q,k]=int(r['correct'])
                    rows+=1
            assert rows==receipt['rows']
            receipts[task].append(dict(lane=lane,**receipt))
        assert set(scores)=={(q,k) for q in range(questions) for k in range(samples)}
        counts=[sum(scores[q,k] for k in range(samples)) for q in range(questions)]
        assert [n/samples for n in counts]==driver[task]['per_question']
        acc=sum(counts)/len(scores)
        assert abs(acc-driver[task]['accuracy'])<1e-12
        results[task]=dict(correct=sum(counts),responses=len(scores),accuracy=acc,
                           samples_per_question=samples,correct_by_question=counts)
    macro=(results['aime24']['accuracy']+results['aime25']['accuracy'])/2
    for name,data in [('results',dict(step=50,tasks=results,aime_macro=macro)),('receipts',receipts)]:
        (HERE/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    lines=['# Full Gram output-head task evaluation','',
           'Step 50 of the two-GPU on-policy run. The output head uses Full Gram calibration and the other tensors use first-generation Grafting. Each benchmark uses four logical shards.','',
           '| Task | Correct / responses | Accuracy |','|---|---:|---:|']
    for task,r in results.items():
        lines.append(f"| {task.upper()} | {r['correct']} / {r['responses']} | {r['accuracy']:.2%} |")
    lines.append(f'| AIME macro | Equal weight per year | {macro:.2%} |')
    if 'math500' not in results:
        lines+=['','MATH500 was stopped by request before any shard receipt was completed.']
    lines+=['','First-generation Grafting recorded 35.83% AIME macro. The Full Gram difference is −2.78 percentage points for these single training runs. This archive contains all completed per-question counts and verified shard receipts. Run `python archive.py` on the experiment server to reproduce the archive.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    main()

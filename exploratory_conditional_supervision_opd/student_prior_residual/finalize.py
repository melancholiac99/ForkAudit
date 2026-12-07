"""Cross-check archived draws, models and training logs after the long evaluation."""
import json
import statistics
from pathlib import Path

import evaluate as ev


def main():
    out = {}
    for arm in ev.ARMS:
        run = ev.ROOT/arm/'formal'
        export = json.loads((run/'export.json').read_text())
        assert export and all(ev.hist.sha(run/'export50'/name)==digest for name,digest in export.items())
        logs = [json.loads(l)['data'] for l in (run/'training_log.jsonl').read_text().splitlines()]
        fb = [json.loads(l) for l in (run/'feedback.jsonl').read_text().splitlines()]
        assert len(logs)==len(fb)==50
        for row,m in zip(fb,logs):
            assert row['positions']==m['selfrl/response_tokens'] and row['teacher_entries']==4*row['positions']
        records = []
        for task in ev.hist.TASKS:
            for lane in range(4):
                assert ev.hist.verified(ev.ROOT,arm,task,lane)
                p = ev.ROOT/'evaluation'/arm/task/f'{lane}.jsonl.gz'
                receipt = json.loads(p.with_suffix('.receipt.json').read_text())
                assert receipt['weight_files']==export and Path(receipt['model'])==run/'export50'
                records.append(dict(task=task,lane=lane,path=str(p),**receipt))
        assert sum(r['rows'] for r in records)==1720
        out[arm] = dict(eval_receipts=records,checkpoint_shards={p.name:ev.hist.sha(p) for p in sorted((run/'checkpoints/global_step_50/actor').glob('model_world_size_4_rank_*.pt'))},
                        response_tokens=sum(r['positions'] for r in fb), extra_teacher_scalars=sum(r['teacher_fallback'] for r in fb),
                        train_step_seconds=sum(m['timing_s/step'] for m in logs),
                        peak_allocated_bytes=max(m['selfrl/peak_allocated_bytes'] for m in logs),
                        means={k:statistics.mean(m[k] for m in logs) for k in ('actor/entropy','actor/grad_norm','selfrl/parameter_move_l2')})
    (ev.HERE/'manifest.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()

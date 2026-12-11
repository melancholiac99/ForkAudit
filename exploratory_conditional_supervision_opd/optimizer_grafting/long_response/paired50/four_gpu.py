"""Four independent AIME workers first, then four-rank Grafting from Base."""
from concurrent.futures import ThreadPoolExecutor

from run import ADAM, GRAFT, STATUS, HERE, EVAL, checkpoint, records, prepare_export, hist, run, train


def paired_eval(root):
    prepare_export(root,25)
    with ThreadPoolExecutor(5) as pool:
        export50 = pool.submit(prepare_export,root,50)
        def worker(lane):
            for step in (25,50):
                if step==50:
                    export50.result()
                for year in ('aime24','aime25'):
                    if not hist.verified(root,str(step),year,lane):
                        run([EVAL,str(HERE/'run.py'),str(root),str(step),year,str(lane)],
                            root/f'{step}-{year}-{lane}.log',str(lane))
                    assert hist.verified(root,str(step),year,lane)
        list(pool.map(worker,range(4)))


if __name__=='__main__':
    assert checkpoint(ADAM,50) and records(ADAM)[-1]==50
    STATUS.write_text('adam eval 25/50 four GPUs')
    paired_eval(ADAM)
    STATUS.write_text('graft train four GPUs')
    train('graft',GRAFT,4)
    STATUS.write_text('graft eval 25/50 four GPUs')
    paired_eval(GRAFT)
    STATUS.write_text('complete')

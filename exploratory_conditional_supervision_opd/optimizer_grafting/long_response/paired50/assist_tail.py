"""Use an AdamW lane's freed GPU for an outstanding final-year lane."""
import time
from run import ADAM, STATUS, HERE, EVAL, hist, run

while STATUS.read_text().startswith('adam eval'):
    for gpu in (3,2):
        if not hist.verified(ADAM,'50','aime25',gpu):
            continue
        for lane in (1,0):
            if (not hist.verified(ADAM,'50','aime24',lane)
                    and not hist.verified(ADAM,'50','aime25',lane)):
                run([EVAL,str(HERE/'run.py'),str(ADAM),'50','aime25',str(lane)],
                    ADAM/f'50-aime25-{lane}-assist.log',str(gpu))
                break
    time.sleep(5)

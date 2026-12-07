import gzip,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from train import ARM,ROOT,HERE

sys.path.insert(0,str(HERE.parent/'learning_outcomes/first_hit'))
import extract


def init():
    extract.ARMS[ARM]=(ROOT,ARM)
    extract.init()


if __name__=='__main__':
    jobs=[(ARM,t,i) for t in ('aime24','aime25','math500') for i in range(4)]
    with ProcessPoolExecutor(8,initializer=init) as pool:
        with gzip.open(ROOT/'events.partial.gz','wt') as out:
            for rows in pool.map(extract.scan,jobs):
                for v in rows:print(json.dumps(v,ensure_ascii=False),file=out)
    (ROOT/'events.partial.gz').replace(ROOT/'events.jsonl.gz')

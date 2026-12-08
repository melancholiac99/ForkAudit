import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
import benchmark

def main(arm):
    folder=Path(os.getenv('CROSS_VOCAB_STORE','/mnt/data4/ForkAudit/cross-vocab-pilot'))/arm
    data=json.loads((folder/'generation.json').read_text())
    extract,grade=benchmark.graders()
    rows=[]
    for row in data:
        answer=extract(row['text'])
        rows.append(dict(id=row['id'],answer=answer,correct=bool(grade(answer,row['gold'])),length=row['length']))
    tmp=folder/'graded.partial'
    tmp.write_text(json.dumps(dict(grader_sha256=benchmark.sha(benchmark.GRADER),rows=rows),indent=2)+'\n')
    tmp.replace(folder/'graded.json')

if __name__=='__main__':
    main(sys.argv[1])

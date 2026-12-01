import gzip
import json
import shutil
import sys
from collections import Counter
from train import HERE,WORK,save
ARMS=('R-NearRepel','R-FarRepel')

def summarize(rows):
    totals=Counter()
    for row in rows:totals.update(row['sums'])
    n=sum(r['positions'] for r in rows)
    stops=sum(r['stop'] for r in rows)
    caps=sum(r['length'] for r in rows)
    means={}
    for k,v in totals.items():
        den=(totals['migration_count'] if k.startswith(('M_','abs_M_')) else
             totals['norm_ratio_count'] if k=='norm_ratio' else totals['valid'] if k=='conditional_KL' else n)
        means[k]=v/den if den else None
    return dict(positions=n,sums=dict(totals),means=means,skipped=n-int(totals['valid']),responses=stops+caps,
                natural=stops/(stops+caps),cap=caps/(stops+caps),mean_length=sum(r['generated_tokens'] for r in rows)/(stops+caps))

def collect(first=False):
    result={}
    for arm in ARMS:
        directory=WORK/arm
        files=list(directory.glob('stats-*.jsonl'))
        if first and len(files)!=4:continue
        assert len(files)==4
        rows=[json.loads(line) for file in files for line in file.read_text().splitlines() if line.strip()]
        if first:
            batch=[r for r in rows if r['step']==1]
            if len(batch)==8:
                result[arm]=summarize(batch)
                assert result[arm]['responses']==32
        else:
            result[arm]={}
            for step in range(25,201,25):
                batch=[r for r in rows if step-25<r['step']<=step]
                assert len(batch)==200
                result[arm][step]=summarize(batch)
                assert result[arm][step]['responses']==800
            with (directory/'train.log').open('rb') as src,gzip.open(HERE/f'{arm}-train.log.gz','wb') as out:shutil.copyfileobj(src,out)
            for file in files:
                with file.open('rb') as src,gzip.open(HERE/f'{arm}-{file.name}.gz','wb') as out:shutil.copyfileobj(src,out)
    save(HERE/('first_batch.json' if first else 'training_windows.json'),result)
    return result
if __name__=='__main__':collect('--first' in sys.argv)

"""Compute batch bias removed using full-precision inner products of FSDP shards."""
import json
import math
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data3/ForkAudit/fork-branched-opd/batch-bias-calibration')


def stage(name):
    run=ROOT/name
    rows=[json.loads(line) for line in (run/'raw.jsonl').read_text().splitlines()]
    a,ch,u=rows[:3]
    assert [r['label'] for r in rows[:3]]==['A','Cheap','U']
    rr,uu,ru=ch['R2'],u['norm2'],u['dot_R']
    assert min(rr,uu)>0
    assert math.isclose(a['norm2'],ch['norm2']+2*ch['dot_R']+rr,rel_tol=1e-6)
    assert math.isclose(uu,u['dot_U'],rel_tol=1e-12)
    alpha=ru/uu
    oracle=alpha*ru/rr
    assert 0<=oracle<=1
    out=dict(reference_norm=math.sqrt(a['norm2']),cheap_norm=math.sqrt(ch['norm2']),
             bias_norm=math.sqrt(rr),entropy_norm=math.sqrt(uu),cos_R_U=ru/math.sqrt(rr*uu),
             alpha=alpha,oracle_removed=oracle,raw=rows,batch=json.loads((run/'batch.json').read_text()),
             cost=json.loads((run/'timing.json').read_text()),backwards=len(rows))
    relative=math.sqrt(rr/a['norm2'])
    out.update(cheap_error_over_A=relative,oracle_error_over_A=relative*math.sqrt(1-oracle))
    assert len(rows)==(11 if oracle>=.2 else 3)
    probes=[]
    if rows[3:]:
        indices=[json.loads(l) for l in (run/'probes.jsonl').read_text().splitlines()]
        for row,ix in zip(rows[3:],indices,strict=True):
            assert int(row['label'])==ix['seed'] and len(set(ix['indices']))==4
            ah=row['dot_U']/uu
            removed=(2*ah*ru-ah*ah*uu)/rr
            assert removed <= oracle+1e-12
            probes.append(dict(**ix,alpha=ah,removed=removed))
        mean=statistics.mean(x['removed'] for x in probes)
        out.update(probes=probes,probe_mean_removed=mean,mean_fraction_of_oracle=mean/oracle)
        if mean>=.8*oracle:
            for s,r in zip(probes,rows[3:],strict=True):
                s['unbiased_removed']=(2*r['dot_R']-r['norm2'])/rr
            out['unbiased_mean_removed']=statistics.mean(s['unbiased_removed'] for s in probes)
    return out


def main():
    result={k:stage(k) for k in ('base','A25')}
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a not in ('batch','raw','probes')} for k,v in result.items()},indent=2))


if __name__=='__main__':
    main()

"""Archive the two frozen receipts as soon as both native passes have completed."""
import json
from launch import HERE, ROOT


def archive_frozen():
    result={}
    for stage,expected in [('base',129979),('A25',131072)]:
        run=ROOT/stage
        fields={name:json.loads((run/f'{name}.json').read_text()) for name in ('batch','local','gradient')}
        batch=fields['batch']
        assert batch==json.loads((run/'expected_batch.json').read_text())
        assert batch['states']==expected and batch['trajectories']==64
        stats=fields['local']['strata']
        assert stats['all']['positions']==expected
        assert stats['agree']['positions']+stats['conflict']['positions']==expected
        for group in stats.values():
            for name in ('mass','entropy','residual'):
                group[f'{name}_relative_error']=(group[f'{name}_error']/group[name])**.5 if group[name]>0 else None
        result[stage]=fields
    dest=HERE/'frozen_results.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(dest)
    return result


if __name__=='__main__':
    archive_frozen()

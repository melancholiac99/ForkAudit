import json,math
from pathlib import Path
import torch
from launch import HERE,WORK

def run():
    rows=[json.loads(l) for l in Path('/tmp/opd-dir-compare/pairs.jsonl').read_text().splitlines()]
    expected=['A','F','R','teacher_F','teacher_R','random_F','random_R']
    assert [r['label'] for r in rows]==expected
    prior=json.loads((HERE.parent/'functional_only/fr_gradient/base.json').read_text())
    norms={r['label']:math.sqrt(r['norm2']) for r in rows}
    delta=torch.load(WORK/'pred-0.pt')['delta_norm']
    pairs={}
    proj={}
    for row in rows:
        name=row['label']
        if name in ('A','F','R'):
            assert abs(norms[name]/prior['norms'][name]-1)<.002
        proj[name]=row['ascent_dot_endpoint_jvp']/(delta*norms[name])
        for ref,entry in row['pairs'].items():
            pairs[f'{name}/{ref}']=dict(cosine=entry['dot']/(norms[name]*norms[ref]),
                relative_error=math.sqrt(entry['distance2'])/norms[ref],norm_ratio=norms[name]/norms[ref])
    assert abs(pairs['R/F']['cosine']-prior['pairs']['R-F']['cosine'])<.002
    (HERE/'gradient.json').write_text(json.dumps(dict(raw=rows,true_delta_norm=delta,
        norms=norms,pairs=pairs,ascent_cosine_endpoint_via_fp32_jvp=proj),indent=2))
if __name__=='__main__':run()

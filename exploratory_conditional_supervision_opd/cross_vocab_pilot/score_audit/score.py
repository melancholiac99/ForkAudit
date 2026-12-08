"""Pair the correct and wrong path in the same forward and score through the decisive digit as well."""
import argparse
import math
import hashlib
from shared import *

def paths(tok,is_phi,row,msg):
    enc=SpanCodec(tok).native if is_phi else lambda x:tok.encode(x,add_special_tokens=False)
    prompt=tokens(tok,msg)
    hist=list(enc(row['h']))
    jobs=[]
    for key in ['right','wrong']:
        span=row[key];before=row['h']
        encoded=list(enc(before+span))
        assert encoded[:len(hist)]==hist
        assert len(encoded)-len(hist)==row['k' if is_phi else 'm']
        through=enc(before+span[:row['decisive']])
        end=None
        if through is not None and tuple(through)==tuple(encoded[:len(through)]):
            end=len(through)-len(hist)
        jobs.append((prompt+encoded,len(prompt)+len(hist),end))
    return jobs

def main(device):
    design=read(DATA/'design.json')
    assert digest(DATA/'design.json')==read(HERE/'design_manifest.json')['raw_sha256']
    rows=design['rows'];messages=design['messages'];evidence=[{} for r in rows]
    for key,path in [('q',TEACHER),('p',STUDENT)]:
        tok=tokenizer(path);net=net_at(path,device)
        for i in range(0,len(rows),4):
            part=rows[i:i+4]
            jobs=[j for r in part for j in paths(tok,key=='q',r,messages[r['qid']])]
            tok_loss=token_nll(net,[j[0] for j in jobs],tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                    device,[(j[1],len(j[0])) for j in jobs])
            for ix,r in enumerate(part):
                values=[-float(sum(v)) for v in tok_loss[ix*2:ix*2+2]]
                assert all(math.isfinite(v) and v<=1e-5 for v in values)
                out=evidence[i+ix]
                out[key+'_right'],out[key+'_wrong']=values
                out[key]=values[0]-values[1]
                ends=[j[2] for j in jobs[2*ix:2*ix+2]]
                if all(v is not None and v>0 for v in ends):
                    v1,v2=tok_loss[2*ix:2*ix+2]
                    out[key+'_dec']=-float(sum(v1[:ends[0]]))+float(sum(v2[:ends[1]]))
        del net
        if device.startswith('cuda'):torch.cuda.empty_cache()
    for r,e in zip(rows,evidence):
        e['d']=e['q']-e['p']
    save(DATA/'scores.json',evidence)
    pack_public(rows,evidence)


def pack_public(rows,evidence):
    # The two alternatives are short; their common full history stays on the data volume.
    out=[dict(i=i,panel=r['panel'],qid=r['qid'],source=r['source'],kind=r['kind'],m=r['m'],k=r['k'],
              nbytes=r['bytes'],severity=r['severity'],true_value=r['good'],false_value=r['bad'],
              right=r['right'],wrong=r['wrong'],history_sha256=hashlib.sha256(r['h'].encode()).hexdigest(),**e) for i,(r,e) in enumerate(zip(rows,evidence))]
    (DATA/'pairs.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n' for x in out))
    print(len(out),'pairs',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');main(p.parse_args().device)

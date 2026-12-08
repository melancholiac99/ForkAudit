"""Independent byte and boundary checks for the exact inputs consumed by scoring."""
from collections import Counter
from design import HERE, WORK, STUDENT, TEACHER, digest, read, save, tokenizer


def decode(tok,ids):
    return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)


def offsets(tok,ids,n):
    start=len(ids)-n
    prefix=decode(tok,ids[:start])
    ends=[decode(tok,ids[:i]) for i in range(start+1,len(ids)+1)]
    assert all(t.startswith(prefix) and '\ufffd' not in t[len(prefix):] for t in ends)
    return ends[-1][len(prefix):],{len(t)-len(prefix) for t in ends[:-1]}


def verify():
    data=read(WORK/'design.json')
    s,t=tokenizer(STUDENT),tokenizer(TEACHER)
    counts=Counter()
    for row in data['train']:
        used=set()
        for z in row['units']:
            text,sb=offsets(s,row['sp']+row['sr'][:z['e']],z['e']-z['s'])
            teacher,tb=offsets(t,row['tp']+row['tr'][:z['u']],z['u']-z['t'])
            assert text==teacher and not sb & tb
            assert (not sb and not tb)==(z['kind']=='Strict')
            positions=set(range(z['s'],z['e']));assert not (positions & used)
            used.update(positions);counts[z['kind']]+=1
    for r in data['pairs']:
        for key,n in [('S','m'),('T','k')]:
            assert r[key][0][:-r[n]]==r[key][1][:-r[n]]
        for j,word in enumerate([r['x'],r['y']]):
            sx,sb=offsets(s,r['S'][j],r['m'])
            tx,tb=offsets(t,r['T'][j],r['k'])
            assert sx==tx==word and (sb or tb) and not sb & tb
        assert r['x']!=r['y']
        counts['heldout_pairs']+=1
    save(HERE/'validation.json',dict(design=digest(WORK/'design.json'),checked=dict(counts)))
    print(counts,flush=True)


if __name__=='__main__':
    verify()

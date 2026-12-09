from panel import HERE, ROOT, WORK, design, first_repeat, hash_ids, last_box, save


def main():
    _,surfaces=design.surfaces()
    base=design.read(ROOT/'engine/Base-eval.out.json')['rows']
    mass=design.read(ROOT/'Mass/evaluation.json')['rows']
    points=[]
    cohort=[]
    for i,(b,r) in enumerate(zip(base,mass,strict=True)):
        assert b['id']==r['id']
        if b['reason']!='stop' or r['reason']!='length':continue
        cohort.append(i)
        def emit(source,site,seq,end,period=None):
            if end is None:return
            assert 0<end<len(seq)
            points.append(dict(index=i,id=r['id'],group='mass_census',source=source,site=site,end=end,
                 models=['Base','Mass','Teacher'],actual=seq[end],period=period,prefix=seq[:end],
                 block=seq[end:end+period] if period else [],
                 observed_bytes=b''.join(surfaces.get(t,b'') for t in seq[end:end+12]).hex()))
        emit('Base','base_stop',b['ids'],len(b['ids'])-1)
        emit('Base','base_box',b['ids'],last_box(b['ids'][:-1],surfaces))
        emit('Mass','own_box',r['ids'],last_box(r['ids'],surfaces))
        rep=first_repeat(r['ids'])
        if rep:emit('Mass','repeat',r['ids'],*rep)
    assert len(cohort)==64
    save(WORK/'mass_census'/'points.json',points)

if __name__=='__main__':
    main()

"""Nonoverlapping, lossless spans bounded by both observed tokenizations."""
from collections import defaultdict

def common_segments(student, codec, ids):
    text = student.decode(ids,clean_up_tokenization_spaces=False)
    teacher = codec.native(text)
    if teacher is None:
        return text,(),[]
    # Character offsets are used only at prefixes that decode without replacement.
    def boundaries(n, decode):
        out = {0:0}
        for i in range(1,n+1):
            piece = decode(i)
            if '\ufffd' not in piece and text.startswith(piece):
                out[len(piece)] = i
        return out
    sb = boundaries(len(ids),lambda n:student.decode(ids[:n],clean_up_tokenization_spaces=False))
    tb = boundaries(len(teacher),lambda n:codec.decode(codec.anchor+list(teacher[:n]))[1:])
    common = sorted(sb.keys() & tb.keys())
    student_special = set(student.all_special_ids)
    spans = []
    k = 0
    while k+1 < len(common):
        a = common[k]
        for j in range(k+1,len(common)):
            b = common[j]
            i0,i1,t0,t1 = sb[a],sb[b],tb[a],tb[b]
            if i1-i0 < 2:
                continue
            if i1-i0 > 8:
                break
            if codec.native(text[:a]) != teacher[:t0] or codec.native(text[:b]) != teacher[:t1]:
                continue
            si = {u for u in sb if a<u<b}
            ti = {u for u in tb if a<u<b}
            if len(si)!=i1-i0-1 or len(ti)!=t1-t0-1 or student_special.intersection(ids[i0:i1]):
                break
            if '\ufffd' in text[a:b]:
                break
            spans.append(dict(start=i0,stop=i1,teacher_start=t0,teacher_stop=t1,
                bytes=len(text[a:b].encode()),kind='aligned' if si==ti else 'mismatch',
                severity=len(si^ti)/len(si|ti),char_start=a,char_stop=b))
            k = j
            break
        if common[k] == a:
            k += 1
    return text, teacher, spans


def matched_pairs(spans):
    """Exact student length; maximize number matched, then minimize absolute byte gap."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    groups=defaultdict(lambda:defaultdict(list))
    for i,s in enumerate(spans):
        groups[s['stop']-s['start']][s['kind']].append(i)
    pairs=[]
    for group in groups.values():
        aligned,mismatch=group['aligned'],group['mismatch']
        if not aligned or not mismatch:
            continue
        na=[spans[i]['bytes'] for i in aligned]
        nm=[spans[i]['bytes'] for i in mismatch]
        delta=np.abs(np.subtract.outer(na,nm))
        valid=delta<=np.maximum(2,0.25*np.minimum.outer(na,nm))
        a,b=linear_sum_assignment(np.where(valid,delta,1e8))
        pairs.extend((aligned[i],mismatch[j]) for i,j in zip(a,b) if valid[i,j])
    return sorted(pairs)

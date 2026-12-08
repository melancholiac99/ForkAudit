"""Locate differing internal character boundaries in archived queries and the diagnostic pairs."""
from collections import Counter,defaultdict
from shared import *

def offsets(decode,ids,anchor):
    return {len(decode(anchor+ids[:i]))-len(decode(anchor)) for i in range(1,len(ids))}

def label(text,a,b,sb,tb):
    positions=sorted({k for k in sb^tb if a<k<b})
    if not positions:return 'aligned'
    if any(text[k-1].isalpha() and text[k].isalpha() for k in positions):return 'inside_letters'
    if any(text[k-1].isdigit() and text[k].isdigit() for k in positions):return 'inside_digits'
    if any(text[k-1].isalnum() and text[k].isalnum() for k in positions):return 'inside_alphanumeric'
    return 'touches_space_or_symbol_only'

def main():
    st,tt=tokenizer(STUDENT),tokenizer(TEACHER)
    sd=lambda ids:st.decode(ids,clean_up_tokenization_spaces=False)
    t=SpanCodec(tt);counts=defaultdict(Counter)
    for arm in ('Direct-1','Functional-1'):
        for r in read(STORE/arm/'steps.json'):
            for i,ids in enumerate(r['replies']):
                text=sd(ids);tid=t.native(text)
                if tid is None:continue
                s=offsets(sd,ids,[]);u=offsets(t.decode,list(tid),t.anchor)
                for z in r['details']:
                    if z['prompt']!=i:continue
                    cls=label(text,z['char_start'],z['char_stop'],s,u)
                    assert (cls=='aligned')==(z['kind']=='aligned')
                    counts[arm][cls]+=1
    # Local scores are indexed by the actual student and teacher paths.
    for r in read(DATA/'design.json')['rows']:
        text=r['h']+r['right']
        a=len(r['h']); sids=st.encode(text,add_special_tokens=False);tids=t.native(text)
        # Only internal offsets of the final span can disagree.
        s={len(sd(sids[:i])) for i in range(len(sids)-r['m']+1,len(sids))}
        u={len(t.decode(t.anchor+list(tids[:i])))-1 for i in range(len(tids)-r['k']+1,len(tids))}
        cls=label(text,a,len(text),s,u)
        assert (cls=='aligned')==(r['kind']=='aligned')
        counts[r['panel']][cls]+=1
    save(HERE/'boundary_inventory.json',{k:dict(v) for k,v in counts.items()})
if __name__=='__main__':main()

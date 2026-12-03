"""Historical explicit/boxed events using one brace-pair scan per response."""
import bisect
import re
from functools import lru_cache

BOX = re.compile(r'\\boxed\s*\{')

def extract(text, ends, gold, org, grade):
    matches = list(BOX.finditer(text))
    opens = {m.end()-1 for m in matches}
    stack, closes = [], {}
    for m in re.finditer(r'[{}]', text):
        pos = m.start()
        if m.group() == '{':
            stack.append(pos)
        elif stack:
            start = stack.pop()
            if start in opens:
                closes[start] = pos
    # org.box(suffix) returns the first complete, nonempty box in that suffix.
    following = None
    boxes = set()
    for m in reversed(matches):
        start = m.end()-1
        if start in closes:
            stop = closes[start]
            value = text[start+1:stop].strip()
            if value:
                following = (stop+1, value)
        if following:
            boxes.add(following)
    explicit = boxes.copy()
    for m in org.CUE.finditer(text):
        v = org.VALUE.match(text,m.end())
        if v:
            value = next(x for x in v.groups() if x is not None).strip()
            if value:
                explicit.add((v.end(),value))
    primary = org.first(text, following)
    explicit = sorted(explicit)
    if primary:
        explicit = [primary] + [v for v in explicit if v[0] > primary[0]]
    cached_grade = lru_cache(maxsize=None)(grade)
    def encode(seq):
        return [(bisect.bisect_left(ends,pos)+1,val,bool(cached_grade(val,gold))) for pos,val in seq]
    return encode(explicit), encode(sorted(boxes))

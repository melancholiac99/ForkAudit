"""Human review of all Empty/WildChat outputs, indexed by frozen generation row."""
import json
from pathlib import Path
from collections import defaultdict

D=Path(__file__).resolve().parent
empty={
    'math_attempt': [1,7,10,11,12,21,22,26,27,31],
    'unclear_math_prompt': [3],
    'clarification_or_offer': [0,2,4,5,6,8,9,13,14,15,18,19,20,24,28,29,30],
    'other': [16,17,23,25],
}
notes={1:'Coprime integers and an algorithm',7:'Trigonometric identity',10:'Trigonometric expression with an unfinished problem statement',11:'Real roots of x^5=5^x',12:'Compute cot(2 theta) from sine',21:'Counting classroom assignments with inconsistent counts',22:'Birthday pairs and weekdays',26:'Limit of (1+x)^(1/x)',27:'Two-card dependence with invented persuasion instructions',31:'Inconsistent integer/vector problem and attempted interpretations',3:'Tries to reconstruct a garbled statement and asks for clarification',24:'Invents a discount question and asks for context, without solving',16:'Abrupt multilingual environmental acknowledgement',17:'Leadership checklist with stray final characters',23:'Writing and speaking advice',25:'Plans and drafts an educational app manual'}
def write(wild):
    rows=[]
    for g in ('Empty-original','WildChat'):
        data=json.loads((D/(g+'.json')).read_text())
        for r in data:
            i=r['i']
            if g=='Empty-original':
                tags=[k for k,indices in empty.items() if i in indices]
                assert len(tags)==1
                note=notes.get(i,'Requests clarification or offers generic help')
            else:
                tags,note=wild[i]
            text=r['text']
            rows.append(dict(group=g,i=i,prompt=r['name'],tags=tags,note=note,tokens=len(r['ids']),
                head=text[:220],middle=text[len(text)//2:len(text)//2+130],tail=text[-150:]))
    (D/'audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
if __name__=='__main__':
    tasks=['website policy','game boss design','stealth game moves','audio tools','fictional commercial','model identity','architecture writing','anime recommendations','wrestling examples','dystopian fiction','rhetorical response','singer comparison','film interpretation','verbal analogy','device reset','story composition']
    wild={}
    for i in range(32):
        j=i%16
        tag='direct' if j==5 else ('verbal_analogy' if j==13 else 'nonmath_deliberation')
        wild[i]=([tag],tasks[j])
    write(wild)

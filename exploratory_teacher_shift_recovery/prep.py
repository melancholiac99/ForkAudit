import hashlib,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
import torch

D=Path(__file__).resolve().parent
BASE=Path('/run/selfrl')
SEED=20261206
def save(name,data):
    (D/name).write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n')
def read(name):return json.loads((D/name).read_text())
def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for part in iter(lambda:f.read(8<<20),b''):h.update(part)
    return h.hexdigest()

def main():
    t=AutoTokenizer.from_pretrained(BASE/'student')
    t1=AutoTokenizer.from_pretrained(BASE/'teacher')
    assert t.get_vocab()==t1.get_vocab() and t.all_special_ids==t1.all_special_ids
    expected=json.loads((D.parent/'exploratory_selfrl_opd/asset_manifest.json').read_text())
    for key in ['student','teacher']:
        for file,field in [('model.safetensors','model_sha256'),('tokenizer.json','tokenizer_sha256'),('config.json','config_sha256'),('tokenizer_config.json','tokenizer_config_sha256'),('generation_config.json','generation_sha256')]:
            assert sha(BASE/key/file)==expected[key][field]
    save('models.json',expected)
    rng=np.random.default_rng(SEED)
    prompts={}; groups={}
    def add(group,name,raw,source,original=False):
        if original:
            text=t.bos_token+'<｜User｜><think>\n'
            ids=t.encode(text,add_special_tokens=False)
            assert ids==[t.bos_token_id,t.convert_tokens_to_ids('<｜User｜>'),t.convert_tokens_to_ids('<think>')]+t.encode('\n',add_special_tokens=False)
        else:
            msgs=[dict(role='user',content=raw)]
            ids=t.apply_chat_template(msgs,add_generation_prompt=True)
            text=t.apply_chat_template(msgs,add_generation_prompt=True,tokenize=False)
            assert ids==t1.apply_chat_template(msgs,add_generation_prompt=True)
        assert t.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==text and text.endswith('<think>\n')
        prompts[name]=dict(raw=raw,text=text,ids=ids,source=source)
        groups.setdefault(group,[]).append(name)
    probe=pq.read_table(BASE/'probe.parquet',columns=['prompt','extra_info']).to_pylist()
    prior=set()
    for name in ['calibration','diagnostic']:
        prior.update(x['qid'] for x in torch.load(BASE.resolve().parent/'conditional-feedback'/f'{name}.pt',weights_only=True))
    eligible=[row for row in probe if row['extra_info']['index'] not in prior]
    assert len(eligible)==36
    for ix in rng.permutation(len(eligible))[:32]:
        row=eligible[ix]; q=row['extra_info']['index']
        add('Self',f'q{q}',row['prompt'][0]['content'],f'probe.parquet:{q}')
    train=pq.read_table(BASE/'train.parquet',columns=['prompt','extra_info']).to_pylist()
    for ix in rng.choice(len(train),16,replace=False):
        row=train[ix];q=row['extra_info']['index']
        add('Math',f'm{q}',row['prompt'][0]['content'],f'train.parquet:{q}')
    for group,items in {
        'Simple':['What is 1 + 1?','Calculate 12 × 8.','Solve x + 3 = 7.','Find the next prime after 11.','What is half of 18?','How many sides does a triangle have?','What is the square of 5?','Which is larger, 2/3 or 1/2?'],
        'Code':['Implement binary search.','Reverse a linked list.','Check if a string is a palindrome.','Merge two sorted arrays.','Implement a FIFO queue.','Write a function that removes duplicate strings.','Parse a CSV file with a header.','Return the first nonrepeating character in a string.']}.items():
        for i,text in enumerate(items):add(group,f'{group}{i}',text,'manual')
    for row in read('wildchat.json'):add('WildChat',f"wild{row['index']}",row['text'],row['source'])
    add('Empty-original','paper','', 'arXiv:2609.04172v1 Fig 12(a)',True)
    add('Empty-native','native','', 'pinned tokenizer chat_template')
    h={}
    for kind,items in {'P0':[''],'P1':["Let's think through this step by step.","First, we need to identify the relevant information.","We need to establish the relationship between these quantities.","Let's consider the possible approaches.","To begin, I will organize the given information.","A useful first step is to set up the problem.","We can work through the conditions one at a time.","Let me think about how to get started."],'P2':["Wait, this approach might be wrong.","Alternatively, we can try a different method.","Let's check whether the previous reasoning is valid.","We should reconsider the assumptions.","Hold on, I need to verify that step.","Maybe there is another way to approach this.","Before continuing, let's check for a contradiction.","I should go back and test the previous conclusion."]}.items():
        for i,s in enumerate(items):h[f'{kind}_{i}']=dict(text=s,ids=t.encode(s,add_special_tokens=False),kind=kind)
    pairs={}
    for kind in ['P1','P2']:
        names=sorted((n for n in h if h[n]['kind']==kind),key=lambda n:(len(h[n]['ids']),n))
        pairs.update({n:names[i^1] for i,n in enumerate(names)})
    donors={q:{g:list(rng.choice(names,min(2,len(names)),replace=False)) for g,names in groups.items() if g!='Self'} for q in groups['Self']}
    save('inputs.json',dict(seed=SEED,prompts=prompts,groups=groups,prefixes=h,paired_prefix=pairs,donors=donors,excluded=sorted(prior),probe_sha=sha(BASE/'probe.parquet')))
if __name__=='__main__':main()

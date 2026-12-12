exec(open('select_pool.py').read().split('ban=')[0])
p=json.loads(Path('pool.json').read_text())
eligible=[i for i,r in enumerate(rows[:8192]) if len(tok.apply_chat_template(r['prompt'],tokenize=True,enable_thinking=False,add_generation_prompt=True))<=1024]
assert len(eligible)>=3200
p['eligible_in_exclusion']=len(eligible)
p['last_training_row']=eligible[3199]
for x in p['picks']:x['prompt_sha256']=hashlib.sha256(str(x.pop('prompt')).encode()).hexdigest()
Path('questions.json').write_text(json.dumps(p,indent=2)+'\n')
print(len(eligible),eligible[3199])

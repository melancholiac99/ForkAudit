import json
from pathlib import Path
from safetensors import safe_open
from transformers import AutoTokenizer
from assets import ROOT,PINS
from receipts import sha

def run():
    items={}
    for name in ('student','teacher'):
        folder=ROOT/name
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        cfg=json.loads((folder/'config.json').read_text())
        gen=json.loads((folder/'generation_config.json').read_text())
        with safe_open(folder/'model.safetensors',framework='pt',device='cpu') as f:
            shapes={k:list(f.get_slice(k).get_shape()) for k in f.keys()}
        samples=tok.apply_chat_template([dict(role='user',content='What is 2 + 2?')],tokenize=True,add_generation_prompt=True)
        assert samples[0]==tok.bos_token_id and tok.decode(samples).endswith('<think>\n')
        items[name]=dict(repo_revision=PINS[name][-1],model_sha256=sha(folder/'model.safetensors'),
            config_sha256=sha(folder/'config.json'),tokenizer_sha256=sha(folder/'tokenizer.json'),
            tokenizer_config_sha256=sha(folder/'tokenizer_config.json'),generation_sha256=sha(folder/'generation_config.json'),
            arch=cfg['architectures'],vocab_size=cfg['vocab_size'],model_max_positions=cfg['max_position_embeddings'],
            added_tokens=tok.get_added_vocab(),tokenizer_bos_eos_pad=[tok.bos_token_id,tok.eos_token_id,tok.pad_token_id],
            config_bos_eos=[cfg['bos_token_id'],cfg['eos_token_id']],generation_bos_eos=[gen['bos_token_id'],gen['eos_token_id']],
            demo_ids=samples, shapes=shapes)
    a,b=items.values()
    for k in ('arch','vocab_size','added_tokens','shapes','tokenizer_sha256','tokenizer_config_sha256','generation_sha256','demo_ids'):
        assert a[k]==b[k],k
    assert a['model_sha256']!=b['model_sha256'] and a['arch']==['Qwen2ForCausalLM']
    for entry in items.values():
        entry['parameter_count']=sum(__import__('math').prod(v) for v in entry.pop('shapes').values())
    Path(__file__).with_name('asset_manifest.json').write_text(json.dumps(items,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':run()

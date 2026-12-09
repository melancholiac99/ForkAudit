"""Left-padded greedy FP32 generation, with individual EOS accounting."""
import torch
from transformers import StoppingCriteria
from buffer_cache import buffered_cache


@torch.inference_mode()
def decode_batch(model, tok, prompts, cap, on_finished=None):
    width = max(map(len,prompts))
    x = torch.full((len(prompts),width),tok.pad_token_id,device='cuda',dtype=torch.long)
    mask = torch.zeros_like(x)
    for j,p in enumerate(prompts):
        x[j,-len(p):] = torch.tensor(p,device='cuda')
        mask[j,-len(p):] = 1
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos,int) else set(eos)
    class SaveCompleted(StoppingCriteria):
        def __init__(self):
            self.saved = set()

        def __call__(self, input_ids, scores, **kwargs):
            n = input_ids.shape[1] - width
            if n % 256 == 0:
                for j in range(len(prompts)):
                    if j in self.saved:
                        continue
                    chunk = input_ids[j, -256:].tolist()
                    end = next((k for k,t in enumerate(chunk) if t in stops), None)
                    if end is not None:
                        tokens = input_ids[j,width:width+n-256+end+1].tolist()
                        on_finished(j,tokens)
                        self.saved.add(j)
                if n % 1024 == 0:
                    print('generated',n,'completed within batch',len(self.saved),flush=True)
            return False

    hooks = [SaveCompleted()] if on_finished else []
    result = model.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=cap,
                            use_cache=True,past_key_values=buffered_cache(model.config) if len(prompts)>1 else None,pad_token_id=tok.pad_token_id,stopping_criteria=hooks)
    for tokens in result[:,width:].tolist():
        end = next((i+1 for i,t in enumerate(tokens) if t in stops),len(tokens))
        yield tokens[:end]


def verified_batch_size(model, tok, arm, out):
    """Use the batched path only after reproducing complete archived answers for this arm."""
    import json
    rows = []
    for path in out.glob(f'{arm}-*.json'):
        row = json.loads(path.read_text())
        if row.get('decode_batch_size', 1) == 1 and row['stopped'] and len(row['tokens']) <= 2500:
            rows.append(row)
    rows.sort(key=lambda row: (len(row['tokens']), row['id']))
    if len(rows) < 4:
        return 1
    controls = rows[:4]
    cap = max(len(row['tokens']) for row in controls) + 1
    replay = decode_batch(model, tok, [row['prompt'] for row in controls], cap)
    match = all(tokens == row['tokens'] for tokens,row in zip(replay, controls,strict=True))
    print('complete replay',arm,[r['id'] for r in controls],'matched',match,flush=True)
    return 4 if match else 1

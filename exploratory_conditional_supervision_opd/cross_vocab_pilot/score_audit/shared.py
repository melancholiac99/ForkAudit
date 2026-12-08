from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PILOT=HERE.parent
sys.path.insert(0,str(PILOT))
from common import BASE, MATH, STORE, STUDENT, TEACHER, digest, padded, question, save, tokenizer, tokens
from alignment import SpanCodec
from segments import common_segments
import json
import torch

def read(p):
    return json.loads(p.read_text())

DATA=STORE/'score-audit'
DATA.mkdir(exist_ok=True)

def net_at(path,device):
    from transformers import AutoModelForCausalLM
    dtype=torch.bfloat16 if device.startswith('cuda') else torch.float32
    net=AutoModelForCausalLM.from_pretrained(path,dtype=dtype,attn_implementation='sdpa',
                local_files_only=True,trust_remote_code=False).to(device).eval()
    return net.requires_grad_(False)

@torch.inference_mode()
def token_nll(net,rows,pad,device,slices):
    # Only select output rows that precede an observed continuation token.
    ids,mask=padded(rows,pad,device)
    hs=net.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    out=[]
    for i,(a,b) in enumerate(slices):
        logits=net.lm_head(hs[i,a-1:b-1]).float()
        ce=torch.nn.functional.cross_entropy(logits,ids[i,a:b],reduction='none')
        out.append(ce.cpu().double().numpy())
    return out

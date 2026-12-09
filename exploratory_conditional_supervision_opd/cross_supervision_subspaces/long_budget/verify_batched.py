import json
import torch
from run import configure, load_model, OUT, BASE, AutoTokenizer
from batch_decode import decode_batch

torch.set_float32_matmul_precision('highest')
model=load_model('Base')
tok=AutoTokenizer.from_pretrained(BASE)
configure(model,'nativeA',{})
rows=[json.loads((OUT/f'nativeA-{i}.json').read_text()) for i in (135,0,191,161)]
for row,tokens in zip(rows,decode_batch(model,tok,[row['prompt'] for row in rows],2048)):
    print(row['id'],len(tokens),len(row['tokens']),tokens==row['tokens'],flush=True)

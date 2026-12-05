"""Real-weight, CPU-only prefix and tokenizer check; no update or benchmark scoring."""
import gc
import json
from pathlib import Path
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from assets import ROOT

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    prompt=pq.read_table(ROOT/'probe.parquet',columns=['prompt']).column(0)[0].as_py()
    tok=AutoTokenizer.from_pretrained(ROOT/'student')
    ids=tok.apply_chat_template(prompt,add_generation_prompt=True)
    x=torch.tensor([ids])
    def load(state):
        return AutoModelForCausalLM.from_pretrained(ROOT/state,torch_dtype=torch.bfloat16,
                    attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False)
    student=load('student')
    y=student.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=4,do_sample=False,pad_token_id=tok.pad_token_id)
    lp=student(y,use_cache=False,logits_to_keep=y.size(1)-len(ids)+1).logits[0,:-1].float().log_softmax(-1)
    answer=y[0,len(ids):].tolist()
    assert lp.argmax(-1).tolist()==answer
    del student;gc.collect()
    teacher=load('teacher')
    lq=teacher(y,use_cache=False,logits_to_keep=len(answer)+1).logits[0,:-1].float().log_softmax(-1)
    assert lp.shape==lq.shape and not any(p.requires_grad for p in teacher.parameters())
    top=lp.topk(16)
    raw=(top.values.softmax(-1)*(top.values-lq.gather(-1,top.indices))).sum(-1)
    assert torch.isfinite(raw).all()
    Path(__file__).with_name('cpu_model_check.json').write_text(json.dumps(dict(
        probe_question_index=pq.read_table(ROOT/'probe.parquet').column('extra_info')[0].as_py()['index'],
        prompt_tokens=len(ids),student_greedy_token_ids=answer,prefix_alignment_all_match=True,
        vocab_logits=lp.size(-1),teacher_frozen=True,top16_score_per_position=raw.tolist(),
        device='cpu',dtype='bfloat16',optimizer_updates=0),indent=2)+'\n')
if __name__=='__main__':run()

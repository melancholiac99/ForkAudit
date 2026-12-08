import unittest

import torch
from design import SpanCodec, STUDENT, TEACHER, atomic, tokenizer
from run_step import first_step_delta


class StepTests(unittest.TestCase):
    def test_first_adamw(self):
        w=torch.tensor([.03, -.04, .02, .001],dtype=torch.float64)
        grad=torch.tensor([-.2, .43, 0., .3e-8],dtype=torch.float64)
        p=torch.nn.Parameter(w.clone())
        p.grad=grad*.73
        opt=torch.optim.AdamW([p],lr=1e-6,weight_decay=.01)
        opt.step()
        torch.testing.assert_close(p.detach(),w+first_step_delta(w,grad,.73),rtol=1e-12,atol=1e-15)

    def test_shared_prefix_scoring(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from score_step import evaluate
        from student_eval import student_margins
        torch.manual_seed(42)
        cfg=Qwen2Config(vocab_size=25,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                        num_attention_heads=2,num_key_value_heads=2)
        model=Qwen2ForCausalLM(cfg).eval()
        cases=[dict(qid='a',m=1,S=[[1,2,3],[1,2,4]]),
               dict(qid='a',m=2,S=[[1,2,3,4,5],[1,2,3,7,6]]),
               dict(qid='b',m=1,S=[[9,10],[9,8]])]
        ref=evaluate(model,cases,'S','cpu')
        torch.testing.assert_close(torch.tensor(student_margins(model,cases,'cpu')),torch.tensor(ref),atol=1e-6,rtol=1e-6)

    def test_real_atomic_units(self):
        s=tokenizer(STUDENT);c=SpanCodec(tokenizer(TEACHER))
        text='Okay, the numerator is 12.\n\n'
        ids=s.encode(text,add_special_tokens=False)
        rendered,ti,units=atomic(s,c,ids)
        self.assertEqual(rendered,text)
        self.assertEqual(set(z['kind'] for z in units),{'Strict','Mismatch'})
        for z in units:
            a,b=z['a'],z['b']
            self.assertEqual(c.native(text[:b]),tuple(ti[:z['u']]))
            self.assertEqual(s.decode(ids[:z['s']],clean_up_tokenization_spaces=False),text[:a])
            su={len(s.decode(ids[:n],clean_up_tokenization_spaces=False)) for n in range(z['s']+1,z['e'])}
            tu={len(c.decode(c.anchor+ti[:n])[1:]) for n in range(z['t']+1,z['u'])}
            self.assertFalse(su & tu)
            self.assertEqual(z['kind']=='Strict',z['e']-z['s']==z['u']-z['t']==1)


if __name__=='__main__':
    unittest.main()

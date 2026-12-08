import tempfile
import unittest

import torch

from alignment import SpanCodec
from segments import common_segments,matched_pairs
from common import TEACHER,STUDENT,tokenizer,tokens,message
from compute import Adam


class PilotTests(unittest.TestCase):
    def test_common_paths_and_pairs(self):
        s,t=tokenizer(STUDENT),tokenizer(TEACHER)
        codec=SpanCodec(t)
        prompt=tokens(t,message('Compute the sum.'))
        content='Since three of the roots of $p(x)$ are 1, 2, and 3, the remaining root is negative.'
        ids=s.encode(content,add_special_tokens=False)
        text,tid,spans=common_segments(s,codec,ids)
        self.assertEqual(text,content)
        self.assertEqual({x['kind'] for x in spans},{'aligned','mismatch'})
        for u in spans:
            self.assertEqual(s.decode(ids[:u['stop']]),text[:u['char_stop']])
            self.assertEqual(t.decode(prompt+list(tid[:u['teacher_stop']])),t.decode(prompt)+text[:u['char_stop']])
            self.assertEqual(codec.native(text[:u['char_start']]),tid[:u['teacher_start']])
        synthetic=[dict(start=0,stop=2,bytes=b,kind=k) for b,k in
                   [(4,'aligned'),(7,'aligned'),(6,'mismatch'),(9,'mismatch'),(30,'mismatch')]]
        self.assertEqual(matched_pairs(synthetic),[(0,2),(1,3)])

    def test_path_scores_against_individual_causal_forwards(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from train import batch_scores
        torch.manual_seed(2)
        net=LlamaForCausalLM(LlamaConfig(vocab_size=37,hidden_size=16,num_hidden_layers=1,
                              num_attention_heads=2,num_key_value_heads=1,intermediate_size=32)).eval()
        batch=[([5,2],(3,), (6,7)),([1,4],(),(9,)),([2,10,11],(2,), (19,22,3))]
        with torch.no_grad():
            actual=batch_scores(net,batch,0,'cpu')
            expected=[]
            for prompt,prefix,span in batch:
                path=prompt+list(prefix)
                total=0.
                for token in span:
                    total+=net(torch.tensor([path])).logits[0,-1].log_softmax(-1)[token].item()
                    path.append(token)
                expected.append(total)
        torch.testing.assert_close(torch.tensor(actual),torch.tensor(expected))

    def test_span_credit_conservation(self):
        from train import segment_loss
        logits=torch.linspace(-2,2,5*16).view(5,16).requires_grad_()
        lp=logits.log_softmax(-1)
        rank=torch.tensor([[0],[1],[3],[2],[4]])
        target=torch.tensor([[-8.],[-7.]])
        details=[]
        for arm in ('Direct-1','Functional-1'):
            loss,p,d=segment_loss(lp,rank,target,[2,3],arm)
            credited=-2*torch.autograd.grad(loss,lp,retain_graph=True)[0].sum(1)
            torch.testing.assert_close(credited[:2].sum(),d[0])
            torch.testing.assert_close(credited[2:].sum(),d[1])
            details.append((p,d))
        for left,right in zip(*details):
            torch.testing.assert_close(left,right)
        with self.assertRaises(ValueError):
            segment_loss(lp,rank,torch.zeros(5,1),[2,3],'Direct-1')

    def test_master_adam(self):
        net=torch.nn.Linear(5,3,bias=False).to(torch.bfloat16)
        ref=torch.nn.Parameter(net.weight.float().detach().clone())
        opt=torch.optim.AdamW([ref],lr=1e-6,weight_decay=.01,foreach=False)
        with tempfile.TemporaryDirectory() as folder:
            ours=Adam(net,folder)
            for step in range(1,4):
                net.weight.grad=torch.arange(15,dtype=torch.bfloat16).reshape(3,5)-7+step
                ref.grad=net.weight.grad.float().clone()
                torch.nn.utils.clip_grad_norm_([ref],1.)
                opt.step()
                ours.step(step)
                torch.testing.assert_close(ours.state[0].view_as(ref),ref,rtol=0,atol=1e-7)


if __name__=='__main__':
    unittest.main()

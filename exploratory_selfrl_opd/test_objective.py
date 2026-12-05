"""CPU checks against the pinned veRL score builder and policy loss, including padding."""
import ast
import sys
import unittest
from types import SimpleNamespace
import torch
from omegaconf import OmegaConf
from train import ROOT, REF
sys.path.insert(0,str(ROOT/'runtime/verl-full'))
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla,compute_token_reward_direct_advantage

def official_scores(lp,lq):
    path=REF/'vendor/overlays/verl-full/verl/workers/actor/dp_actor.py'
    node=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='compute_distillation_reward')
    needed=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in ('compute_reward_weights','form_distillation_scores')]
    case=next(n for n in node.body if isinstance(n,ast.If) and ast.unparse(n.test)=="strategy == 'only_stu'")
    ns=dict(torch=torch,S_logp=lp,T_on_S=lq,reward_weight_mode='student_p',is_forward_kl=False)
    exec(compile(ast.Module(body=needed+case.body,type_ignores=[]),str(path),'exec'),ns)
    return ns['rm_scores']

def upstream_loss(s,t,mask):
    lp=s.log_softmax(-1);ids=lp.detach().topk(16).indices
    selected=lp.gather(-1,ids)
    scores=official_scores(selected.detach(),t.detach().log_softmax(-1).gather(-1,ids))
    adv,_=compute_token_reward_direct_advantage(scores,mask)
    config=OmegaConf.create(dict(clip_ratio=.2,clip_ratio_high=.2,clip_ratio_low=.2,clip_ratio_c=3.))
    return compute_policy_loss_vanilla(selected.detach(),selected,adv,mask,config=config)[0]

class Checks(unittest.TestCase):
    def test_reference(self):
        torch.manual_seed(42)
        s=torch.randn(2,5,47,dtype=torch.float64,requires_grad=True)
        t=torch.randn_like(s,requires_grad=True)
        m=torch.tensor([[1,1,0,0,0],[1,1,1,1,0]],dtype=torch.float64)
        loss=upstream_loss(s,t,m);loss.backward()
        p=s.detach().softmax(-1);q=t.detach().softmax(-1)
        ids=p.topk(16).indices
        a=p.gather(-1,ids);b=q.gather(-1,ids)
        coef=a/a.sum(-1,keepdim=True)*(a.log()-b.log())
        analytic=(torch.zeros_like(p).scatter(-1,ids,coef)-p*coef.sum(-1,keepdim=True))*m.unsqueeze(-1)/m.sum()
        torch.testing.assert_close(loss,(coef.sum(-1)*m).sum()/m.sum())
        torch.testing.assert_close(s.grad,analytic)
        self.assertIsNone(t.grad)
        self.assertGreater(s.grad[0,0][~torch.isin(torch.arange(47),ids[0,0])].abs().sum().item(),0)
    def test_alignment(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.manual_seed(42)
        cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,eos_token_id=2,pad_token_id=2)
        s=Qwen2ForCausalLM(cfg).eval()
        t=Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
        prompt=torch.tensor([[2,2,8,9],[3,4,5,6]])
        pm=torch.tensor([[0,0,1,1],[1,1,1,1]])
        y=s.generate(prompt,attention_mask=pm,do_sample=False,max_new_tokens=3)[:,4:]
        y=torch.cat((y,torch.full((2,1),2)),1)
        ids=torch.cat((prompt,y),1)
        rm=(torch.cat([torch.zeros_like(y[:,:1]),(y[:,:-1]==2).long().cumsum(-1)],1)==0)
        am=torch.cat((pm,rm),1);pos=(am.cumsum(-1)-1).clamp_min(0)
        def pred(model):return model(ids,attention_mask=am,position_ids=pos).logits[:,3:-1]
        student=pred(s)
        with torch.no_grad():
            teacher=pred(t)
            for row in range(2):
                for step in torch.where(rm[row])[0].tolist():
                    prefix=torch.cat((prompt[row,pm[row].bool()],y[row,:step])).unsqueeze(0)
                    torch.testing.assert_close(student[row,step],s(prefix).logits[0,-1],atol=1e-5,rtol=1e-5)
        opt=torch.optim.AdamW(s.parameters(),lr=1e-6)
        before=s.lm_head.weight.detach().clone()
        upstream_loss(student,teacher,rm).backward();opt.step()
        self.assertFalse(torch.equal(before,s.lm_head.weight))
        self.assertTrue(all(p.grad is None for p in t.parameters()))

if __name__=='__main__':unittest.main()

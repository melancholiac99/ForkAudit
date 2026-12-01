"""Exercise the production microbatch mask, 32-row chunks and token-weight reduction on CPU."""
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from objective import NAMES, loss_rows, prefix_weights, regret
from runtime import ordinary_loss


class Backbone(nn.Embedding):
    def forward(self,input_ids,**kw):
        return SimpleNamespace(last_hidden_state=super().forward(input_ids))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=Backbone(47,8)
        self.lm_head=nn.Linear(8,47,bias=False).requires_grad_(False)

    def get_base_model(self):
        return self

    def disable_adapter(self):
        return nullcontext()

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self,**kw):
        return SimpleNamespace(hidden_states=[self.model(**kw).last_hidden_state])


class TestRuntime(unittest.TestCase):
    def test_padded_microbatch(self):
        torch.manual_seed(42)
        actor, teacher=Actor(), Actor()
        with torch.no_grad():
            teacher.lm_head.weight.mul_(10)
        sequences=[([2,3],[i%23 for i in range(37)]),([7,8,4,1],[5,2,6])]
        tr=SimpleNamespace(ordinary_teacher=teacher,eos=[1,2],sequences=sequences,
                           processing_class=SimpleNamespace(pad_token_id=0),
                           accelerator=SimpleNamespace(device='cpu',unwrap_model=lambda m:m),
                           counts=torch.zeros(8+len(NAMES),dtype=torch.float64))
        with patch.dict(os.environ,OPSD_ARM='FC-OPD-FKL'):
            actual=ordinary_loss(tr,actor,{'student_prompts':[None,None]})
        losses=[]; weights=[]
        for prompt,answer in sequences:
            ids=torch.tensor(prompt+answer)
            s=actor.lm_head(actor.model(ids).last_hidden_state[len(prompt)-1:-1])
            t=teacher.lm_head(teacher.model(ids).last_hidden_state[len(prompt)-1:-1])
            weights.append(prefix_weights(regret(t,torch.tensor(answer)),[len(answer)]))
            losses.append(loss_rows(s,t,'OPD-FKL'))
        w=torch.cat(weights)
        expected=torch.cat(losses).dot(w)/w.sum()
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,actor.model.weight)[0],
                                   torch.autograd.grad(expected,actor.model.weight)[0])
        self.assertEqual(tr.counts[3],40)
        torch.testing.assert_close(tr.counts[-2].float(),w.sum())
        self.assertGreater(tr.counts[-1],0)

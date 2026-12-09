"""Exercise the exact BPM and Mass losses on a Phi endpoint and a content-only row."""
import math
from pathlib import Path
import sys
import unittest

import torch
from transformers import AutoTokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import STUDENT, TEACHER
from objective import Objective


class StopLossTest(unittest.TestCase):
    def test_terminal_gradient_and_absent_terminal(self):
        torch.set_num_threads(2)
        pt,qt = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in (STUDENT,TEACHER)]
        head = torch.nn.Linear(1,len(qt),bias=False)
        with torch.no_grad():
            head.weight.zero_()
            head.weight[qt.eos_token_id,0] = math.log((len(qt)-2)*.1/.9)
        obj = Objective(pt,qt,head,'cpu')
        content = pt.encode('The answer is 3.',add_special_tokens=False)
        for stopped in (True,False):
            ids = content + ([32007] if stopped else [])
            teacher_ids,strict = obj.align(ids)
            hidden = torch.ones(len(teacher_ids)+1,1)
            logits = torch.zeros(len(ids),32064,requires_grad=True)
            with torch.no_grad():
                logits[-1,32007] = math.log(32063)
            for arm in ('BPM','Mass','Strict'):
                loss,_ = obj.loss(arm,logits,ids,teacher_ids,hidden,strict)
                grad, = torch.autograd.grad(loss,logits)
                if arm == 'Strict':
                    self.assertEqual(grad[-1,32007].item(),0.)
                else:
                    self.assertEqual(obj.args.last['total_stop_rows'],int(stopped))
                    if stopped:
                        # Two teacher stop IDs together carry about 0.1 vs student 0.5.
                        self.assertAlmostEqual(grad[-1,32007].item(),.4,places=4)


if __name__=='__main__':
    unittest.main()

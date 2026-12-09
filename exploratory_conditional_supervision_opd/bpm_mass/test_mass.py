import unittest
import torch
from transformers import AutoTokenizer

from common import STUDENT,TEACHER
from objective import Objective, redistribute


class MassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.pt,cls.qt=[AutoTokenizer.from_pretrained(p,local_files_only=True) for p in (STUDENT,TEACHER)]
        torch.manual_seed(42)
        cls.head=torch.nn.Linear(8,len(cls.qt),bias=False).requires_grad_(False)
        cls.o=Objective(cls.pt,cls.qt,cls.head,'cpu')

    def test_native_normalization_changes_bytes(self):
        # Bypass the student's text frontend and reproduce an actual on-policy
        # byte-fallback sequence containing U+2126 OHM SIGN.
        reply = [byte + 3 for byte in '100 Ω'.encode()]
        self.assertIsNone(self.o.align(reply))
        same = [byte + 3 for byte in '100 Ω'.encode()]
        self.assertIsNotNone(self.o.align(same))

    def test_formula(self):
        old=torch.tensor([[.75,.15,.10,0.],[.25,.05,.5,.2]])
        z=torch.tensor([[.3,.15,.1,.45],[.1,.05,.25,.6]]).log()
        result=redistribute(old,z,torch.tensor([0,1,2]),torch.tensor([0,1,2]),[])
        self.assertTrue(torch.allclose(result[0,:3],torch.tensor([.3,.15,.1])/.55))
        self.assertTrue(torch.equal(result[:,3],old[:,3]))
        self.assertTrue(torch.allclose(result.sum(-1),old.sum(-1)))

    def test_absent_exact_support(self):
        old=torch.tensor([[.1,.6,.3]])
        z=torch.tensor([[-float('inf'),-float('inf'),0.]])
        ids=torch.tensor([0,1])
        self.assertTrue(torch.equal(redistribute(old,z,ids,ids,[]),old))

    def test_real_tokenizers(self):
        for text in ['the first few terms are 12.',' Let’s divide $1200$ by 3.','The coefficients of the polynomial.']:
            ids=self.pt.encode(text,add_special_tokens=False)+[32007]
            ti,strict=self.o.align(ids)
            h=torch.randn(len(ti)+1,8)
            z=torch.randn(len(ids),32064,requires_grad=True)
            b,bn=self.o.loss('BPM',z,ids,ti,h,strict)
            m,mn=self.o.loss('Mass',z,ids,ti,h,strict)
            g=torch.autograd.grad(m-b,z)[0]
            self.assertEqual(bn,mn)
            self.assertGreater(g.norm(),0)
            other=[j for j in range(len(ids)) if j not in strict]
            self.assertTrue((g[other].abs()<1e-7).all())
            same,_=self.o.loss('Mass',z,ids,ti,h,{})
            self.assertTrue(torch.equal(same,b))

import unittest
import torch
from transformers import Phi3Config,Phi3ForCausalLM
from phi import branches


class TreeTest(unittest.TestCase):
    def test_residual_reversal(self):
        import numpy as np
        from results import select
        # Teacher ranks A above B in both questions, while residuals require opposite corrections.
        cases=[dict(i=i,j=1,a=[2,'a',[7],la,1],b=[3,'b',[4,5],lb,2]) for i,la,lb in
               [(0,-1.,-1.),(1,-1.,-1.65),(2,-1.,-1.1)]]
        pairs,base,res=select(cases,np.array([.6,.1,.11]))
        self.assertEqual(pairs.tolist(),[[0,1]])
        self.assertGreater(res[0],0);self.assertLess(res[1],0)

    def test_branch_scores(self):
        torch.manual_seed(42)
        cfg=Phi3Config(vocab_size=50,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
              num_attention_heads=4,num_key_value_heads=2,pad_token_id=0,bos_token_id=1,eos_token_id=2,
              max_position_embeddings=256,original_max_position_embeddings=256)
        net=Phi3ForCausalLM(cfg).eval()
        prompt=[1,4,5];obs=[15,6,8,3,20];paths=[(2,[4]),(0,[16,4,5]),(2,[8,3,7]),(4,[9,11]),(4,[9,13])]
        got=branches(net,prompt,obs,paths,'cpu')
        with torch.no_grad():
            for (j,path),v in zip(paths,got):
                n=len(prompt)+j
                x=torch.tensor([prompt+obs[:j]+path])
                logits=net(x).logits[0,n-1:-1]
                ref=-torch.nn.functional.cross_entropy(logits,x[0,n:],reduction='sum')
                self.assertAlmostEqual(float(ref),v,places=5)


if __name__=='__main__':
    unittest.main()

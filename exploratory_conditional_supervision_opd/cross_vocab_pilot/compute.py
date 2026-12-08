"""Bound GPU memory while retaining full-parameter AdamW with FP32 master weights and moments."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM



def student_model(path):
    net = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={'':0},
                  attn_implementation='sdpa', local_files_only=True).eval()
    return net


class Adam:
    def __init__(self, net, folder=None):
        self.params = list(net.parameters())
        self.size = sum(p.numel() for p in self.params)
        if folder is None:
            device = self.params[0].device
            self.state = [torch.empty(self.size,dtype=torch.float32,device=device),
                          torch.zeros(self.size,dtype=torch.float32,device=device),
                          torch.zeros(self.size,dtype=torch.float32,device=device)]
        else:
            self.state = [torch.from_file(str(Path(folder)/key),shared=True,size=self.size,dtype=torch.float32)
                      for key in ('master','mean','square')]
        i = 0
        for p in self.params:
            self.state[0][i:i+p.numel()].copy_(p.detach().flatten())
            i += p.numel()

    @torch.no_grad()
    def step(self, step):
        norms = [p.grad.detach().norm(dtype=torch.float32).item() for p in self.params]
        norm = sum(x*x for x in norms)**.5
        if not 0 < norm < float('inf'):
            raise ValueError(f'Invalid gradient norm {norm}')
        scale = min(1.,1./(norm+1e-6))
        offset = 0
        for p in self.params:
            flat = p.view(-1)
            grad = p.grad.view(-1)
            for start in range(0,p.numel(),2**20):
                end = min(start+2**20,p.numel())
                s = slice(offset+start,offset+end)
                values = [a[s].to(p.device) for a in self.state]
                w,m,v = values
                torch.optim._functional.adamw([w],[grad[start:end].float()*scale],[m],[v],[],
                    [torch.tensor(float(step-1))],foreach=False,amsgrad=False,beta1=.9,beta2=.999,
                    lr=1e-6,weight_decay=.01,eps=1e-8,maximize=False)
                for dest,src in zip(self.state,values):
                    dest[s].copy_(src)
                flat[start:end].copy_(w)
            offset += p.numel()
            p.grad = None
        return norm


def limits():
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select one released GPU with CUDA_VISIBLE_DEVICES')
    torch.cuda.set_per_process_memory_fraction(.90,0)
    torch.set_num_threads(2)

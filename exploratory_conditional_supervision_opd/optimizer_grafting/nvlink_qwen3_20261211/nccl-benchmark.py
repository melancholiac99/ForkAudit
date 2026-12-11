import os,time,torch
import torch.distributed as dist
r=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(r)
dist.init_process_group('nccl',device_id=torch.device('cuda',r))
for mb in (64,256):
 x=torch.ones(mb*1024*1024//4,device=f'cuda:{r}')
 for _ in range(5): dist.all_reduce(x)
 torch.cuda.synchronize()
 t=time.perf_counter()
 for _ in range(20): dist.all_reduce(x)
 torch.cuda.synchronize()
 s=(time.perf_counter()-t)/20
 if not r: print(f'{mb} MiB {s*1000:.3f} ms {mb*2**20/s/1e9:.2f} GB/s alg {1.5*mb*2**20/s/1e9:.2f} GB/s bus',flush=True)
dist.destroy_process_group()

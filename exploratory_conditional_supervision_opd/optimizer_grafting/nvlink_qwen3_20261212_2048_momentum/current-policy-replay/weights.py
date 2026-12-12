import hashlib,json,torch
from pathlib import Path
from torch.distributed.tensor import DTensor
results={}
for k in [10,25]:
    actor=Path(f'../momentum-50/checkpoints/global_step_{k}/actor')
    expected=json.loads(Path(f'verified-{k}.json').read_text())['weights']
    shards=[torch.load(actor/f'model_world_size_4_rank_{i}.pt',map_location='cpu',weights_only=False,mmap=True) for i in range(4)]
    assert all(set(s)==set(expected) for s in shards)
    for key,digest in expected.items():
        parts=[s[key] for s in shards]
        dim=0
        if isinstance(parts[0],DTensor):
            placement,=parts[0].placements
            assert placement.is_shard()
            dim=placement.dim
            parts=[t._local_tensor for t in parts]
        assert all(t.dtype==torch.float32 for t in parts)
        assert hashlib.sha256(torch.cat(parts,dim).contiguous().numpy()).hexdigest()==digest,key
    results[k]=len(expected)
    print(k,len(expected),'hashes match',flush=True)
Path('matched-weights.json').write_text(json.dumps(results)+'\n')

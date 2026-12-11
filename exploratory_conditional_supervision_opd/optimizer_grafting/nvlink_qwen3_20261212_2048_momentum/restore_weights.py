"""Read the FP32 inference weights in their canonical tensor order."""
import json

from safetensors import safe_open
import torch


def checkpoint_tensors(directory):
    index = json.loads((directory/'model.safetensors.index.json').read_text())['weight_map']
    observed = set()
    for shard in sorted(set(index.values())):
        with safe_open(directory/shard, framework='pt', device='cpu') as f:
            for key in f.keys():
                assert index[key] == shard and key not in observed
                tensor = f.get_tensor(key)
                assert tensor.dtype == torch.float32
                observed.add(key)
                yield key, tensor.to(torch.bfloat16)
    assert observed == set(index)

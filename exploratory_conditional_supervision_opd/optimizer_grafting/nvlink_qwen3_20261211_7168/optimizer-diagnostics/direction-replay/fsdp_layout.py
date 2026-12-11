"""Recreate the Qwen3 FSDP flattening order on CPU, without modifying checkpoints."""

import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import no_init_weights
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer


def build(base):
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.tie_weights()
    logical_params = {name: p.numel() for name, p in model.named_parameters()}
    assert model._no_split_modules == ['Qwen3DecoderLayer']
    assert len(logical_params) == 310 and 'lm_head.weight' not in logical_params
    wrap = partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer})
    with TemporaryDirectory(prefix='fa-replay-fsdp-') as folder:
        dist.init_process_group('gloo', init_method=f'file://{folder}/rendezvous', rank=0, world_size=1)
        try:
            wrapped = FSDP(model, device_id=torch.device('cpu'), use_orig_params=False,
                           auto_wrap_policy=wrap, sharding_strategy=ShardingStrategy.NO_SHARD)
            groups = {}
            for prefix, block in wrapped.named_modules():
                if not isinstance(block, FSDP) or block._handle is None:
                    continue
                flat = block._handle.flat_param
                prefix = '.'.join(part for part in prefix.split('.') if part != '_fsdp_wrapped_module')
                parameters = {'.'.join(filter(None, (prefix, name))): numel
                              for name, numel in zip(flat._fqns, flat._numels, strict=True)}
                assert not any(flat._is_padding_mask)
                assert flat.numel() == sum(parameters.values())
                groups[id(flat)] = list(parameters.items())
            ordered = [groups[id(p)] for p in wrapped.parameters()]
            assert dict(pair for group in ordered for pair in group) == logical_params
            return ordered
        finally:
            dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    layout = build(args.base)
    args.output.write_text(json.dumps(layout, indent=2) + '\n')

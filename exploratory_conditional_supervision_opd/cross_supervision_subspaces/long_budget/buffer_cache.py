"""Append FP32 attention keys and values without recopying the full prefix."""
from transformers.cache_utils import DynamicCache, DynamicLayer
import torch


class BufferedLayer(DynamicLayer):
    def update(self, key_states, value_states, cache_kwargs=None):
        old = self.get_seq_length() if self.is_initialized else 0
        end = old + key_states.shape[-2]
        if not self.is_initialized or self.storage_k.shape[-2] < end:
            shape = (*key_states.shape[:-2], ((end+1023)//1024)*1024, key_states.shape[-1])
            self.storage_k = key_states.new_empty(shape)
            self.storage_v = value_states.new_empty(shape)
            if old:
                self.storage_k[..., :old, :].copy_(self.keys)
                self.storage_v[..., :old, :].copy_(self.values)
            self.is_initialized = True
        self.storage_k[..., old:end, :].copy_(key_states)
        self.storage_v[..., old:end, :].copy_(value_states)
        self.keys = self.storage_k[..., :end, :]
        self.values = self.storage_v[..., :end, :]
        return self.keys, self.values


def buffered_cache(config):
    cache = DynamicCache(config=config)
    assert all(type(layer) is DynamicLayer for layer in cache.layers)
    cache.layers = [BufferedLayer() for _ in cache.layers]
    return cache

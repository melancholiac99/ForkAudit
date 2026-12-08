def load_weights(net,meta):
    import torch
    raw=torch.from_file(meta['path'],size=meta['size'],dtype=torch.bfloat16)
    tensors={name:raw.narrow(0,offset,count).reshape(shape) for name,offset,count,shape in meta['layout']}
    net.load_weights(tensors.items())
    params=dict(net.named_parameters())
    # Phi has fused QKV and gate/up in the same layout in HF and vLLM.
    for name,t in tensors.items():
        if name not in params or not torch.equal(t,params[name].cpu()):
            raise RuntimeError(f'Hot-reloaded parameter differs: {name}')
    return len(tensors)


class PolicyWeights:
    def load_bpm_policy(self,meta):
        return load_weights(self.get_model(),meta)

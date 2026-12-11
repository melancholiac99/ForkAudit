"""Stream full-vocabulary normalization across response positions on 40 GB devices."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def pack_ids(support, shape, response_len, indices):
    if support is None or support.ndim == 2:
        return support
    batch, length = shape
    if support.shape[1] != length:
        full = support.new_zeros(batch, length, support.shape[-1])
        full[:, -response_len-1:-1] = support
        support = full
    return support.flatten(0, 1)[indices]


@contextmanager
def compact_head(model, targets, support, k, temp, entropy, teacher=False):
    layer = model.lm_head

    def score(h, weight, sampled, ids):
        scores = F.linear(h, weight).float() / temp
        top = scores.detach().topk(k, dim=-1).indices if teacher or ids is None else ids
        chosen = top if ids is None else ids
        lp = scores.log_softmax(-1)
        sel = lp.gather(-1, chosen)
        ent = -(lp.exp() * lp).sum(-1, keepdim=True) if entropy else sel[:, :1]*0
        cols = [lp.gather(-1, sampled[:, None]), ent, top.float(), sel]
        if teacher:
            cols.append(lp.gather(-1, top))
        return torch.cat(cols, dim=-1)

    def project(hidden):
        h = hidden.squeeze(0)
        assert h.shape[0] == len(targets) and layer.bias is None
        parts = []
        for start in range(0, len(h), 256):
            sl = slice(start, start + 256)
            args = (h[sl], layer.weight, targets[sl], None if support is None else support[sl])
            if torch.is_grad_enabled():
                out = checkpoint(score, *args, use_reentrant=False)
            else:
                out = score(*args)
            parts.append(out)
        return torch.cat(parts).unsqueeze(0)

    with patch.object(layer, 'forward', project):
        yield


def adapt(actor, workers):
    p = actor.read_text()
    start = p.index('                output = self.actor_module(')
    end = p.index('                # gather log_prob if sp > 1', start)
    actor.write_text(p[:start] + """                from selfrl_chunked_head import compact_head, pack_ids
                assert top_k > 0 and not self.use_ulysses_sp and not self.use_fused_kernels
                support = pack_ids(student_top_k_ids, (batch_size, seqlen), response_length, indices)
                with compact_head(self.actor_module, input_ids_rmpad_rolled, support, top_k, logprob_temperature, calculate_entropy):
                    packed = self.actor_module(input_ids=input_ids_rmpad, attention_mask=None,
                        position_ids=position_ids_rmpad, use_cache=False, **multi_modal_inputs).logits.squeeze(0)
                log_probs = packed[:, 0]
                entropy_rmpad = packed[:, 1]
                topk_ids = packed[:, 2:2+top_k].long()
                topk_log_probs = packed[:, 2+top_k:]
""" + p[end:])
    p = workers.read_text()
    start = p.index('                output = reward_module(')
    end = p.index('                # pad it back', start)
    workers.write_text(p[:start] + """                from selfrl_chunked_head import compact_head, pack_ids
                assert strategy == "only_stu" and top_k > 0 and not self.use_ulysses_sp
                support = pack_ids(student_top_k_ids, (batch_size, seqlen), response_length, indices)
                with compact_head(reward_module, input_ids_rmpad_rolled, support, top_k, teacher_temperature, compute_entropy, teacher=True):
                    packed = reward_module(input_ids=input_ids_rmpad, attention_mask=None,
                        position_ids=position_ids_rmpad, use_cache=False, return_dict=True).logits.squeeze(0)
                rm_log_probs = packed[:, 0]
                local_entropy_rmpad = packed[:, 1] if compute_entropy else None
                local_teacher_top_k_ids = packed[:, 2:2+top_k].long()
                local_top_k_log_probs_on_student_ids = packed[:, 2+top_k:2+2*top_k]
                local_teacher_top_k_log_probs = packed[:, 2+2*top_k:]
                matches = support.unsqueeze(-1) == local_teacher_top_k_ids.unsqueeze(-2)
                local_valid_counts = torch.full_like(rm_log_probs, top_k, dtype=torch.long)
                local_overlap_mask = matches.any(-1).float()
                local_teacher_in_student_mask = matches.any(-2).float()
""" + p[end:])

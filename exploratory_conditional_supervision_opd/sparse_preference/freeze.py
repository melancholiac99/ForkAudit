import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from frozen_data import digest, load
from pairs import unqueried
from runtime_common import HERE, ROOT, prepare, execute, replace_once, save, sha
from sparse import ARMS, draw, signal

FIRST = 42001


def drive(worker, stage):
    from verl import DataProto
    sys.path.insert(0, str(HERE.parent/'functional_only'))
    from functional import components
    run = ROOT / ('frozen-'+stage)
    b = load(stage)
    valid = b['response_mask'].bool()
    s = b['student_top_k_log_probs'][valid]
    t = b.pop('teacher_on_student_log_probs')[valid]
    a = s.softmax(1)*(t-s)
    m, h, _ = components(s, a)
    data = DataProto.from_dict(tensors=b)
    data.meta_info.update(temperature=1., log_prob_top_k=16, global_token_num=b['attention_mask'].sum(1).tolist())
    def update(label, v):
        pad = torch.zeros_like(b['student_top_k_log_probs'])
        pad[valid] = v.to(pad)
        data.batch['advantages'] = pad
        data.meta_info['once_arm'] = label
        worker.update_actor(data)
    update('A', a)
    update('F', m+h)
    pair_metrics = {}
    draws = {}
    for seed in range(FIRST, FIRST+4):
        r = draw(s, seed)
        draws[str(seed)] = digest(r)
        d = t.gather(1, r)-s.gather(1, r)
        for arm in ARMS:
            label = f'{arm}_{seed}'
            update(label, signal(s, r, d, arm))
            if seed == FIRST:
                scores = {}
                for lane in range(4):
                    shard = torch.load(run/f'{label}-{lane}.pt', map_location='cpu')
                    assert scores.keys().isdisjoint(shard)
                    scores.update(shard)
                assert len(scores) == len(valid)
                post = torch.cat([scores[digest(seq)] for seq in b['input_ids']])
                assert post.shape == s.shape and post.isfinite().all()
                pair_metrics[arm] = unqueried(s, t, post, r)
    rows = [json.loads(line) for line in (run/'gradients.jsonl').read_text().splitlines()]
    assert [v['label'] for v in rows] == ['A','F']+[f'{x}_{i}' for i in range(FIRST,FIRST+4) for x in ARMS]
    expected = json.loads((HERE.parent/'mechanism/aggregation/results.json').read_text())[stage]['signals']['A']['aggregate']
    assert abs(rows[0]['norm']**2/expected-1) < .002
    save(HERE/f'frozen_{stage}.json', dict(stage=stage, paired_rank_sha256=draws,
             gradients=rows, unqueried=pair_metrics, optimizer='AdamW, empty initial moments',
             script_sha256=sha(HERE/'freeze.py')))


def before(actor, arm):
    from measure import before as historical_before
    historical_before(actor, arm)


def logits(actor, lp, loss, inputs):
    mask = inputs['response_mask'].bool()
    sampled = inputs['student_top_k_log_probs'][mask]
    actor.once_score_diff = max(actor.once_score_diff, (lp.detach()[mask]-sampled).abs().max().item())
    actor.once_layout.update(inputs['input_ids'].contiguous().cpu().numpy().tobytes())


@torch.no_grad()
def finish(actor, label, directory, micro_batches):
    run = Path(directory)
    assert actor.once_score_diff == 0, actor.once_score_diff
    layout = actor.once_layout.hexdigest()
    if label == 'A':
        actor.common_layout = layout
    assert layout == actor.common_layout
    params = actor.once_params
    grads = [p.grad.detach() for p in params if p.numel()]
    refs = actor.once_refs
    if label in ('A','F'):
        refs[label] = [g.cpu().clone() for g in grads]
    names = list(refs)
    sums = torch.zeros(1+2*len(names), device='cuda', dtype=torch.double)
    for k, grad in enumerate(grads):
        for start in range(0, grad.numel(), 262144):
            sl = slice(start, start+262144)
            g = grad.flatten()[sl].double()
            sums[0] += g.dot(g)
            for i, name in enumerate(names):
                ref = refs[name][k].flatten()[sl].to(g)
                sums[1+2*i] += (g-ref).square().sum()
                sums[2+2*i] += ref.dot(ref)
    dist.all_reduce(sums)
    norm = sums[0].sqrt()
    result = dict(label=label, norm=norm.item(), relative_error={
        name:(sums[1+2*i]/sums[2+2*i]).sqrt().item() for i, name in enumerate(names)})
    actor.selfrl_move = 0.
    if label in ('A','F') or label.endswith('_'+str(FIRST)):
        native = actor._optimizer_step()
        torch.testing.assert_close(native.double(), norm, rtol=.0003, atol=.00003)
        result['actual_adamw_norm'] = actor.selfrl_move
        assert actor.selfrl_move > 0
        if label not in ('A','F'):
            output = {}
            actor.actor_module.eval()
            for mb in micro_batches:
                inputs = dict(mb.to('cuda').batch)
                lp = actor._forward_micro_batch(inputs, temperature=1., calculate_entropy=False,
                        top_k=16, student_top_k_ids=inputs['student_top_k_ids'])[3]
                for seq, mask, score in zip(inputs['input_ids'], inputs['response_mask'], lp, strict=True):
                    output[digest(seq)] = score[mask.bool(), :16].cpu()
            # FSDP retains root weights after an inference-only forward.
            # Release the gathered copy before restoring the pre-step shards.
            actor.actor_module._handle.reshard(True)
            actor.actor_module.train()
            torch.save(output, run/f'{label}-{dist.get_rank()}.pt')
        actor.actor_optimizer.state.clear()
        for p, initial in zip(params, actor.once_init, strict=True):
            p.copy_(initial)
    if dist.get_rank() == 0:
        with (run/'gradients.jsonl').open('a') as f:
            print(json.dumps(result, allow_nan=False), file=f)
    return norm.float()


def launch(stage):
    run, backend, cmd = prepare(stage, 'frozen-'+stage)
    # Each launch recomputes its paired table from the same archived tensors.
    (run/'gradients.jsonl').write_text('')
    actor = backend/'verl/workers/actor/dp_actor.py'
    src = replace_once(actor.read_text(), 'from diagnostic import before,logits,finish',
                       f'import sys\n        sys.path.insert(0,{str(HERE)!r})\n        from freeze import before,logits,finish')
    import re
    original, = re.findall(r"grad_norm=finish\(self,arm,'[^']+'\)", src)
    actor.write_text(replace_once(src, original, f'grad_norm=finish(self,arm,{str(run)!r},micro_batches)'))
    driver = backend/'verl/trainer/ppo/ray_trainer.py'
    driver.write_text(replace_once(driver.read_text(), '        # perform validation before training',
        f'        import sys\n        sys.path.insert(0,{str(HERE)!r})\n        from freeze import drive\n'
        f'        return drive(self.actor_rollout_wg,{stage!r})\n\n        # perform validation before training'))
    execute(run, backend, cmd)
    assert (HERE/f'frozen_{stage}.json').is_file()


if __name__ == '__main__':
    for stage in sys.argv[1:]:
        assert stage in ('base','A25')
        launch(stage)

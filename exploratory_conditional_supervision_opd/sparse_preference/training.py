"""Integrate a scalar teacher RPC into the historical FSDP trainer."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from runtime_common import BASE, HERE, ROOT, VOL, execute, prepare, replace_once, save, sha
from sparse import ARMS, draw, signal


@contextmanager
def queried_head(module, ids):
    layer = module.lm_head
    assert ids.ndim == 2 and ids.shape[1] == 1 and layer.bias is None

    def project(hidden):
        rows = hidden.squeeze(0)
        assert len(rows) == len(ids)
        result = torch.zeros_like(ids, dtype=torch.float32)
        valid = torch.where(ids[:, 0] >= 0)[0]
        for take in valid.split(256):
            scores = linear(rows[take], layer.weight).float()
            result[take] = scores.log_softmax(-1).gather(1, ids[take])
        return result.unsqueeze(0)

    with patch.object(layer, 'forward', project):
        yield


def reward(worker, batch, step, arm):
    mask = batch.batch['response_mask'].bool()
    student = batch.batch['student_top_k_log_probs'][mask]
    rank = draw(student.cpu(), 42000 + step).to(student.device)
    ids = batch.batch['student_top_k_ids'][mask].gather(1, rank)
    request = batch.select(batch_keys=['responses','input_ids','attention_mask','position_ids',
                                       'response_mask','old_log_probs'])
    query = torch.full((*mask.shape, 1), -1, dtype=ids.dtype, device=ids.device)
    query[mask] = ids
    request.batch['student_top_k_ids'] = query
    response = worker.compute_rm_score(request).batch
    assert set(response.keys()) == {'queried_logp'}
    q = response['queried_logp'].to(student.device)
    assert q.shape == query.shape and q[mask].isfinite().all()
    feedback = q[mask] - student.gather(1, rank)
    result = torch.zeros_like(batch.batch['student_top_k_log_probs'])
    result[mask] = signal(student, rank, feedback, arm)
    assert result.isfinite().all()
    return result, int(mask.sum())


def patch_backend(backend, arm):
    worker = backend/'verl/workers/fsdp_workers.py'
    src = worker.read_text()
    a = src.index('                from selfrl_chunked_head import compact_head, pack_ids', src.index('class RewardModelWorker'))
    b = src.index('            else:\n', src.index('                rm_log_probs = full_log_probs.squeeze', a))
    src = src[:a] + '''                from training import queried_head
                assert strategy == 'only_stu' and teacher_temperature == 1 and not self.use_ulysses_sp
                assert student_top_k_ids.shape == (batch_size, response_length, 1)
                slots = student_top_k_ids.new_full((batch_size, seqlen, 1), -1)
                slots[:, -response_length-1:-1] = student_top_k_ids
                queried = slots.flatten(0, 1)[indices]
                with queried_head(reward_module, queried):
                    values = reward_module(input_ids=input_ids_rmpad, attention_mask=None,
                        position_ids=position_ids_rmpad, use_cache=False, return_dict=True).logits.squeeze(0)
                dense = pad_input(values, indices=indices, batch=batch_size, seqlen=seqlen)
                score = dense[:, -response_length-1:-1]
                return score.squeeze(-1), score, None, None, None, None, None, None
''' + src[b:]
    # This isolated teacher worker accepts only the one-ID API.
    src = replace_once(src, '             student_top_k_log_probs = data.batch["student_top_k_log_probs"]',
                       '             assert student_top_k_ids.shape[-1] == 1 and self.use_remove_padding')
    src = replace_once(src, 'output = DataProto.from_dict(tensors=tensors)\n\n        # https://',
                       'assert set(tensors) == {"teacher_on_student_log_probs"}\n'
                       '            output = DataProto.from_dict(tensors={"queried_logp": teacher_on_student_logp})\n\n        # https://')
    worker.write_text(src)
    driver = backend/'verl/trainer/ppo/ray_trainer.py'
    src = driver.read_text()
    a = src.index('                            with marked_timer("compute_rm_score"')
    b = src.index('                    from verl.trainer.ppo.rollout_corr_helper', a)
    driver.write_text(src[:a] + f'''                            from training import reward
                            reward_tensor, count = reward(self.rm_wg, batch, self.global_steps, {arm!r})
                            metrics['sparse/queried_positions'] = count
                            reward_extra_infos_dict = {{}}

''' + src[b:])
    for name in ('training.py','runtime_common.py','sparse.py'):
        shutil.copyfile(HERE/name, backend/name)
    for path in (worker, driver):
        compile(path.read_text(), str(path), 'exec')


def main(arm, prepare_only):
    if not prepare_only:
        for stage in ('base','A25'):
            for prefix in ('local','frozen'):
                report = json.loads((HERE/f'{prefix}_{stage}.json').read_text())
                assert report.get('stage', report.get('checkpoint')) == stage
    run, backend, cmd = prepare('formal', arm)
    patch_backend(backend, arm)
    ckpt = Path(os.getenv('SPARSE_CHECKPOINT_ROOT','/dev/shm/sparse-opd-checkpoints')) / arm
    cmd = [f'trainer.default_local_dir={ckpt}' if x.startswith('trainer.default_local_dir=') else
           'trainer.save_freq=25' if x=='trainer.save_freq=50' else x for x in cmd]
    save(run/'argv.json', cmd)
    if prepare_only:
        return
    if ckpt.exists() or (run/'driver.jsonl').exists():
        raise FileExistsError(f'Preserve prior training outputs in {run} and {ckpt}')
    inputs = json.loads((HERE.parents[1]/'exploratory_short_prefix_opd/inputs.json').read_text())
    models = json.loads((HERE.parents[1]/'exploratory_selfrl_opd/asset_manifest.json').read_text())
    paths = {BASE/'train.parquet': inputs['train.parquet']}
    for role in ('teacher','student'):
        paths[BASE/role/'model.safetensors'] = models[role]['model_sha256']
        paths[BASE/role/'tokenizer.json'] = models[role]['tokenizer_sha256']
    for path, expected in paths.items():
        assert sha(path) == expected, path
    save(run/'inputs.json', dict(verified_inputs={str(k):v for k,v in paths.items()},
        historical_formal_argv=sha(VOL/'functional-only/formal/argv.json'),
        generated_backend={name:sha(backend/name) for name in ('verl/trainer/ppo/ray_trainer.py',
             'verl/workers/fsdp_workers.py','verl/workers/actor/dp_actor.py','sparse.py','training.py')}))
    execute(run, backend, cmd)
    rows = [json.loads(x) for x in (run/'driver.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(1,51))
    for row in rows:
        data = row['data']
        assert data['sparse/queried_positions'] == data['selfrl/response_tokens']
        assert all(math.isfinite(data[k]) and data[k] > 0 for k in ('actor/grad_norm','selfrl/parameter_move_l2'))
    for step in (25,50):
        assert len(list((ckpt/f'global_step_{step}/actor').glob('model_world_size_4_rank_*.pt'))) == 4
    save(run/'verified.json', dict(arm=arm, steps=50, checkpoints=str(ckpt)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    main(args.arm, args.prepare_only)

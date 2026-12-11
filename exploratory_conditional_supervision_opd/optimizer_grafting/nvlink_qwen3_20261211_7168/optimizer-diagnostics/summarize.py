import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import yaml

ARMS = ('adam', 'graft')
CHECKPOINTS = (10, 25, 50)


def load(path):
    return json.loads(path.read_text())


def jsonl(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        lines = stream.readlines()
    return [json.loads(line) for line in lines if line.endswith('\n')]


def read_training(root):
    result = {}
    for arm in ARMS:
        optimizer, metrics = {}, {}
        for end in (10, 50):
            folder = root / f'{arm}-{end}'
            for row in jsonl(folder / 'optimizer.jsonl'):
                step = row['step']
                assert row['arm'] == arm and step not in optimizer and row['logical_tensors'] == 310
                assert row['update_norm'] > 0 and math.isfinite(row['update_norm'])
                optimizer[step] = row['update_norm']
            for row in jsonl(folder / 'driver.jsonl'):
                step, data = row['step'], row['data']
                if 'actor/grad_norm' not in data:
                    continue
                assert step not in metrics
                metrics[step] = data
        assert sorted(metrics) == list(range(1, len(metrics)+1))
        assert metrics.keys() <= optimizer.keys()
        with (root / f'{arm}-10' / 'resolved.yaml').open() as stream:
            cfg = yaml.safe_load(stream)
        response_count = cfg['data']['train_batch_size'] * cfg['actor_rollout_ref']['rollout']['n']
        gpus = cfg['trainer']['n_gpus_per_node']
        threshold = cfg['actor_rollout_ref']['actor']['grad_clip']
        distance = gpu_hours = 0.0
        response_total = input_total = clip_count = 0
        result[arm] = []
        for step, row in sorted(metrics.items()):
            distance += optimizer[step]
            response_tokens = round(row['response_length/mean'] * response_count)
            input_tokens = int(row['perf/total_num_tokens'])
            assert input_tokens >= response_tokens
            response_total += response_tokens
            input_total += input_tokens
            gpu_hours += gpus * row['timing_s/step'] / 3600
            clipped = row['actor/grad_norm'] > threshold
            clip_count += clipped
            result[arm].append(dict(
                arm=arm, step=step,
                onpolicy_entropy=row['actor/entropy'],
                preclip_grad_norm=row['actor/grad_norm'],
                onpolicy_loss=-row['critic/advantages/mean_sum_over_k'],
                update_norm=optimizer[step], cumulative_path=distance,
                response_tokens_mean=row['response_length/mean'],
                rollout_responses=response_count,
                response_tokens_step=response_tokens, response_tokens_cumulative=response_total,
                nonpadding_input_tokens_step=input_tokens, nonpadding_input_tokens_cumulative=input_total,
                rollout_cap_rate=row['response_length/clip_ratio'],
                rollout_zero_length_rate=row['response/aborted_ratio'],
                rollout_nonempty_below_cap=1.0-row['response_length/clip_ratio']-row['response/aborted_ratio'],
                grad_clip_threshold=threshold, grad_clipped=clipped, grad_clipped_fraction=clip_count / step,
                step_seconds=row['timing_s/step'], step_counted_gpu_hours=gpu_hours,
                train_max_allocated_gib=row['perf/max_memory_allocated_gb'],
                train_max_reserved_gib=row['perf/max_memory_reserved_gb'],
            ))
    return result


def write(path, payload):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def elapsed_allocation_hours(root, arm, step):
    segments = [(root/f'{arm}-10', 10)]
    if step > 10:
        segments.append((root/f'{arm}-50', step))
    total = 0.0
    for directory, end in segments:
        launch = directory/'launch.log'
        birth = int(subprocess.check_output(['stat', '-c', '%W', str(launch)], text=True))
        if birth <= 0:
            return None
        checkpoint = directory/'checkpoints'/f'global_step_{end}'/'data.pt'
        end_time = checkpoint.stat().st_mtime
        assert end_time > birth
        with (directory/'resolved.yaml').open() as stream:
            gpus = yaml.safe_load(stream)['trainer']['n_gpus_per_node']
        total += gpus * (end_time-birth) / 3600
    return total


def aggregate(fixed, train, checkpoints, root):
    base = fixed['base']
    keys = [(row['qid'], row['tokens']) for row in base]
    tokens = np.array([row['tokens'] for row in base])
    draws = np.random.default_rng(42).integers(len(tokens), size=(10000,len(tokens)))
    sampled_tokens = tokens[draws].sum(axis=1)
    base_loss_sum = np.array([row['loss_sum'] for row in base])

    def stats(vector):
        sampled = vector[draws].sum(axis=1) / sampled_tokens
        return dict(mean=float(vector.sum()/tokens.sum()),
                    ci95=np.percentile(sampled, [2.5, 97.5]).tolist())

    result = {'tokens': int(tokens.sum()), 'questions': len(keys), 'missing_checkpoints': [5],
              'base': {'fixed_loss': stats(base_loss_sum),
                       'fixed_kl_to_base': stats(np.zeros(len(base))) if 'kl_to_base_sum' in base[0] else None,
                       'fixed_entropy': stats(np.array([row['entropy_sum'] for row in base]))
                       if 'entropy_sum' in base[0] else None},
              'checkpoints': {}}
    for step in checkpoints:
        result['checkpoints'][step] = entry = {}
        vectors, loss_vectors, entropy_vectors = {}, {}, {}
        for arm in ARMS:
            rows = fixed[f'{arm}_{step}']
            assert [(row['qid'], row['tokens']) for row in rows] == keys
            endpoint = train[arm][step-1]
            update_path = endpoint['cumulative_path']
            resources = {k: endpoint[k] for k in (
                'response_tokens_cumulative', 'nonpadding_input_tokens_cumulative',
                'step_counted_gpu_hours', 'grad_clipped_fraction')}
            resources['allocated_gpu_hours_to_save'] = elapsed_allocation_hours(root, arm, step)
            resources.update({k: max(row[k] for row in train[arm][:step]) for k in (
                'train_max_allocated_gib', 'train_max_reserved_gib')})
            loss_sum = np.array([row['loss_sum'] for row in rows])
            loss_vectors[arm] = loss_sum
            improvement = base_loss_sum-loss_sum
            efficiency = improvement/update_path
            vectors[arm] = efficiency
            entropy = (np.array([row['entropy_sum'] for row in rows])
                       if 'entropy_sum' in rows[0] else None)
            kl = (np.array([row['kl_to_base_sum'] for row in rows])
                  if 'kl_to_base_sum' in rows[0] else None)
            if entropy is not None:
                entropy_vectors[arm] = entropy
            allocation = resources['allocated_gpu_hours_to_save']
            entry[arm] = dict(update_path=update_path, fixed_loss=stats(loss_sum), resources=resources,
                              loss_gain_per_million_response_tokens=stats(
                                  improvement*1_000_000/resources['response_tokens_cumulative']),
                              loss_gain_per_allocated_gpu_hour=stats(improvement/allocation) if allocation else None,
                              fixed_kl_to_base=stats(kl) if kl is not None else None,
                              improvement=stats(improvement), cumulative_efficiency=stats(efficiency),
                              fixed_entropy=stats(entropy) if entropy is not None else None)
        entry['grafting_minus_adam_efficiency'] = stats(vectors['graft']-vectors['adam'])
        entry['grafting_minus_adam_fixed_loss'] = stats(loss_vectors['graft']-loss_vectors['adam'])
        if entropy_vectors:
            entry['grafting_minus_adam_fixed_entropy'] = stats(entropy_vectors['graft']-entropy_vectors['adam'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--available', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / 'optimizer-diagnostics'
    train = read_training(root)
    tmp = out / 'online.partial'
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(train['adam'][0]))
        writer.writeheader()
        for rows in train.values():
            writer.writerows(rows)
    tmp.replace(out / 'online.csv')

    if args.available:
        old = load(root / 'eval-step10' / 'fixed-prefix-results.json')['per_question']
        fixed = {'base': old['base'], **{f'{a}_10': old[a] for a in ARMS}}
        checkpoints = (10,)
    else:
        assert all(len(train[arm]) == 50 for arm in ARMS)
        fixed = load(out / 'fixed-metrics.json')
        old = load(root / 'eval-step10' / 'fixed-prefix-results.json')['per_question']
        for old_key, new_key in [('base', 'base'), ('adam', 'adam_10'), ('graft', 'graft_10')]:
            assert len(old[old_key]) == len(fixed[new_key])
            for previous, new in zip(old[old_key], fixed[new_key], strict=True):
                assert previous['qid'] == new['qid'] and previous['tokens'] == new['tokens']
                assert math.isclose(previous['loss_sum'], new['loss_sum'], abs_tol=5e-4), (old_key, previous, new)
        checkpoints = CHECKPOINTS
    result = aggregate(fixed, train, checkpoints, root)
    name = 'efficiency-step10.json' if args.available else 'efficiency.json'
    write(out / name, result)
    print(json.dumps(result, ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

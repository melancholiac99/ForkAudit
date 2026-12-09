"""Continue archived greedy outputs on one GPU, verifying reconstructed checkpoints."""
import hashlib
import os
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, STUDENT, data, design, eval_msg, hash_ids, save, template

OUT = ROOT / 'long-budget'
ARMS = {'Base': 10, 'BPM': 79, 'Mass': 71, 'Strict': 111}
CAP = 8192
SHORT = 2048


def previous(arm):
    return ROOT / 'engine/Base-eval.out.json' if arm == 'Base' else ROOT / arm / 'evaluation.json'


def restore(engine, arm, key, directory):
    import numpy as np
    import torch
    from safetensors import safe_open

    archive = ROOT / arm / 'weights.xor'
    manifest = design.read(archive.with_suffix('.json'))
    assert design.sha(archive) == manifest['sha256']
    files = design.read(STUDENT / 'model.safetensors.index.json')['weight_map']
    path = directory / 'policy.bf16'
    layout = []
    digest = hashlib.sha256()
    with archive.open('rb') as src, path.open('wb') as sink:
        for name, shape, offset, nbytes in manifest['layout']:
            assert src.tell() == offset
            with safe_open(STUDENT / files[name], framework='pt') as weights:
                base = weights.get_tensor(name).view(torch.int16).numpy()
                assert list(base.shape) == shape
                delta = np.frombuffer(zlib.decompress(src.read(nbytes)), dtype=np.int16).reshape(shape)
                array = np.bitwise_xor(base, delta)
                layout.append((name, sink.tell() // 2, array.size, shape))
                buf = memoryview(array).cast('B')
                sink.write(buf)
                digest.update(buf)
        assert not src.read(1)
    sha = digest.hexdigest()
    assert key == f'{arm}-eval-{sha[:16]}'
    meta = dict(path=str(path), size=path.stat().st_size // 2, layout=layout)
    assert engine.collective_rpc('load_bpm_policy', args=(meta,)) == [len(layout)]
    return sha


def finish_reason(reason, ids, stops):
    # The vLLM scheduler reports length when the last available token is EOS.
    return 'stop' if reason == 'length' and ids[-1] in stops else reason


def main(arms=None):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(STUDENT, local_files_only=True)
    _, questions = data()
    prompts = [template(tok, eval_msg(q)) for q in questions]
    ids = [q['unique_id'] for q in questions]
    stops = design.read(STUDENT / 'generation_config.json')['eos_token_id']
    engine = LLM(model=str(STUDENT), dtype='bfloat16', max_model_len=CAP + max(map(len, prompts)),
                 worker_extension_cls='engine_weights.PolicyWeights', tensor_parallel_size=1,
                 gpu_memory_utilization=.91, enforce_eager=True, enable_prefix_caching=False,
                 disable_log_stats=True, max_num_seqs=12, seed=42)
    with tempfile.TemporaryDirectory(dir=os.environ.get('BPM_SCRATCH', '/tmp')) as scratch:
        for arm, expected in (ARMS if arms is None else arms).items():
            src = previous(arm)
            old = design.read(src)
            assert old['prompt_hash'] == hash_ids(prompts) and [r['id'] for r in old['rows']] == ids
            assert all(len(r['ids']) == r['length'] and r['reason'] in ('length','stop') for r in old['rows'])
            selected = [i for i,r in enumerate(old['rows']) if finish_reason(r['reason'], r['ids'], stops) == 'length']
            assert len(selected) == expected and all(old['rows'][i]['length'] == SHORT for i in selected)
            dest = OUT / arm
            dest.mkdir(exist_ok=True, parents=True)
            source_hash = design.sha(src)
            def valid(i):
                path = dest / f'{i:03d}.json'
                if not path.exists():
                    return False
                row = design.read(path)
                assert row['id'] == ids[i] and row['source_sha256'] == source_hash
                assert row['cap'] == CAP and row['reason'] in ('length', 'stop')
                assert 0 < len(row['suffix']) <= CAP-SHORT
                assert row['reason'] != 'length' or len(row['suffix']) == CAP-SHORT
                return True
            pending = [i for i in selected if not valid(i)]
            if pending:
                policy = restore(engine, arm, old['key'], Path(scratch)) if arm != 'Base' else 'Base'
                params = SamplingParams(temperature=0., top_k=-1, top_p=1., stop_token_ids=stops,
                                        max_tokens=CAP-SHORT)
                for start in range(0, len(pending), 12):
                    batch = pending[start:start+12]
                    inputs = [{'prompt_token_ids': prompts[i] + old['rows'][i]['ids']} for i in batch]
                    results = engine.generate(inputs, params, use_tqdm=False)
                    for i, inp, result in zip(batch, inputs, results, strict=True):
                        assert result.prompt_token_ids == inp['prompt_token_ids']
                        out = result.outputs[0]
                        save(dest / f'{i:03d}.json', dict(id=ids[i], policy=policy, cap=CAP,
                             source_sha256=source_hash, reason=out.finish_reason, suffix=list(out.token_ids)))
                        assert valid(i)
                    print(arm, start+len(batch), '/', len(pending), flush=True)
            assert all(valid(i) for i in selected)
            print(arm, 'complete', flush=True)


if __name__ == '__main__':
    main()

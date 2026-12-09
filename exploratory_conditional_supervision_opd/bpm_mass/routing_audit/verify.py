"""Validate saved measurements and summarize denominators without model dependencies."""
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def verify():
    replay = read(HERE / 'replay.json')
    chain = read(HERE / 'chain.json')
    paths = read(HERE / 'paths.json')
    raw = read(HERE.parent.parent / 'bpm_candidates' / 'routes.json')['positions']
    first = read(HERE.parent / 'first_batch.json')['first_step']['routing']
    key = lambda r: (r['id'], r['index'])
    archive_key = lambda r: (r['id'], r['student_index'])
    assert len(replay) == len(set(map(key, replay))) == len(raw) == 192
    assert set(map(key, replay)) == set(map(archive_key, raw))
    raw_flips = {archive_key(r) for r in raw if r['exact_top_id'] != r['routed_top_id']}
    final_flips = {key(r) for r in replay if r['BPM']['final_top'] != r['Mass']['final_top']}
    assert raw_flips <= final_flips == set(map(key, paths))
    for r in replay + chain:
        assert r['outside_max_delta'] == r['residual_delta'] == 0
        assert abs(r['shared_total_delta']) < 2e-6
        assert 0 <= r['cross_byte_tv'] <= r['post_tv'] + 1e-10
        for arm in ('Mass', 'BPM'):
            v = r[arm]
            assert v['minimum'] >= 0 and abs(v['row_sum']-1) < 3e-6
            assert v['clipped'] == 0 and v['teacher_byte_tv'] >= 0
    assert chain and all(r['Mass']['correction_l1'] > 0 and r['BPM']['correction_l1'] > 0 for r in chain)
    assert all(r['committed_prefix_preserved'] and r['prefix_roundtrip'] and r['student_pieces'] for r in paths)
    assert all(r['bpm'] == r['student_pieces'][0] for r in paths if key(r) in raw_flips)
    held = read(HERE / 'head.json')
    for arm in ('Mass','BPM','byte_events','shared_event','matched_blend'):
        folds = [r for r in held if r['arm'] == arm]
        assert len(folds) == len({r['held'] for r in folds}) == 8
        assert all(r['train_sites'] == 168 and r['held_sites'] == 24 for r in folds)
        assert sum(r['margin_sites'] for r in folds) == 192
        assert sum(len(r['same_byte_gains']) for r in folds) == 171
        assert sum(len(r['near_same_byte_gains']) for r in folds) == 70
        assert all(math.isfinite(r[k]) for r in folds for k in ('ce_gain_per_unit_head','margin_gain_per_unit_head'))
    extra = read(HERE / 'new_pair_paths.json')
    eligible = [r for r in extra if r['witnesses'] >= 2]
    results = dict(old_archive_flips=len(raw_flips), replay_flips=len(final_flips),
                   clipping_test_rows=len(chain), first_batch_low_A_share=first[3]/first[0],
                   old_byte_fraction=sum(r['cross_byte_tv'] for r in replay)/sum(r['post_tv'] for r in replay),
                   new_realized_events=len(extra), new_realized_multi=sum(len(r['first_ids'])>1 for r in eligible),
                   new_realized_witnessed=len(eligible))
    scored = read(HERE / 'new_pair.json')
    assert len(scored) == len({(r['id'],r['byte_offset']) for r in scored}) == 192
    for r in scored:
        assert math.isclose(r['A'] + r['B'] + r['nonshared'] + r['special'],1,abs_tol=1e-10)
        assert 0 <= r['byte_tv'] <= r['target_tv']+1e-12 <= r['B']+1e-10
        assert abs(r['inspected']-r['multi_path']-r['stable_route_agree']-r['stable_route_disagree'])<1e-10
    total = lambda col: sum(r[col] for r in scored)
    a = [r['A'] for r in scored]
    results.update(new_A_median=statistics.median(a), new_A_min=min(a), new_A_mean=statistics.mean(a),
                   new_low_A=sum(x<.01 for x in a), new_B_mean=total('B')/len(scored),
                   new_target_tv=total('target_tv')/len(scored),
                   new_byte_fraction=total('byte_tv')/total('target_tv'),
                   new_witness_coverage=total('inspected')/total('B'),
                   new_fixed_digit_share=total('fixed_digit_B')/total('B'),
                   new_multi_fraction=total('multi_path')/total('B'),
                   new_stable_disagreement_fraction=total('stable_route_disagree')/total('B'))
    return results


if __name__ == '__main__':
    print(json.dumps(verify(),indent=2,allow_nan=False))

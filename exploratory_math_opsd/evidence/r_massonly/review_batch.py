import json

import numpy as np


def review(directory, fields):
    parts = []
    for rank in range(4):
        for micro in range(2):
            with np.load(directory / f'positions-1-{rank}-{micro}.npz') as data:
                parts.append(data['records'])
    records = np.concatenate(parts)
    def column(name):
        return records[:, fields.index(name)]
    ratios = column('ratio')[column('ratio_defined') > 0]
    report = {'positions': len(records), 'l2_ratio_p50_p90_p99_max':
              np.percentile(ratios, [50, 90, 99, 100]).tolist()}
    for norm in ('l1', 'l2'):
        original = column('g_' + norm).sum(dtype=np.float64)
        new = column('v_' + norm).sum(dtype=np.float64)
        report['repulsion_' + norm] = {'original': original, 'new': new,
                                       'ratio': new / original if original else None}
    residuals = {k: float(column(k).max()) for k in
                 ('migration_error', 'zero_sum_error', 'group_sum_error', 'original_error')}
    report['max_residuals'] = residuals
    # Flag order-of-magnitude amplification for inspection, without changing any update.
    report['needs_review'] = bool(not np.isfinite(records).all() or
                                  max(residuals.values()) > 1e-5 or ratios.max() >= 10)
    (directory / 'first-batch-reviewed.json').write_text(json.dumps(report, indent=2))
    if report['needs_review']:
        raise ArithmeticError(f'MassOnly first batch needs inspection: {report}')

import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = Path('/mnt/data3/ForkAudit/fork-branched-opd/aggregation')
NAMES = ('A','C','C-A','G-C','E-C')


def read(path):
    return json.loads(path.read_text())


def mcse(values):
    return statistics.stdev(values) / math.sqrt(len(values))


def stage_summary(stage):
    root = RUN / stage
    batch = read(root / 'batch.json')
    records = [json.loads(line) for line in (root/'energy.jsonl').read_text().splitlines()]
    raw = {r['label']: r for r in records}
    assert len(raw) == len(records)
    historical = read(HERE.parent/'one_step/results.json')
    signs = read(HERE.parent/'sign_energy/results.json')
    results = {}
    for name in NAMES:
        if f'full:0:{name}' in raw:
            row = raw[f'full:0:{name}']
            n, l = row['squared_norm'], row['logit_sq']
        elif name == 'A':
            n, l = (historical['raw'][0]['gram'][key]['A'] for key in ('gradient','logit'))
        else:
            old = signs['signals'][name]
            n, l = old['unsigned_energy'], old['logit_energy']
        if stage == 'base' and name in signs['signals']:
            token = signs['signals'][name]['signed_energies']
        else:
            token = [raw[f'token:{seed}:{name}']['squared_norm'] for seed in range(20261210,20261218)]
        traj = [row['squared_norm'] for label,row in raw.items()
                if label.startswith('traj:') and label.endswith(':'+name)]
        assert len(traj) in (8,16) and len(token) == 8
        t, h = map(statistics.mean, (token, traj))
        st, sh = map(mcse,(token,traj))
        within, between = h/t, n/h
        assert math.isclose(within*between,n/t)
        results[name] = dict(logit=l, token=t, traj=h, aggregate=n, kappa=n/t,
                             within=within, between=between, token_mcse=st, traj_mcse=sh,
                             within_mcse=within*math.hypot(st/t,sh/h),
                             between_mcse=between*sh/h, intra_net=h-t, inter_net=n-h,
                             inter_minus_intra=n-2*h+t, net_difference_mcse=math.hypot(2*sh,st),
                             token_draws=token, trajectory_draws=traj)
    factors = {}
    for name in NAMES[2:]:
        d, ref = results[name], results[name[-1]]
        def ratio(k):
            return math.sqrt(d[k]/ref[k])
        m, k = ratio('token')/ratio('logit'), ratio('kappa')
        direct = ratio('aggregate')/ratio('logit')
        assert math.isclose(m*k,direct)
        factors[name] = dict(M=m, K=k, within_factor=ratio('within'), between_factor=ratio('between'),
                             product=m*k, direct=direct)
    # Ratios of the E-C and G-C factors share both the C reference and sign masks.
    e, g = results['E-C'], results['G-C']
    def paired_log_se(key):
        x, y = e[key], g[key]
        assert len(x) == len(y)
        return mcse([a/statistics.mean(x)-b/statistics.mean(y) for a,b in zip(x,y)])
    se_t, se_h = paired_log_se('token_draws'), paired_log_se('trajectory_draws')
    f, b = factors['E-C'], factors['G-C']
    comparison = {key:f[key]/b[key] for key in f}
    comparison['within_factor_mcse'] = comparison['within_factor'] * math.hypot(se_t,se_h)/2
    comparison['between_factor_mcse'] = comparison['between_factor'] * se_h/2
    comparison['M_mcse'] = comparison['M'] * se_t/2
    disk = sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and not p.is_symlink())
    elapsed = read(root/'timing.json')['elapsed_seconds']
    return dict(batch=batch, signals=results, factors=factors, E_vs_G_factors=comparison, new_batch_backwards=len(records),
                peak_allocated_per_gpu_bytes=max(r['peak_bytes'] for r in records),
                launch_seconds=elapsed, allocated_gpu_hours=elapsed*4/3600, run_directory_file_bytes=disk,
                gradient_files_written=0, raw_measurements=records)


def main():
    summary = {stage:stage_summary(stage) for stage in ('base','A25')}
    assert summary['base']['batch'] == read(HERE.parent/'one_step/results.json')['batch']
    assert summary['base']['batch']['input_ids'] != summary['A25']['batch']['input_ids']
    (HERE/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for stage,data in summary.items():
        print(stage, data['batch']['states'],data['new_batch_backwards'])
        for name,r in data['signals'].items():
            print(name, *[round(r[k],5) for k in ('within','within_mcse','between','between_mcse','intra_net','inter_net','kappa')])
        print(data['factors'])


if __name__ == '__main__':
    main()

import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = Path('/mnt/data3/ForkAudit/fork-branched-opd/sign-energy')


def energy(rows, name, level):
    gram = {r['arm']: r['gram'][level] for r in rows}
    if name == 'C':
        return gram['C']['C']
    arm = name[0]
    return gram[arm][arm] + gram['C']['C'] - 2 * gram[arm]['C']


def main():
    previous = json.loads((HERE.parent / 'one_step/results.json').read_text())
    batch = json.loads((RUN / 'batch.json').read_text())
    assert batch == previous['batch']
    receipts = [json.loads(s) for s in (RUN/'energy.jsonl').read_text().splitlines()]
    measured = {r['label']: r['squared_norm'] for r in receipts}
    assert len(receipts) == len(measured) == 27
    out = {}
    for name in ('C', 'G-C', 'E-C'):
        total = measured[f'{name}:None']
        draws = [measured[f'{name}:{seed}'] for seed in range(20261210, 20261218)]
        local = statistics.mean(draws)
        mcse = statistics.stdev(draws) / math.sqrt(len(draws))
        logit = energy(previous['raw'], name, 'logit')
        reference = energy(previous['raw'], name, 'gradient')
        out[name] = dict(unsigned_energy=total, previous_energy=reference,
                         relative_energy_discrepancy=total/reference-1,
                         mapped_local_energy=local, denominator_mcse=mcse,
                         kappa=total/local, kappa_mcse_delta_method=total/local*mcse/local,
                         signed_energies=draws, logit_energy=logit, local_gain=local/logit)
    results = dict(batch=batch, sign_seeds=list(range(20261210, 20261218)), signals=out)
    g, e = out['G-C'], out['E-C']
    results['E_minus_C_over_G_minus_C'] = {
        key: e[key] / g[key] for key in ('unsigned_energy', 'logit_energy', 'mapped_local_energy', 'local_gain', 'kappa')
    }
    factors = results['E_minus_C_over_G_minus_C']
    assert math.isclose(factors['unsigned_energy'], math.prod(factors[k] for k in ('logit_energy', 'local_gain', 'kappa')))
    (HERE/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    for name,row in out.items():
        print(name, row)


if __name__ == '__main__':
    main()

"""Reproduce the paired camera and counting comparisons from plant-level data."""
import csv
from pathlib import Path
import numpy as np

def main():
    with Path(__file__).with_name('paired.csv').open() as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 28 or len({r['name'] for r in rows}) != 28:
        raise ValueError('Expected 28 distinct plants')
    def column(key):
        return np.array([float(r[key]) for r in rows])
    if column('frames').sum() != 2608:
        raise ValueError('Unexpected frame total')
    def report(label, x, index, estimator):
        limits = np.percentile(estimator(x[index], axis=1), [2.5, 97.5])
        print(f'{label}  {estimator(x):.4f}  [{limits[0]:.4f}, {limits[1]:.4f}]')
    print('Estimates and 95% plant bootstrap intervals')
    g, c = column('guided_s'), column('colmap_s')
    idx = np.random.default_rng(20261215).integers(28, size=(30000, 28))
    for label, x in [('Guided seconds', g), ('COLMAP seconds', c),
                     ('Reduction (%)', 100*(1-g/c)), ('Speedup', c/g)]:
        report(label, x, idx, np.median)
    print(f'Guided faster on {sum(g<c)}/28 plants')
    print('\nCumulative camera preparation across 28 plants')
    print(f'Guided hours  {g.sum()/3600:.2f}')
    print(f'COLMAP hours  {c.sum()/3600:.2f}')
    print(f'Hours saved  {(c.sum()-g.sum())/3600:.2f}')
    print(f'Cumulative reduction (%)  {100*(1-g.sum()/c.sum()):.1f}')
    rows.sort(key=lambda r: r['name'])
    idx = np.random.default_rng(20261214).integers(28, size=(30000, 28))
    for ref in ['reviewed', 'manual']:
        y = column(ref)
        print(f'\nReference ({ref}), {int(y.sum())} pods')
        a, b = [abs(column(method)-y) for method in ('guided','colmap')]
        for method, e in [('Guided', a), ('COLMAP', b), ('Guided minus COLMAP', a-b)]:
            report(method+' MAE (pods)', e, idx, np.mean)
            report(method+' MAPE ('+('percentage points' if method.startswith('Guided minus') else '%')+')', 100*e/y, idx, np.mean)

if __name__ == '__main__':
    main()

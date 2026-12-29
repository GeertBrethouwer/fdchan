#!/usr/bin/env python3
"""GPU kernel time of an Nsight Systems report grouped by fdchan kernel and by the fdchan function that issued it.

    nsys stats -q -r cuda_gpu_kern_sum -f csv rank0.nsys-rep > kern.csv
    python3 kernel_groups.py kern.csv [nsteps]
or, from the SQLite export (nsys export --type sqlite; it has the full demangled names):
    python3 kernel_groups.py rank0.sqlite [nsteps]

Most fdchan kernels are the template k_pfor with a lambda; kname.py names them after the function in which the
lambda was written (Solver::project #3, ...). Two tables: per function (sum of its kernels) and the 40 largest
kernels. With nsteps the times are also given per time step. Only the standard library is used.
"""
import csv
import os
import sqlite3
import sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kname import function, kname  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    nst = float(sys.argv[2]) if len(sys.argv) > 2 else None
    if sys.argv[1].endswith('.sqlite'):
        return from_sqlite(sys.argv[1], nst)
    rows = list(csv.reader(open(sys.argv[1])))
    h = next((i for i, r in enumerate(rows) if any(c.strip().startswith('Total Time') for c in r)), None)
    if h is None:
        sys.exit('kernel_groups: no header with "Total Time" in ' + sys.argv[1])
    head = [c.strip() for c in rows[h]]
    it = next(i for i, c in enumerate(head) if c.startswith('Total Time'))
    ii = next((i for i, c in enumerate(head) if c.startswith('Instances') or c.startswith('Count')), None)
    inm = next(i for i, c in enumerate(head) if c == 'Name')
    recs = []
    for r in rows[h + 1:]:
        if len(r) <= max(it, inm):
            continue
        try:
            t = float(r[it]) * 1e-6  # ns -> ms
        except ValueError:
            continue
        n = int(float(r[ii])) if ii is not None and r[ii].strip() else 0
        recs.append((r[inm], t, n))
    return report(recs, nst)


def from_sqlite(f, nst):
    db = sqlite3.connect(f)
    cols = [r[1] for r in db.execute('pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)')]
    nm = 'demangledName' if 'demangledName' in cols else 'shortName'
    S = dict(db.execute('select id, value from StringIds'))
    agg = defaultdict(lambda: [0.0, 0])
    for n, t in db.execute(f'select {nm}, end - start from CUPTI_ACTIVITY_KIND_KERNEL'):
        name = S.get(n, str(n)) if isinstance(n, int) else str(n)
        agg[name][0] += t * 1e-6
        agg[name][1] += 1
    return report([(k, t, c) for k, (t, c) in agg.items()], nst)


def report(recs, nst):
    byf, byk = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0])
    tot = 0.0
    raw = []
    for name, t, n in recs:
        tot += t
        k = kname(name)
        if k in ('pfor', 'ptranspose', 'rowsum', 'maxred') and len(raw) < 3:
            raw.append(name)
        for d, key in ((byf, function(name)), (byk, k)):
            d[key][0] += t
            d[key][1] += n
    ps = ' ms/step' if nst else ''
    for title, d, nmax in (('per fdchan function', byf, 30), ('largest kernels', byk, 40)):
        print(f'\n{title}: total kernel time {tot:.1f} ms' + (f' ({tot / nst:.2f} ms per step)' if nst else ''))
        print(f'  {"ms":>10} {"%":>6} {"launches":>9}{ps:>9}  name')
        for k, (t, n) in sorted(d.items(), key=lambda x: -x[1][0])[:nmax]:
            per = f'{t / nst:9.2f}' if nst else ''
            print(f'  {t:10.1f} {100 * t / max(tot, 1e-30):6.1f} {n:9d}{per}  {k}')
    if raw:  # kname.py could not find the issuing function: show the names it got (to adapt its patterns)
        print('\nkernel names without the issuing function (first 300 characters; for tools/kname.py):')
        for r in raw:
            print('  ' + r[:300])
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Statistics in wall units (FDCHAN and HiCHAN stats.dat):

    python3 tools/plus_units.py data/stats.dat [RE] [data/log.dat t_start]

Prints u_tau (from the mean profile in stats.dat, both walls averaged), Re_tau, the centreline U+ and the
peaks of the rms profiles. With log.dat and t_start it also gives the time-averaged Re_tau from log.dat.
RE is the bulk Reynolds number of the run (re in the input). If it is not given, it is read from the run's
input file: input.txt or input.nml (or another *.nml) in the directory of stats.dat or the one above it.
"""
import glob
import math
import os
import re as regex
import sys


def number(s):
    try:
        return float(s.replace('d', 'e').replace('D', 'e'))
    except ValueError:
        return None


def re_from_input(stats):
    """re from the input file of the run: FDCHAN 're = 20000', HiCHAN namelist 're = 20000.,'"""
    d = os.path.dirname(os.path.abspath(stats))
    for dd in (d, os.path.dirname(d)):
        files = [os.path.join(dd, n) for n in ('input.txt', 'input.nml')] + sorted(glob.glob(os.path.join(dd, '*.nml')))
        for fn in files:
            if not os.path.isfile(fn):
                continue
            val = None
            for line in open(fn, errors='replace'):
                line = line.split('!')[0]
                m = regex.search(r'(?:^|[\s,&])re\s*=\s*([0-9.+\-eEdD]+)', line, regex.IGNORECASE)
                if m and number(m.group(1)) is not None:
                    val = number(m.group(1))
            if val:
                return val, fn
    return None, None


args = sys.argv[1:]
if not args or args[0] in ('-h', '--help'):
    sys.exit(__doc__)
f = args.pop(0)
if not os.path.isfile(f):
    sys.exit('plus_units.py: %s not found' % f)
if args and number(args[0]) is not None:
    re = number(args.pop(0))
else:
    re, src = re_from_input(f)
    if re is None:
        sys.exit('plus_units.py: give the Reynolds number re of the run: python3 plus_units.py %s RE\n'
                 '(no input file with re = ... found next to %s or in the directory above it)' % (f, f))
    print('re = %g (from %s)' % (re, src))
log, t0 = (args[0], float(args[1])) if len(args) >= 2 else (None, None)
rows = [list(map(float, l.split())) for l in open(f) if not l.startswith('#')]
y = [r[0] for r in rows]
U = [r[1] for r in rows]
n = len(y)
# wall gradients from a 4-point one-sided fit (Lagrange derivative at the wall)
def dwall(ys, fs):
    x0 = ys[0]
    d = 0.0
    for i in range(len(ys)):
        w = 0.0
        for m in range(len(ys)):
            if m == i:
                continue
            p = 1.0 / (ys[i] - ys[m])
            for l in range(len(ys)):
                if l != i and l != m:
                    p *= (x0 - ys[l]) / (ys[i] - ys[l])
            w += p
        d += w * fs[i]
    return d
gb = dwall(y[:5], U[:5])
gt = -dwall(y[::-1][:5], U[::-1][:5])
ut = math.sqrt(0.5 * (gb + gt) / re)
print('u_tau = %.5f   Re_tau = %.1f   (walls: %.1f, %.1f)' % (ut, ut * re, math.sqrt(gb / re) * re, math.sqrt(gt / re) * re))
c = n // 2
print('centreline U+ = %.2f' % (U[c] / ut))
for name, col in (('u_rms+', 4), ('v_rms+', 5), ('w_rms+', 6)):
    v = [math.sqrt(max(r[col], 0)) / ut for r in rows]
    j = max(range(n // 2), key=lambda k: v[k])
    print('%s peak %.3f at y+ = %.1f' % (name, v[j], (y[j] + 1) * ut * re))
uv = [-r[7] / ut**2 for r in rows]
j = max(range(n // 2), key=lambda k: uv[k])
print("-u'v'+ peak %.3f at y+ = %.1f" % (uv[j], (y[j] + 1) * ut * re))
if log:
    d = [list(map(float, l.split())) for l in open(log) if not l.startswith('#')]
    d = [r for r in d if r[1] >= t0]
    print('Re_tau from log.dat, t >= %g: %.1f (%d samples)' % (t0, sum(r[6] for r in d) / len(d), len(d)))

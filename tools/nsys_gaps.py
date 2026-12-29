#!/usr/bin/env python3
# Adapted from stag4dns (github.com/GeertBrethouwer/stag4dns, tools/) for fdchan: kernels are named by kname.py.
"""Idle time and overlap on the GPU timeline of one Nsight Systems report.

Usage:  nsys stats -q -r cuda_gpu_trace -f csv rank0.nsys-rep > trace.csv
        python3 nsys_gaps.py trace.csv [first_kernel_regex]

Only the part of the trace from the first kernel matching first_kernel_regex
(default 'nonlinear') is used, so start-up and restart reading are left out.
Reported:
  - wall time of the window, time with at least one kernel/copy running,
    idle time, and overlap (sum of durations minus busy time);
  - busy time per stream;
  - idle gaps summed by (kernel before -> kernel after);
  - NCCL kernels grouped by the last non-NCCL kernel before them
    (hz_pack -> halo exchange, transpose packing -> all-to-all, ...).
"""
import csv
import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kname import kname  # noqa: E402
from collections import defaultdict


def col(header, *prefixes):
    for p in prefixes:
        for i, h in enumerate(header):
            if h.strip().lower().startswith(p.lower()):
                return i
    return None


def short(name):
    return kname(name, 48)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    first = re.compile(sys.argv[2] if len(sys.argv) > 2 else 'nonlinear')
    lines = open(sys.argv[1], errors='replace').read().splitlines()
    # skip anything nsys prints before the csv header
    for h0, l in enumerate(lines):
        if 'Start' in l and 'Duration' in l:
            break
    else:
        print('nsys_gaps: no csv header with Start and Duration found')
        return 1
    rows = list(csv.reader(lines[h0:]))
    hdr = rows[0]
    ist = col(hdr, 'Start')
    idu = col(hdr, 'Duration')
    inm = col(hdr, 'Name')
    istr = col(hdr, 'Strm', 'Stream')
    if None in (ist, idu, inm):
        print('nsys_gaps: columns not found in', hdr)
        return 1
    ev = []
    for r in rows[1:]:
        try:
            s = float(r[ist]); d = float(r[idu])
        except (ValueError, IndexError):
            continue
        ev.append((s, s + d, short(r[inm]), r[istr] if istr is not None else '?'))
    ev.sort()
    t0 = next((e[0] for e in ev if first.search(e[2])), None)
    if t0 is None:
        print('nsys_gaps: no kernel matches', first.pattern)
        return 1
    ev = [e for e in ev if e[0] >= t0]
    tend = max(e[1] for e in ev)
    wall = tend - t0
    tot = sum(e[1] - e[0] for e in ev)

    # busy union and gaps between merged intervals
    busy = 0.0
    gaps = defaultdict(lambda: [0, 0.0])
    cs, ce, last = ev[0][0], ev[0][1], ev[0][2]
    for s, e, n, _ in ev[1:]:
        if s > ce:
            busy += ce - cs
            g = gaps[(last, n)]
            g[0] += 1; g[1] += s - ce
            cs, ce, last = s, e, n
        elif e > ce:
            ce, last = e, n
    busy += ce - cs
    idle = wall - busy
    ms = 1e-6
    print(f'window from first {first.pattern}: {wall*ms:.1f} ms, '
          f'{len(ev)} kernels/copies')
    print(f'  GPU busy (union) {busy*ms:10.1f} ms  {100*busy/wall:5.1f} %')
    print(f'  GPU idle         {idle*ms:10.1f} ms  {100*idle/wall:5.1f} %')
    print(f'  sum of durations {tot*ms:10.1f} ms  (overlap {(tot-busy)*ms:.1f} ms)')

    per = defaultdict(lambda: [0, 0.0])
    for s, e, n, st in ev:
        per[st][0] += 1; per[st][1] += e - s
    print('\nbusy time per stream:')
    for st, (c, d) in sorted(per.items(), key=lambda x: -x[1][1]):
        print(f'  stream {st:>6}: {c:7d} kernels/copies {d*ms:10.1f} ms')

    print('\nlargest idle gaps, summed by (before -> after):')
    print(f'  {"count":>6} {"total ms":>9} {"mean us":>8}  before -> after')
    for (a, b), (c, d) in sorted(gaps.items(), key=lambda x: -x[1][1])[:15]:
        print(f'  {c:6d} {d*ms:9.1f} {d/c*1e-3:8.1f}  {a} -> {b}')

    nc = defaultdict(lambda: [0, 0.0, 0.0])
    prev = '(none)'
    for s, e, n, _ in ev:
        if n.lower().startswith('nccl'):
            g = nc[(prev, n)]
            g[0] += 1; g[1] += e - s; g[2] = max(g[2], e - s)
        elif not n.startswith('[CUDA'):
            prev = n
    print('\nNCCL kernels by the kernel started before them:')
    print(f'  {"count":>6} {"total ms":>9} {"mean ms":>8} {"max ms":>7}  after -> nccl kernel')
    for (a, b), (c, d, mx) in sorted(nc.items(), key=lambda x: -x[1][1])[:12]:
        print(f'  {c:6d} {d*ms:9.1f} {d/c*ms:8.2f} {mx*ms:7.2f}  {a} -> {b}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

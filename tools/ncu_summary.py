#!/usr/bin/env python3
# Adapted from stag4dns (github.com/GeertBrethouwer/stag4dns, tools/) for fdchan: kernels are named by kname.py.
"""Compact table of an Nsight Compute raw CSV export (ncu -i rep.ncu-rep --page raw --csv --metrics ...).

    ncu_summary.py metrics.csv [points_per_rank]

One line per kernel name (averaged over its profiled launches): time, DRAM traffic and bandwidth, % of the DRAM
and SM peaks, registers per thread, achieved/theoretical occupancy, L1/L2 hit rates, bytes used per 32-byte
sector of the global loads (32 = fully coalesced), local-memory (spill) traffic. With points_per_rank the DRAM
traffic is also given in 8-byte words per grid point (how many full-field reads and writes the kernel makes).
Only the standard library is used.
"""
import csv
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kname import kname  # noqa: E402
from collections import OrderedDict

COLS = [  # (header, metric, scale, format)
    ('time ms',  'gpu__time_duration.sum', 1e-6, '{:8.3f}'),
    ('DRAM GB',  'dram__bytes.sum', 1e-9, '{:7.2f}'),
    ('GB/s',     None, 1, '{:6.0f}'),
    ('DRAM%',    ('dram__throughput.avg.pct_of_peak_sustained_elapsed',
                  'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'), 1, '{:5.1f}'),
    ('SM%',      'sm__throughput.avg.pct_of_peak_sustained_elapsed', 1, '{:5.1f}'),
    ('regs',     'launch__registers_per_thread', 1, '{:4.0f}'),
    ('block',    'launch__block_size', 1, '{:5.0f}'),
    ('occ%',     'sm__warps_active.avg.pct_of_peak_sustained_active', 1, '{:5.1f}'),
    ('th.occ%',  'sm__maximum_warps_per_active_cycle_pct', 1, '{:6.1f}'),
    ('L1hit%',   'l1tex__t_sector_hit_rate.pct', 1, '{:6.1f}'),
    ('L2hit%',   'lts__t_sector_hit_rate.pct', 1, '{:6.1f}'),
    ('B/sect',   'smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct', 0.32, '{:6.1f}'),
    ('localMB',  None, 1, '{:7.1f}'),
]
LOCAL = ['l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum', 'l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum']


def num(s):
    try:
        return float(str(s).replace(',', ''))
    except ValueError:
        return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    npts = float(sys.argv[2]) if len(sys.argv) > 2 else None
    rows = list(csv.reader(open(sys.argv[1])))
    # skip anything before the header line (ncu may print notes)
    h = next(i for i, r in enumerate(rows) if 'Kernel Name' in r)
    head, units, data = rows[h], rows[h + 1], rows[h + 2:]
    idx = {name: i for i, name in enumerate(head)}

    def val(r, metric):
        if isinstance(metric, tuple):                  # alternatives: the first one present
            return next((v for v in (val(r, m) for m in metric) if v is not None), None)
        if metric not in idx:
            return None
        v = num(r[idx[metric]])
        if v is None:
            return None
        u = units[idx[metric]].strip().lower()
        scale = {'nsecond': 1, 'usecond': 1e3, 'msecond': 1e6, 'second': 1e9,
                 'ns': 1, 'us': 1e3, 'ms': 1e6, 's': 1e9,
                 'byte': 1, 'kbyte': 1e3, 'mbyte': 1e6, 'gbyte': 1e9, 'tbyte': 1e12,
                 'b': 1, 'kb': 1e3, 'mb': 1e6, 'gb': 1e9, 'tb': 1e12}.get(u, 1)
        return v*scale

    agg = OrderedDict()
    for r in data:
        if len(r) < len(head):
            continue
        name = kname(r[idx['Kernel Name']], 44)
        rec = agg.setdefault(name, {'n': 0})
        rec['n'] += 1
        for _, m, _, _ in COLS:
            if m:
                v = val(r, m)
                if v is not None:
                    rec[m] = rec.get(m, 0) + v
        loc = [val(r, m) for m in LOCAL]
        if any(v is not None for v in loc):
            rec['local'] = rec.get('local', 0) + sum(v or 0 for v in loc)
        if 'dram__bytes.sum' not in idx:   # older exports: read + write
            b = [val(r, m) for m in ('dram__bytes_read.sum', 'dram__bytes_write.sum')]
            if any(v is not None for v in b):
                rec['dram__bytes.sum'] = rec.get('dram__bytes.sum', 0) + sum(v or 0 for v in b)
    hdr = '{:<44s} {:>3s} '.format('kernel', 'n') + ' '.join('{:>{w}s}'.format(c[0], w=len(c[3].format(0)))
                                                         for c in COLS)
    if npts:
        hdr += ' words/pt'
    print(hdr)
    print('-'*len(hdr))
    for name, rec in agg.items():
        n = rec['n']
        out = []
        for head_, m, scale, fmt in COLS:
            if head_ == 'GB/s':
                t, b = rec.get('gpu__time_duration.sum'), rec.get('dram__bytes.sum')
                v = b/t if (t and b is not None) else None             # bytes/ns = GB/s
            elif head_ == 'localMB':
                v = rec['local']/n/1e6 if 'local' in rec else None
            else:
                v = rec[m]/n*scale if m in rec else None   # (tuple keys work as dict keys)
            out.append(fmt.format(v) if v is not None else ' '*(len(fmt.format(0)) - 1) + '-')
        line = '{:<44.44s} {:3d} '.format(name, n) + ' '.join(out)
        if npts and 'dram__bytes.sum' in rec:
            line += ' {:8.1f}'.format(rec['dram__bytes.sum']/n/8/npts)
        print(line)
    print('\nB/sect: bytes used per 32-byte sector of the global loads (32 = coalesced, 8 = one double per sector);'
          '\nwords/pt: DRAM traffic per grid point of the rank in 8-byte words; localMB: local-memory (spill) traffic.')


if __name__ == '__main__':
    main()

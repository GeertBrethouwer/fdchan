#!/usr/bin/env python3
# Adapted from stag4dns (github.com/GeertBrethouwer/stag4dns, tools/) for fdchan: kernels are named by kname.py.
"""Why a kernel waits: warp stall reasons and instruction/load counts from an Nsight Compute raw CSV export
of the full section set (ncu -i rep.ncu-rep --page raw --csv), for the kernels whose name matches a regex.

    ncu_stalls.py raw.csv [kernel_regex] [points_per_rank]

Per kernel (first profiled launch): issue slots used, warp cycles per issued instruction and its split into
stall reasons (long_scoreboard = waiting for global/local memory, short_scoreboard/mio_throttle = shared
memory or L1 instruction queue, lg_throttle = too many global loads in flight, wait = fixed latency
dependencies, math_pipe_throttle = arithmetic pipes busy, ...), L1 and L2 throughput, and per grid point:
warp instructions (x32 = thread instructions), global load requests and 32-byte sectors.
Metrics that are missing in the export are skipped. Only the standard library is used.
"""
import csv
import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kname import kname  # noqa: E402

STALL = re.compile(r'^smsp__average_warps_issue_stalled_(\w+)_per_issue_active\.ratio$')
OTHER = [  # (label, metric, per point)
    ('issue slots busy %', 'smsp__issue_active.avg.pct_of_peak_sustained_active', False),
    ('L1 throughput %', 'l1tex__throughput.avg.pct_of_peak_sustained_active', False),
    ('L2 throughput %', 'lts__throughput.avg.pct_of_peak_sustained_elapsed', False),
    ('DRAM throughput %', 'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed', False),
    ('warp instructions / point', 'smsp__inst_executed.sum', True),
    ('global load requests / point', 'l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum', True),
    ('global load sectors / point', 'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum', True),
    ('global store sectors / point', 'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum', True),
    ('L2 read sectors / point', 'lts__t_sectors_srcunit_tex_op_read.sum', True),
]


def num(s):
    try:
        return float(str(s).replace(',', ''))
    except ValueError:
        return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else '.')
    npts = float(sys.argv[3]) if len(sys.argv) > 3 else None
    rows = list(csv.reader(open(sys.argv[1])))
    h = next(i for i, r in enumerate(rows) if 'Kernel Name' in r)
    head, data = rows[h], rows[h + 2:]
    idx = {name: i for i, name in enumerate(head)}
    kn = idx['Kernel Name']
    seen = set()
    for r in data:
        name = kname(r[kn])
        if not pat.search(name) or name in seen:
            continue
        seen.add(name)
        print(f'\n{name}')
        for label, m, per in OTHER:
            if m in idx and num(r[idx[m]]) is not None:
                v = num(r[idx[m]])
                if per:
                    if not npts:
                        continue
                    v /= npts
                print(f'   {label:30s} {v:9.2f}')
        st = [(mm.group(1), num(r[i])) for c, i in idx.items() if (mm := STALL.match(c))]
        st = [(k, v) for k, v in st if v is not None]
        if st:
            tot = sum(v for _, v in st)
            print(f'   warp cycles per issued instruction {tot:6.2f}; stall reasons (cycles, %):')
            for k, v in sorted(st, key=lambda t: -t[1])[:8]:
                print(f'      {k:24s} {v:6.2f} {100*v/tot:5.1f} %')
    if not seen:
        print('(no kernel matches)')


if __name__ == '__main__':
    main()

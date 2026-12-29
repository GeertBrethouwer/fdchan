#!/usr/bin/env python3
# Adapted from stag4dns (github.com/GeertBrethouwer/stag4dns, tools/) for fdchan: kernels are named by kname.py.
"""What the host does while the GPU is idle (Nsight Systems SQLite export of one rank).

Usage:  nsys export --type sqlite -o rank0.sqlite rank0.nsys-rep   (nsys stats writes it as well)
        python3 nsys_idle.py rank0.sqlite [first_kernel_regex] [min_gap_us]

Window: from the first kernel matching first_kernel_regex (default 'nonlinear') to the end.
GPU idle gaps (no kernel, copy or memset on any stream) of at least min_gap_us (default 20)
are attributed to
  - the CUDA API calls of the process running at the same time (time of overlap),
  - the innermost OpenACC construct running on the main thread (source file:line),
  - the fdchan timer (NVTX range), if present.
Also listed: the host-to-device copies in the window, by issuing API call and OpenACC construct.
"""
import bisect
import re
import sqlite3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kname import kname as fd_kname  # noqa: E402
from collections import defaultdict


def tables(db):
    return {r[0] for r in db.execute("select name from sqlite_master where type='table'")}


def columns(db, t):
    return [r[1] for r in db.execute(f'pragma table_info({t})')]


def strings(db):
    try:
        return dict(db.execute('select id, value from StringIds'))
    except sqlite3.Error:
        return {}


def sval(v, S):
    if isinstance(v, int) and v in S:
        return S[v]
    return '' if v is None else str(v)


class Intervals:
    """host intervals (start, end, label); overlap with a gap"""
    def __init__(self, iv):
        iv.sort()
        self.iv = iv
        self.st = [x[0] for x in iv]
        self.maxd = max((x[1] - x[0] for x in iv), default=0)

    def overlapping(self, a, b):
        i = bisect.bisect_left(self.st, a - self.maxd)
        while i < len(self.iv) and self.iv[i][0] < b:
            s, e, lab = self.iv[i]
            if e > a:
                yield s, e, lab
            i += 1


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    first = re.compile(sys.argv[2] if len(sys.argv) > 2 else 'nonlinear')
    mingap = float(sys.argv[3] if len(sys.argv) > 3 else 20) * 1e3
    db = sqlite3.connect(sys.argv[1])
    T = tables(db)
    S = strings(db)

    # ---- GPU activity
    gpu = []
    kname = {}
    if 'CUPTI_ACTIVITY_KIND_KERNEL' in T:
        c = columns(db, 'CUPTI_ACTIVITY_KIND_KERNEL')
        nm = 'demangledName' if 'demangledName' in c else 'shortName'
        for s, e, n in db.execute(f'select start, end, {nm} from CUPTI_ACTIVITY_KIND_KERNEL'):
            gpu.append((s, e, fd_kname(str(sval(n, S)))))
    for t, lab in (('CUPTI_ACTIVITY_KIND_MEMCPY', 'memcpy'), ('CUPTI_ACTIVITY_KIND_MEMSET', 'memset')):
        if t in T:
            for s, e in db.execute(f'select start, end from {t}'):
                gpu.append((s, e, lab))
    if not gpu:
        print('nsys_idle: no GPU activity in', sys.argv[1])
        return 1
    gpu.sort()
    t0 = next((g[0] for g in gpu if first.search(g[2])), None)
    if t0 is None:
        print('nsys_idle: no kernel matches', first.pattern)
        return 1
    gpu = [g for g in gpu if g[0] >= t0]
    t1 = max(g[1] for g in gpu)

    gaps = []
    ce, last = gpu[0][1], gpu[0][2]
    for s, e, n in gpu[1:]:
        if s > ce:
            if s - ce >= mingap:
                gaps.append((ce, s, last, n))
            ce, last = e, n
        elif e > ce:
            ce, last = e, n
    gtot = sum(b - a for a, b, _, _ in gaps)
    ms = 1e-6
    print(f'window {(t1-t0)*ms:.1f} ms; {len(gaps)} GPU idle gaps >= {mingap*1e-3:.0f} us, '
          f'{gtot*ms:.1f} ms in total')

    # ---- CUDA API calls (runtime and driver) of the process
    api = []
    tid_count = defaultdict(int)
    corr_api = {}
    if 'CUPTI_ACTIVITY_KIND_RUNTIME' in T:
        for s, e, nid, tid, cid in db.execute(
                'select start, end, nameId, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
            n = sval(nid, S)
            if 'Launch' in n:
                tid_count[tid] += 1
            if e >= t0 and s <= t1:
                api.append((s, e, n, tid))
            corr_api[cid] = (s, n, tid)
    main_tid = max(tid_count, key=tid_count.get) if tid_count else None

    # ---- OpenACC constructs (main thread)
    acc = []
    for t in sorted(x for x in T if x.startswith('CUPTI_ACTIVITY_KIND_OPENACC')):
        c = columns(db, t)
        need = [x for x in ('start', 'end') if x in c]
        if len(need) < 2:
            continue
        sel = ['start', 'end']
        for x in ('eventKind', 'srcFile', 'lineNo', 'funcName', 'globalTid'):
            sel.append(x if x in c else 'NULL')
        ek = {}
        for et in T:
            if 'OPENACC_EVENT_KIND' in et.upper():
                ec = columns(db, et)
                lab = 'label' if 'label' in ec else ('name' if 'name' in ec else None)
                if lab and 'id' in ec:
                    ek = dict(db.execute(f'select id, {lab} from {et}'))
        for s, e, k, f, l, fn, tid in db.execute(f'select {", ".join(sel)} from {t}'):
            if e < t0 or s > t1 or (main_tid is not None and tid is not None and tid != main_tid):
                continue
            f = sval(f, S).split('/')[-1]
            kind = ek.get(k, str(k) if k is not None else '')
            acc.append((s, e, f'{f}:{l} {sval(fn, S)} {kind}'.strip()))

    # ---- NVTX ranges (fdchan timers, if instrumented)
    nvtx = []
    if 'NVTX_EVENTS' in T:
        c = columns(db, 'NVTX_EVENTS')
        tx = 'coalesce(text, textId)' if 'textId' in c else 'text'
        for s, e, n in db.execute(f'select start, end, {tx} from NVTX_EVENTS where end is not null'):
            if e >= t0 and s <= t1:
                nvtx.append((s, e, sval(n, S)))

    def attribute(iv, innermost):
        """gap time per label; innermost: only the shortest interval containing each point"""
        out = defaultdict(float)
        if not iv:
            return out
        I = Intervals(iv)
        for a, b, _, _ in gaps:
            ov = list(I.overlapping(a, b))
            if not innermost:
                for s, e, lab in ov:
                    out[lab] += min(b, e) - max(a, s)
                covered = merge_len([(max(a, s), min(b, e)) for s, e, _ in ov])
                out['(no API call)'] += (b - a) - covered
            else:
                # split the gap at the interval ends, attribute each piece to the shortest cover
                pts = sorted({a, b} | {x for s, e, _ in ov for x in (s, e) if a < x < b})
                for p, q in zip(pts, pts[1:]):
                    cov = [(e - s, lab) for s, e, lab in ov if s <= p and e >= q]
                    out[min(cov)[1] if cov else '(none)'] += q - p
        return out

    def show(title, d, n=20):
        print(f'\n{title}')
        for lab, t in sorted(d.items(), key=lambda x: -x[1])[:n]:
            print(f'  {t*ms:9.1f} ms  {100*t/max(gtot,1):5.1f} %  {lab[:100]}')

    api_main = [(s, e, n) for s, e, n, tid in api if tid == main_tid]
    api_other = [(s, e, n) for s, e, n, tid in api if tid != main_tid]
    show('GPU idle time by CUDA API call of the main thread (overlap; calls can nest):',
         attribute(api_main, False))
    if api_other:
        show('GPU idle time by CUDA API call of the other threads (NCCL proxy, MPI, ...):',
             attribute(api_other, False), 10)
    if acc:
        show('GPU idle time by innermost OpenACC construct (main thread):', attribute(acc, True))
    else:
        print('\n(no OpenACC trace in the report)')
    if nvtx:
        show('GPU idle time by innermost NVTX range:', attribute(nvtx, True))

    # ---- host-to-device copies in the window and who issued them
    if 'CUPTI_ACTIVITY_KIND_MEMCPY' in T:
        h2d = defaultdict(lambda: [0, 0, 0.0])
        Iacc = Intervals(list(acc)) if acc else None
        for s, e, b, k, cid in db.execute(
                'select start, end, bytes, copyKind, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY'):
            if s < t0 or k != 1:
                continue
            a = corr_api.get(cid)
            lab = a[1] if a else '?'
            if a and Iacc:
                cov = [(ee - ss, l) for ss, ee, l in Iacc.overlapping(a[0], a[0] + 1)]
                if cov:
                    lab += '  <- ' + min(cov)[1]
            h = h2d[lab]
            h[0] += 1; h[1] += b; h[2] += e - s
        print('\nhost-to-device copies in the window, by API call and OpenACC construct:')
        print(f'  {"count":>6} {"bytes":>12} {"GPU ms":>8}')
        for lab, (c, b, d) in sorted(h2d.items(), key=lambda x: -x[1][0])[:15]:
            print(f'  {c:6d} {b:12d} {d*ms:8.2f}  {lab[:100]}')
    return 0


def merge_len(iv):
    iv = sorted(iv)
    tot = 0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


if __name__ == '__main__':
    sys.exit(main())

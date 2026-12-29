"""Short, readable names of fdchan's GPU kernels for the profiling tools (Nsight Systems / Compute exports).

Most fdchan kernels are one template (k_pfor, k_ptranspose, k_rowsum, k_maxred) instantiated with a lambda, so
the plain kernel name says little. The demangled name of an instantiation contains the function in which the
lambda was written: nvcc's extended-lambda tag (__nv_dl_tag<..., &fd::Solver::project, 3u>) or a lambda type
(fd::Solver::project()::{lambda(long)#3}). kname() returns e.g. "pfor Solver::project #3", or for functor
kernels the functor ("pfor RhsPoint"). Other kernels (cuFFT, NCCL, ...) keep their base name.
"""
import re

# __nv_dl_tag<..., &fd::Solver::f, 3u> (or '(unsigned int)3', and the function may have template arguments)
_TAG = re.compile(r'&\s*fd::(?:\w+::)*?(\w+)::(\w+)\s*(?:<[^,]*>)?\s*,\s*(?:\(unsigned int\)|\(unsigned\))?\s*(\d+)u?')
_LAM = re.compile(r'fd::(?:\w+::)*?(\w+)::(\w+)\([^()]*\)(?:\s*const)?::\{lambda\([^)]*\)#(\d+)\}')
_EDG = re.compile(r'fd::(?:\w+::)*?(\w+)::(\w+)(?:<[^<>()]*(?:\([^()]*\)[^<>()]*)*>)?\([^()]*\)(?:\s*const)?::\[lambda\([^()]*\)\s*\(instance (\d+)\)\]')
_FUN = re.compile(r'fd::(\w+(?:Point|Sub|Update|Op|Term)\w*)')            # functor structs (RhsPoint, ...)
_BASE = re.compile(r'(?:void\s+)?(?:fd::)?([A-Za-z_]\w*)')


def kname(name, width=60):
    n = name.strip()
    m = _BASE.match(n)
    base = m.group(1) if m else n
    if base.startswith('k_'):
        base = base[2:]
    elif base in ('void',):
        base = n
    tags = _TAG.findall(n) or _LAM.findall(n) or _EDG.findall(n)
    if tags:
        cls, fun, num = tags[0]                     # the outermost lambda: where the kernel was issued
        s = f'{base} {cls}::{fun} #{num}'
        if len(tags) > 1 and tags[-1] != tags[0]:   # a lambda inside another one (e.g. ysweep in pfor_lines)
            s += f' > {tags[-1][1]} #{tags[-1][2]}'
    else:
        f = _FUN.search(n)
        s = f'{base} {f.group(1)}' if f and base != n else base
    return s[:width]


def function(name):
    """the fdchan function that issued the kernel (Solver::project, ...), or the kernel's base name"""
    n = name.strip()
    tags = _TAG.findall(n) or _LAM.findall(n) or _EDG.findall(n)
    if tags:
        return f'{tags[0][0]}::{tags[0][1]}'
    f = _FUN.search(n)
    if f:
        return f.group(1)
    m = _BASE.match(n)
    return m.group(1) if m else n[:40]


if __name__ == '__main__':  # self-test with name forms of nvcc and Nsight
    for t, want in [
        ('void fd::k_pfor<__nv_hdl_wrapper_t<false, false, false, __nv_dl_tag<void (fd::Solver::*)(), '
         '&fd::Solver::project, 3u>, void (long), const fd::cplx *>>(long, T1)', 'pfor Solver::project #3'),
        ('void fd::k_pfor<fd::Solver::nonlinear()::{lambda(long)#2}>(long, T1)', 'pfor Solver::nonlinear #2'),
        ('void fd::k_pfor<fd::RhsPoint>(long, T1)', 'pfor RhsPoint'),
        ('void fd::k_pfor<__nv_hdl_wrapper_t<false, false, false, __nv_dl_tag<void (fd::Solver::*)(double), '
         '&fd::Solver::rhs, (unsigned int)2>, void (long)>>(long, T1)', 'pfor Solver::rhs #2'),
        ('void fd::k_pfor<fd::Solver::halo(const fd::cplx *, long long, fd::cplx *)::[lambda(long long) '
         '(instance 1)]>(long long, T1)', 'pfor Solver::halo #1'),
        ('void fd::k_pfor<fd::Solver::project_current()::[lambda(long long) (instance 2)]>(long long, T1)',
         'pfor Solver::project_current #2'),
        ('void fd::k_pfor<void fd::Solver::solve_impl<(int)4>(long long, long long, bool)::[lambda(long long) '
         '(instance 1)]>(long long, T1)', 'pfor Solver::solve_impl #1'),
        ('void fd::k_pfor<void fd::Solver::factor_impl<(int)4>()::[lambda(long long) (instance 1)]>(long long, T1)',
         'pfor Solver::factor_impl #1'),
        ('regular_fft_factor<...>', 'regular_fft_factor'),
        ('ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096>)', 'ncclDevKernel_SendRecv'),
    ]:
        got = kname(t)
        print(('ok   ' if got == want else 'FAIL ') + f'{got!r}  (expected {want!r})')

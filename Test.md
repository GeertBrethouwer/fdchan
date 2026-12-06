# Testing FDCHAN on Arrhenius

FDCHAN has never been compiled with nvcc or run on a GPU. The CUDA code is the same kernel code that runs in the
tested CPU build, but expect a first round of compiler errors. Everything below marked *expected* comes from CPU
runs on a laptop or from estimates, not from measurements on Arrhenius.

Module, account and partition names follow HiCHAN's `examples/arrhenius_job.sh`; adjust them if yours differ.

## 1. Get and build the code

```bash
cd $HOME
git clone https://github.com/GeertBrethouwer/fdchan.git
cd fdchan
module load GPU/buildenv-nvhpc/25.9-cu13.0
```

Build four executables. Each build gets its own name (`build/fdchan[_gpu][_sp][_mpi]`); `EXE=` gives another one.

```bash
make GPU=cuda ARCH=sm_90                                                             # 1 GPU: build/fdchan_gpu
make GPU=cuda ARCH=sm_90 MPI=1 NCCL=1 MPICXX=mpicxx                                  # several GPUs: build/fdchan_gpu_mpi
make GPU=cuda ARCH=sm_90 DEFS=-DFD_DEBUG_SYNC EXE=build/fdchan_gpu_dbg               # error check after every kernel
make CXX=g++ EXE=build/fdchan_cpu                                                    # CPU reference (Grace)
```

| setting | value |
|---|---|
| compiler | `nvcc` from the NVIDIA HPC SDK (`-x cu --extended-lambda --expt-relaxed-constexpr -arch=sm_90`) |
| libraries | `-lcufft`; with `MPI=1` also the flags of `mpicxx --showme:compile` / `--showme:link` |
| MPI | must be CUDA-aware: device pointers are passed to `MPI_Sendrecv` and `MPI_Alltoallv` |

If `mpicxx --showme:compile` does not work (not an Open MPI / HPC-X wrapper), set the flags by hand:
`make ... MPI=1 MPI_CFLAGS="-I<mpi>/include" MPI_LFLAGS="-L<mpi>/lib -lmpi"`.

`make test` (CPU, `make CXX=g++ test`) runs the operator and pressure-solver tests in a few seconds; every line of
the pressure test should show differences of 1e-12 or smaller.

Things to look for in the nvcc output, since these constructs have never been through nvcc:

- the nested lambdas passed to `band_solve_piv` inside `solve_impl` (extended `__host__ __device__` lambdas);
- `fabs`, `sqrt` and the `cplx` operators in device code;
- the templates `solve_impl<K>` for K = 4, …, 16 (only K = 4 is used with the default compact y scheme).

Send me the compiler errors as they are; most will be quick fixes.

## 2. Validation on one GPU

Run the tests with `fdchan_gpu_dbg` first. It stops at the first failing kernel with a message `GPU error in ...`.
When they pass, repeat them with `fdchan_gpu`.

### 2.1 Laminar Poiseuille flow (seconds)

```bash
mkdir -p $HOME/fdchan_tests/laminar && cd $HOME/fdchan_tests/laminar
cp $HOME/fdchan/examples/laminar/input.txt .
srun -n 1 --gpus=1 $HOME/fdchan/build/fdchan_gpu_dbg input.txt
```

Expected (the same on the CPU):

```
step      100  t = 5.00000  dt = 5.000e-02  Ub = 1.000000  -dp/dx = 3.000000e-03  Re_tau = 54.77  div = 2.6e-16 ...
step      200  t = 10.00000  dt = 5.000e-02  Ub = 1.000000  -dp/dx = 3.000000e-03  Re_tau = 54.77  div = 2.7e-16 ...
```

−dp/dx must be exactly 3/Re and `div` must stay at round-off (1e-16 to 1e-15).

### 2.2 Tollmien–Schlichting wave (about 10–20 minutes on one GPU)

```bash
mkdir -p $HOME/fdchan_tests/ts && cd $HOME/fdchan_tests/ts
cp $HOME/fdchan/examples/ts_wave/{input.txt,fit.py} .
srun -n 1 --gpus=1 $HOME/fdchan/build/fdchan_gpu input.txt
python3 fit.py data/log.dat 250
```

Expected:

```
omega_i = -2.78324156e-03   abs. error = 3.41e-07   rel. error = 1.22e-04
```

The same input with HiCHAN (ny = 65, `examples/ts_wave`) gives −2.78324103e-3: both codes use the same compact
stencils and the advective form. The GPU result should agree with the CPU value to about 7 digits (log.dat has 7 significant digits, as HiCHAN's). This case
is tiny (4 × 65 × 1), so the run time is set by kernel launches (175 000 steps), not by the GPU's speed; it says
nothing about performance. On the laptop CPU it took 375 s.

### 2.3 Turbulent channel from noise: GPU against CPU (minutes)

The random initial field depends on the C++ library, so compare the GPU build with the CPU build on Arrhenius,
not with numbers from elsewhere.

```bash
mkdir -p $HOME/fdchan_tests/turb_{gpu,cpu} && cd $HOME/fdchan_tests
for d in turb_gpu turb_cpu; do
  sed -e '/^iout_/d' -e '/^tstats/d' -e '/^tmax/d' -e '/^nstep/d' -e '/^timing/d' \
      $HOME/fdchan/examples/turb_coarse/input.txt > $d/input.txt
  printf "nstep = 30\niout_log = 10\ntiming = 1\n" >> $d/input.txt
done
(cd turb_gpu && srun -n 1 --gpus=1 $HOME/fdchan/build/fdchan_gpu input.txt)
(cd turb_cpu && srun -n 1 -c 72 $HOME/fdchan/build/fdchan_cpu input.txt)
diff turb_gpu/data/log.dat turb_cpu/data/log.dat
```

Expected: the two `log.dat` files agree in (nearly) all of the 7 printed digits after 30 steps; only the `div_max`
column (round-off itself, about 1e-15) differs completely. cuFFT and the CPU FFT round differently, so bitwise
agreement is not expected, and differences grow slowly in time (the flow is chaotic).

## 3. Several GPUs

### 3.1 Same case on 1, 2 and 4 GPUs (one node)

Use the turbulent input of 2.3 (nz = 48, so 4 GPUs get 12 z-planes each) in directories `r1`, `r2`, `r4`:

```bash
srun --mpi=pmix -n 1 --gpus-per-node=1 $HOME/fdchan/build/fdchan_gpu_mpi input.txt   # in r1
srun --mpi=pmix -n 2 --gpus-per-node=2 $HOME/fdchan/build/fdchan_gpu_mpi input.txt   # in r2
srun --mpi=pmix -n 4 --gpus-per-node=4 $HOME/fdchan/build/fdchan_gpu_mpi input.txt   # in r4
```

Expected:

- stdout: `FDCHAN (GPU build, N rank(s), double precision)` and
  `parallel  N rank(s), z-slabs of ... planes, ... x-modes per rank in the pressure solve`;
- the `log.dat` files of r1, r2 and r4 agree to all printed digits except `div_max` (on the CPU, 1–4 ranks agreed
  to all digits of the earlier 11-digit log format; only the order of the global sums differs, at the 1e-15 level);
- r1 agrees with `fdchan_gpu` of 2.3 to all printed digits (`fdchan_gpu` and `fdchan_gpu_mpi` on one rank do the same
  arithmetic).

On one node, Open MPI's libfabric (OFI) components abort in `MPI_Init` on Arrhenius (`free(): invalid pointer` in
`libfabric.so`, called from `opal_common_ofi_fi_domain`). Disable them before `srun`, as
`examples/arrhenius_mpi.sh` does automatically when the job has one node:

```bash
export OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi
```

With `NCCL=1` the halo exchanges and all-to-alls use NCCL. On one node NCCL's libfabric network plugin must be
switched off: it fails on Arrhenius (`NET/OFI Couldn't create domain`, then `Failed to initialize any NET plugin`
and `ncclCommInitRank: invalid usage`). The site sets `NCCL_NET_PLUGIN=.../libnccl-net-ofi.so` and
`NCCL_NET="AWS Libfabric"` again in every task, after `srun` has copied the job's environment, so `export` in the job
script has no effect. Set them on the `srun` command line instead, as `examples/arrhenius_mpi.sh` does:

```bash
srun --mpi=pmix env NCCL_NET_PLUGIN=none NCCL_NET=Socket $HOME/fdchan/build/fdchan_gpu_mpi input.txt
```

Inside the node the GPUs still communicate over NVLink (Socket is only NCCL's transport between nodes). To see
what a task gets: `srun -n 1 env NCCL_NET_PLUGIN=none NCCL_NET=Socket bash -c 'env | grep ^NCCL_NET'`.

A first 4-GPU run (about 1e9 points) with the MPI path spent 9.3 of 10.5 s per step in the all-to-alls (1–2 GB/s
per GPU). With NCCL the `all-to-all transposes` line of the timing report should drop to well under 0.1 s per
step. Compare both paths in one build with `comm_backend = mpi` / `nccl` in the input: `log.dat` must agree to all
printed digits (on the CPU, with a test stand-in for NCCL, they agree bit for bit).

If an MPI run (`comm_backend = mpi`) crashes in `MPI_Sendrecv` or `MPI_Alltoallv` (segmentation fault, `cuda` errors from UCX), the MPI is not
handling device pointers. Tell me; staging through host memory is a small change.

### 3.2 Restart on a different number of GPUs

In a new directory: run the input of 2.3 with `nstep = 20` on 2 GPUs. Then set
`init_type = restart`, `restart_file = data/restart.bin`, `nstep = 10` and run on 4 GPUs.

Expected: the last line of `data/log.dat` (step 10 of the second run, t identical) agrees with step 30 of `r4`
(or r1) to all printed digits. On the CPU this was exact.

### 3.3 Two nodes

Repeat 3.1 with 8 GPUs on two nodes (`examples/arrhenius_mpi.sh`, `srun --mpi=pmix`). With more than one node the
script keeps the site's MPI and NCCL settings (libfabric with the Slingshot provider `cxi`). `examples/arrhenius_nccl_test.sh`
checks both on two nodes without FDCHAN: MPI works with the site's settings and fails with the libfabric components
off (TCP only); NCCL reaches about 21 GB/s per GPU between the nodes with the site's plugin (sockets: 1.7 GB/s).
nz = 48 gives 6 planes per GPU, still above the minimum of 3. The same agreement is expected.

### 3.4 Compact differences in z (`z_scheme = compact`)

First the derivatives alone, on one GPU (the same test runs on the CPU in `make test`):

```bash
make GPU=cuda ARCH=sm_90 MPI=1 NCCL=1 MPICXX=mpicxx build/test_zcompact
srun -n 1 --gpus=1 env OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi build/test_zcompact
```

Expected: `vs scheme` at round-off (about 1e-14 for D1z, up to 1e-11 for D2z on the finest grid), orders 4, 6, 8
against the exact derivative, and `compact z: OK`. On 4 GPUs (`srun -n 4 ...`) the same: this checks the
distributed solve and its exchange between the GPUs.

`examples/arrhenius_zcompact_test.sh` runs all of this section except the timing (one node, 4 GPUs) and prints a
summary. Then the solver: the input of 2.3 with `nz = 100`, `z_scheme = compact`, `fd_order_z = 8`, on 1 and 2 GPUs (50
planes per GPU; compact 8th order needs at least 49). Expected: `log.dat` of 1 and 2 GPUs agree to all printed
digits except `max|div|`, and `max|div|` stays at round-off (on the CPU ≤ 1e-14). With too few planes per GPU
fdchan stops at start-up and says how many it needs.

For the performance, run the production case once with `z_scheme = explicit` (`fd_order_z = 6`) and once with
`z_scheme = compact` (`fd_order_z = 6` and 8) at the same nz, `timing = 1`. The difference per step is the cost of
the compact derivatives; compact z then allows about 30 % (6th) or 40 % (8th) fewer z-points for the same accuracy.

### 3.5 Scalars (`nscal > 0`)

`examples/arrhenius_scalars_test.sh` (one node, about 10 minutes) builds nothing; build first as its header says
(`rm -f build/test_scalars` before `make ... build/test_scalars`, so that the GPU version replaces a CPU one). It runs

1. `build/test_scalars` on 1 and 4 GPUs (the CPU version runs in `make test`). Expected `scalars: OK`: decay of single
   modes (Dirichlet and Neumann walls, θ = 0, 0.5, 1) against the exact decay (about 6e-8 for θ ≤ 0.5, 1e-4 for
   θ = 1, which is first order in time; Neumann 3e-4 at ny = 41, 3rd order in y), steady profiles with Neumann walls
   and sources (3e-11), hydrostatic balance with Ri = 2 (velocity ≤ 1e-16), the advective, divergence and skew
   forms within 3e-3 of each other. In single precision (`FD=$HOME/fdchan_sp`) the errors stop at about 1e-4.
2. `examples/turb_scalars` for 30 steps on 1 and 2 GPUs. Expected: `log.dat` agrees in all printed digits except
   max|div|; dS2dy_b stays exactly 0.5 (Neumann wall).
3. a restart written on 1 GPU (step 20) and read on 2: the first line equals the line of step 20.

The summary also prints the time of the scalars from `timing_report.txt` (the explicit terms are part of the
nonlinear terms, the update and implicit y-solve a separate line). Per scalar and stage: 3 backward and 1 forward
x-FFT (advective form; 4 + 4 for divergence and skew), one halo exchange (two for divergence and skew), and the
y-solve (local, no communication). Expect each scalar to cost about a third to a half of the velocity's nonlinear
terms.

### 3.6 Overlap of communication and computation (`overlap_scalars`, `p_chunks`)

`examples/arrhenius_overlap_test.sh` runs a production case four times from its restart file (`RUN`, nothing in
it is changed): as in the input, with `overlap_scalars = 1`, with `p_chunks = 4`, and with both, and compares them:

```bash
sbatch -A <your-account> --export=ALL,RUN=/scratch/geert/fdchan_run $HOME/fdchan/examples/arrhenius_overlap_test.sh
```

Expected: `overlap_scalars` gives a `log.dat` identical to the run without it; `p_chunks` agrees in all printed
digits except max|div| (the chunks' z-FFT plans may round differently); the summary gives the time per step.
On the CPU (where the work is not concurrent, but the order and buffers are the same) every option was checked bit
for bit against the version before, built without fused multiply-adds (`-ffp-contract=off`): 1, 2, 3 ranks, MPI and
the NCCL stand-in, explicit and compact z, two scalars (buoyant, skew form, Neumann wall).

Also new: the halos of u, v, w go in one exchange, both directions of every halo and compact-z exchange in one NCCL
group (fewer, larger messages; identical results), and an error on one rank (e.g. an input that does not fit the
number of ranks) stops all ranks at once with MPI_Abort instead of leaving them waiting.

## 4. Performance

All runs with `timing = 1` in the input: at the end FDCHAN prints the same kind of timing report as HiCHAN
(also in `data/timing_report.txt`): the time in each part (nonlinear terms, right-hand side, pressure, x- and
z-FFTs, all-to-alls, halo exchanges, output) with min/mean/max over the ranks, and the distribution of the time
per step; `data/timing_steps.dat` has one line per step. Use 200 steps and `iout_log = 50`, `iout_stats = 0`,
`iout_restart = 0`.

`timing_sync = 1` (default) synchronises the GPU around every part; for the final number of a configuration run
once more with `timing = 0`, or with `timing_sync = 0` (the time per step is then exact, the parts less so).

Run B and F1 a second time with `fuse_y = 0`. The default `fuse_y = 1` forms the y-derivatives inside the kernels
that use them; it reads and writes less memory but uses one GPU thread per y-line instead of one per point. Both
give the same `log.dat` to the last digit; keep whichever is faster (expected: `fuse_y = 1` for the large grids).

### 4.1 One GPU, Re_τ = 180

| run | code | grid | input |
|---|---|---|---|
| A | HiCHAN | 128 × 129 × 128 modes | `examples/retau180`, `nscal = 0`, `timing = .true.` |
| B | FDCHAN | 128 × 129 × 128 | `examples/retau180/input.txt` with `nz = 128` |
| C | FDCHAN | 128 × 129 × 192 | `examples/retau180/input.txt` as it is (1.5× points in z for the same accuracy) |

`examples/arrhenius_bench.sh` runs B, C and A in one job (edit the paths at the top).

Read: time per step, and the `dt` column of `log.dat` after the first 100 steps. Both codes use RK3 with the same
CFL rule structure, but compare the time per unit of simulated time, (time per step) / dt, not only the time per step.

### 4.2 Production-size case on 16 GPUs

Your 2560 × 385 × 1920 case, without the scalar (FDCHAN has no scalars yet), 4 nodes × 4 GPUs:

| run | code | grid | notes |
|---|---|---|---|
| P0 | HiCHAN | 2560 × 385 × 1920 modes, `nscal = 0` | your best `&parallel` settings |
| F1 | FDCHAN | 2560 × 385 × 1920 | `mpirun -n 16`, 120 z-planes per GPU |
| F2 | FDCHAN | 2560 × 385 × 2880 | equal z-accuracy (1.5×), 180 planes per GPU |

Memory: FDCHAN prints its array memory on rank 0 at start-up; about 240 bytes per grid point in total, so about
28 GB per GPU for F1 and 43 GB for F2 (96 GB available).

Then strong scaling of F1 on 8, 16 and 32 GPUs (240, 120, 60 planes per GPU).

## 5. Expected performance (estimates, not measurements)

### 5.1 One GPU

From the memory-traffic model in DESIGN.md: at the same grid one FDCHAN stage moves about 0.6× the data of a
HiCHAN stage. If both codes reach a similar fraction of the memory bandwidth, B should be 1.3–1.7× faster per step
than A, and C about as fast as A. This is uncertain in both directions:

- against FDCHAN: its kernels are only partly tuned (the banded LU keeps its rows in local memory; the y-derivatives
  are fused into the kernels that use them and the all-to-all packing uses tiled transposes, but neither has run on a
  GPU yet);
- for FDCHAN: one x-FFT per transform instead of a 2D FFT plus two transposes, on a grid without z-dealiasing.

For this small grid (2–3 million points) kernel-launch overhead may dominate both codes.

### 5.2 Several nodes

Communication per RK stage and GPU for F1: halo exchanges of about 0.24 GB with the two neighbours and two
all-to-alls of about 0.95 GB each, roughly 2 GB in total. HiCHAN moves about 21 GB per stage and GPU for the same
grid without scalar (9 transforms with two transposes each). With an effective 5–15 GB/s per GPU between nodes:

| run | communication per step | computation per step | time per step |
|---|---|---|---|
| P0 (HiCHAN, no scalar) | 4–13 s | 1–3 s | 5–15 s |
| F1 | 0.4–1.3 s | 0.2–0.6 s | 0.6–2 s |
| F2 | 0.6–1.9 s | 0.3–0.9 s | 0.9–3 s |

So when HiCHAN is limited by the network, FDCHAN should be several times faster per step (about 5–10× for F1,
3–7× for F2). Treat these as correct to a factor of two at best; the all-to-all throughput on Arrhenius and the
efficiency of the untuned kernels are the main unknowns. If the `communication` line of FDCHAN's timing report is
small, the kernels are the limit and there is room for tuning.

## 6. What to send back

- compiler errors from step 1, if any;
- 2.1 and 2.2: the last lines of stdout and the `fit.py` result;
- 2.3, 3.1, 3.2: the last line of each `log.dat` (or the `diff`);
- 4 and 5: `timing_report.txt` of both codes, the `dt` column after 100 steps, and the memory line FDCHAN prints
  at start-up.

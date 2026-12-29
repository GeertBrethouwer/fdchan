#!/bin/bash
#
# Profile of FDCHAN on Arrhenius (GH200), after stag4dns's examples/arrhenius_profile.sh:
#   1. the FDCHAN timers of a short run without profiler (with p_chunks > 1 also the parts of the pipelined
#      pressure step, measured with events on the GPU streams);
#   2. Nsight Systems on rank 0: GPU kernel time per FDCHAN function and per kernel, idle gaps of the GPU and what
#      the host does in them, overlap of the streams, which kernels the NCCL kernels follow;
#   3. Nsight Compute on rank 0: DRAM traffic, bandwidth, registers, occupancy and warp stall reasons of the kernels.
# Only rank 0 is profiled; the other ranks run normally. The settings of input.txt are used (the same number of
# nodes and ranks as the production job: give -N), with few steps and no output files.
#
# Build FDCHAN first, as for the production runs (examples/arrhenius_mpi.sh), then submit from the run directory
# (input.txt, restart file; nothing in it is changed: everything goes to profile_<jobid>/):
#   sbatch -A <your-project> -N 2 $HOME/fdchan/examples/arrhenius_profile.sh
# and send profile_<jobid>/profile_summary.txt. The full reports (.nsys-rep, .ncu-rep) can be opened in the
# Nsight GUIs.
#
# Settings (environment, e.g. sbatch --export=ALL,NSTEP_NSYS=30 ...):
#   EXE         executable (default $HOME/fdchan/build/fdchan_gpu_mpi)
#   INPUT       input file in the run directory (default input.txt)
#   NSTEP_TR    time steps of the run without profiler (default 20; 0 = skip section 1)
#   NSTEP_NSYS  time steps of the Nsight Systems run (default 10; 0 = skip section 2)
#   NCU_STEPS   time steps of the Nsight Compute run (default 3; 0 = skip section 3)
#   NCU_SKIP    matching kernel launches skipped before Nsight Compute measures (default 600: the start-up and
#               the first time step; one time step has about 470 of them)
#   NCU_COUNT   kernel launches measured by Nsight Compute (default 150: about one RK stage)
#   NCU_SET     Nsight Compute sections (default: speed of light, memory, occupancy, launch, warp states and
#               instructions; 'full' takes much longer: every kernel is replayed for each pass)
#   EXTRA       input items added to all profile runs, lines separated by ';' (e.g. EXTRA='overlap_scalars = 0')
#   KERNELS     regular expression of the (demangled) kernel names for Nsight Compute (default: FDCHAN's and
#               cuFFT's kernels; NCCL kernels cannot be measured, their replay needs the other ranks)
#
#SBATCH -J fdprof
##SBATCH -A naiss20XX-X-XX       # your project (or sbatch -A ...)
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH -t 01:30:00

module load GPU/buildenv-nvhpc/25.9-cu13.0

FD=${FD:-$HOME/fdchan}
EXE=${EXE:-$FD/build/fdchan_gpu_mpi}
INPUT=${INPUT:-input.txt}
NSTEP_TR=${NSTEP_TR:-20}
NSTEP_NSYS=${NSTEP_NSYS:-10}
NCU_STEPS=${NCU_STEPS:-3}
NCU_SKIP=${NCU_SKIP:-600}
NCU_COUNT=${NCU_COUNT:-150}
NCU_SET=${NCU_SET:-}
KERNELS=${KERNELS:-'k_pfor|k_ptranspose|k_rowsum|k_maxred|fft|kernel_wrapper|process_kernel'}

# ---- environment as in examples/arrhenius_mpi.sh
NNODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
export NCCL_DEBUG=WARN OMP_NUM_THREADS=1
if [ "$NNODES" -eq 1 ]; then
  export OMPI_MCA_btl=^ofi OMPI_MCA_mtl=^ofi
  unset FI_PROVIDER
  NCCL_TASK_ENV="NCCL_NET_PLUGIN=none NCCL_NET=Socket"
else
  unset OMPI_MCA_btl OMPI_MCA_mtl
  NCCL_TASK_ENV=""
  export FI_PROVIDER=cxi FI_LOG_LEVEL=warn
fi

RUN=$(cd ${RUN_DIR:-$SLURM_SUBMIT_DIR} && pwd) || { echo "run directory ${RUN_DIR:-} not found"; exit 1; }
[ -f $RUN/$INPUT ] || { echo "no $INPUT in $RUN"; exit 1; }
[ -x $EXE ] || { echo "$EXE not found: build FDCHAN first (examples/arrhenius_mpi.sh)"; exit 1; }
OUT=$RUN/profile_${SLURM_JOB_ID:-$$}
mkdir -p $OUT/bin
SUM=$OUT/profile_summary.txt
exec > >(tee -a $OUT/job.log) 2>&1
cp $EXE $OUT/bin/; X=$OUT/bin/$(basename $EXE)
NR=${SLURM_NTASKS:-4}

# ---- profilers (from the NVIDIA HPC SDK module, or on the PATH)
find_tool() {
  local t=$1 p d
  p=$(command -v $t 2>/dev/null) && { echo $p; return; }
  for d in ${NVHPC_ROOT:-} ${NVHPC:-} $(dirname $(dirname $(command -v nvc++ 2>/dev/null) 2>/dev/null) 2>/dev/null)/..; do
    p=$(ls -d $d/profilers/Nsight_*/{bin,target-linux-sbsa-armv8,}/$t 2>/dev/null | head -1)
    [ -n "$p" ] && [ -x "$p" ] && { echo $p; return; }
  done
}
NSYS=$(find_tool nsys); NCU=$(find_tool ncu)
echo "nsys: ${NSYS:-NOT FOUND}"; echo "ncu:  ${NCU:-NOT FOUND}"

# ---- input of the profile runs: input.txt with items appended (the last value of a key counts): few steps, no
#      restart/stats/sample files, timers on, the restart file read from the run directory
val() { grep -E "^[[:space:]]*$1[[:space:]]*=" $RUN/$INPUT | tail -1 | sed -E 's/^[^=]*=[[:space:]]*//; s/[[:space:]]*([!#].*)?$//'; }
RF=$(val restart_file); IT=$(val init_type)
[ "$IT" = restart ] || echo "NOTE: init_type = '$IT' (not restart): the profile is of the first steps from that initial condition"
mkin() {   # mkin <dir> <nstep>
  mkdir -p $1/data
  { cat $RUN/$INPUT; echo; echo "! ---- arrhenius_profile.sh"
    echo "nstep = $2"; echo "data_dir = data"; echo "timing = 1"; echo "timing_sync = 1"
    echo "iout_restart = 0"; echo "iout_save_stats = 0"; echo "iout_stats = 0"; echo "iout_samples = 0"; echo "tout_samples = 0"
    echo "final_restart = 0"
    [ -n "${EXTRA:-}" ] && echo "$EXTRA" | tr ';' '\n' | sed 's/^ *//' 
    [ -n "$RF" ] && case $RF in /*) echo "restart_file = $RF" ;; *) echo "restart_file = $RUN/$RF" ;; esac
  } > $1/input.txt
}

# profiler (command in PROF) on rank 0 only
cat > $OUT/rank0.sh << 'EOF'
#!/bin/bash
if [ "${SLURM_PROCID:-0}" = 0 ]; then exec $PROF "$@"; else exec "$@"; fi
EOF
chmod +x $OUT/rank0.sh
runfd() {   # run, and note the exit code and the end of run.log in the summary if it failed
  srun --mpi=pmix env $NCCL_TASK_ENV "$@" input.txt > run.log 2>&1; local rc=$?
  echo "  exit code $rc; $PWD/run.log"
  [ $rc -eq 0 ] || { echo; echo "!!!! $PWD: exit code $rc, end of run.log:"; tail -15 run.log; } >> $SUM
}

{
echo "FDCHAN profile, job ${SLURM_JOB_ID:-}, $(date), $NNODES node(s), $NR ranks, nodes ${SLURM_JOB_NODELIST:-$(hostname)}"
echo "fdchan $(cd $FD && git log -1 --format='%h %s' 2>/dev/null) ($(cd $FD && git rev-parse --abbrev-ref HEAD 2>/dev/null))"
echo "executable $EXE; run directory $RUN${EXTRA:+; extra input: $EXTRA}"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv,noheader | head -1
} > $SUM

# ---- 1. timers without profiler
if [ "$NSTEP_TR" -gt 0 ] 2>/dev/null; then
  echo "== run without profiler, $NSTEP_TR steps"
  mkin $OUT/timers $NSTEP_TR; cd $OUT/timers; runfd $X
  {
  echo; echo "==================== 1. FDCHAN timers ($NSTEP_TR steps, no profiler) ===================="
  grep -E '^(grid|time|scalars|parallel|overlap|memory|pressure) ' run.log
  grep -E '^step ' run.log | tail -2
  cat data/timing_report.txt 2>/dev/null || tail -20 run.log
  } >> $SUM
fi

# ---- 2. Nsight Systems on rank 0
if [ -n "$NSYS" ] && [ "$NSTEP_NSYS" -gt 0 ] 2>/dev/null; then
  echo "== Nsight Systems, $NSTEP_NSYS steps"
  mkin $OUT/nsys $NSTEP_NSYS; cd $OUT/nsys
  export PROF="$NSYS profile -o $OUT/nsys/rank0 --force-overwrite true -t cuda,nvtx --sample=none --cpuctxsw=none"
  runfd $OUT/rank0.sh $X
  {
  echo; echo "==================== 2. GPU of rank 0 (Nsight Systems, $NSTEP_NSYS steps) ===================="
  grep -E '^ +time per step|min / median' data/timing_report.txt 2>/dev/null
  if [ -f rank0.nsys-rep ]; then
    : > stats.err
    # the SQLite export has the full demangled kernel names (the issuing FDCHAN function, tools/kname.py)
    $NSYS export --type sqlite -o rank0.sqlite rank0.nsys-rep > /dev/null 2>>stats.err
    if [ -f rank0.sqlite ]; then
      python3 $FD/tools/kernel_groups.py rank0.sqlite $NSTEP_NSYS 2>&1 || echo "(kernel table failed)"
    else
      $NSYS stats -q --force-export=true -r cuda_gpu_kern_sum -f csv rank0.nsys-rep > kern.csv 2>>stats.err \
        || $NSYS stats -q --force-export=true -r gpukernsum -f csv rank0.nsys-rep > kern.csv 2>>stats.err
      python3 $FD/tools/kernel_groups.py kern.csv $NSTEP_NSYS 2>&1 || { echo "(kernel table failed)"; tail -5 stats.err; }
    fi
    K=$($NSYS stats -q --force-export=true -r cuda_gpu_mem_time_sum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K=$($NSYS stats -q --force-export=true -r gpumemtimesum rank0.nsys-rep 2>>stats.err)
    echo; echo "$K" | head -20
    echo; echo "---- GPU timeline of rank 0: idle time, overlap of streams, what the NCCL kernels follow"
    echo "     (from the first kernel of Solver::nonlinear; includes the start-up step)"
    $NSYS stats -q --force-export=true -r cuda_gpu_trace -f csv rank0.nsys-rep > gputrace.csv 2>>stats.err \
      || $NSYS stats -q --force-export=true -r gputrace -f csv rank0.nsys-rep > gputrace.csv 2>>stats.err
    python3 $FD/tools/nsys_gaps.py gputrace.csv 'nonlinear' 2>&1 || python3 $FD/tools/nsys_gaps.py gputrace.csv '.' 2>&1 \
      || { echo "(timeline analysis failed)"; tail -5 stats.err; }
    echo; echo "---- what rank 0 does on the host while its GPU is idle"
    python3 $FD/tools/nsys_idle.py rank0.sqlite 'nonlinear' 20 2>&1 || python3 $FD/tools/nsys_idle.py rank0.sqlite '.' 20 2>&1 \
      || echo "(idle analysis failed)"
    echo; echo "---- CUDA API calls of rank 0 (host time, e.g. waiting in cudaStreamSynchronize)"
    K=$($NSYS stats -q --force-export=true -r cuda_api_sum rank0.nsys-rep 2>>stats.err)
    [ -n "$K" ] || K=$($NSYS stats -q --force-export=true -r cudaapisum rank0.nsys-rep 2>>stats.err)
    echo "$K" | head -22
  else
    echo "no report: see $OUT/nsys/run.log"; tail -20 run.log
  fi
  } >> $SUM
fi

# metrics of the Nsight Compute table (tools/ncu_summary.py)
M=gpu__time_duration.sum,dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum
M=$M,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
M=$M,sm__throughput.avg.pct_of_peak_sustained_elapsed
M=$M,launch__registers_per_thread,launch__block_size,launch__grid_size
M=$M,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct
M=$M,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct
M=$M,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
M=$M,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum

# ---- 3. Nsight Compute on rank 0
if [ -n "$NCU" ] && [ "$NCU_STEPS" -gt 0 ] 2>/dev/null; then
  echo "== Nsight Compute, sections ${NCU_SET:-default}, launches $NCU_SKIP + 1 .. $NCU_SKIP + $NCU_COUNT matching '$KERNELS'"
  mkin $OUT/ncu $NCU_STEPS; cd $OUT/ncu
  if [ -n "$NCU_SET" ]; then NCU_SEC="--set $NCU_SET"
  else NCU_SEC=""; for x in SpeedOfLight MemoryWorkloadAnalysis Occupancy LaunchStats WarpStateStats InstructionStats; do NCU_SEC="$NCU_SEC --section $x"; done; fi
  echo "(Nsight Compute started $(date +%H:%M); if this section stays empty the job ran out of time: lower NCU_COUNT)" >> $SUM
  export PROF="$NCU $NCU_SEC --metrics $M --kernel-name-base demangled -k regex:$KERNELS -s $NCU_SKIP -c $NCU_COUNT --import-source no -f -o $OUT/ncu/rank0"
  runfd $OUT/rank0.sh $X
  # grid points per rank: nx * ny * nz / ranks
  NPTS=$(cat run.log $OUT/timers/run.log 2>/dev/null | awk '/^grid /{for(i=1;i<=NF;i++){if($i=="nx")nx=$(i+2);if($i=="ny")ny=$(i+2);if($i=="nz")nz=$(i+2)}; gsub(",","",nx);gsub(",","",ny);gsub(",","",nz); printf "%d\n", nx*ny*nz/'$NR'; exit}')
  {
  echo; echo "==================== 3. kernels of rank 0 (Nsight Compute, ${NPTS:-?} grid points per rank) ===================="
  if [ -f rank0.ncu-rep ]; then
    $NCU -i rank0.ncu-rep --print-kernel-base demangled --page raw --csv --metrics $M > metrics.csv 2> metrics.err
    python3 $FD/tools/ncu_summary.py metrics.csv $NPTS 2>&1 || { echo "(summary failed)"; head -5 metrics.err; }
    $NCU -i rank0.ncu-rep --print-kernel-base demangled --page raw --csv > raw_all.csv 2> raw_all.err
    echo; echo "---- warp stall reasons, instructions and loads per point (tools/ncu_stalls.py; first launch per kernel)"
    python3 $FD/tools/ncu_stalls.py raw_all.csv "${STALL_KERNELS:-.}" $NPTS 2>&1 | head -400 || { echo "(failed)"; head -3 raw_all.err; }
    $NCU -i rank0.ncu-rep --page details > $OUT/ncu_details.txt 2>&1
  else
    echo "no report: see $OUT/ncu/run.log"
    grep -iE 'ERR_NVGPUCTRPERM|permission|==ERROR==|==WARNING==' run.log | sort -u | head -10
  fi
  echo "Nsight Compute messages:"; grep -E '^==(PROF|ERROR|WARNING)==' run.log | grep -v 'Profiling "' | sort | uniq -c | head -10
  echo "kernels profiled: $(grep -c '==PROF== Profiling' run.log)"
  } >> $SUM
fi

echo "done: send $SUM"

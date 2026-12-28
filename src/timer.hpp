// Optional timers (timing = 1 in the input), as in HiCHAN's mod_timer:
//   * accumulated wall-clock time of the main parts of the code, reported at the end of the run (stdout and
//     data_dir/timing_report.txt), with the number of calls and the min/mean/max over the MPI ranks;
//   * wall-clock time of every time step (max/min/mean over the ranks) and of its main parts, written to
//     data_dir/timing_steps.dat, to look for spikes in the performance; the report lists the slowest steps.
//
// GPU kernels, FFTs and copies run asynchronously on the solver stream. With timing_sync = 1 (default) every
// timer waits for the GPU when it starts and stops, so that the time is attributed to the right part; this
// removes some overlap of kernel launches. With timing_sync = 0 the parts are less exact, but the time per step
// is exact (every step ends with a wait). The results do not depend on the timing settings.
#pragma once
#include <algorithm>
#include <chrono>
#include <functional>
#include <cstdio>
#include <string>
#include <vector>

#include "comm.hpp"

namespace fd {

enum TimerId {
  tm_loop, tm_rk, tm_nl, tm_dt, tm_rhs, tm_p, tm_cfr,
  tm_xfft, tm_zfft, tm_a2a, tm_halo,
  tm_log, tm_stats, tm_io,
  tm_p_rhs, tm_pack, tm_p_lu, tm_p_grad,  // parts of the pressure step
  tm_snl, tm_ssolve,                      // scalars: explicit terms (part of tm_nl), update and implicit y-solve
  tm_vsolve,                              // visc_theta > 0: grad p, implicit y-solve of u, v, w, pressure update
  // p_chunks > 1: parts of the pipelined pressure step, GPU time on the streams (timing events, no synchronisation)
  tm_pp_total, tm_pp_pack, tm_pp_zfft, tm_pp_lu, tm_pp_wait, tm_pp_a2af, tm_pp_a2ab,
  NTM
};

struct Timer {
  bool on = false, sync_gpu = true;
  bool paused = false;  // set while work for another stream is issued (overlap): no timing, no synchronisation
  double ttot[NTM] = {}, tbeg[NTM] = {};
  long ncall[NTM] = {};
  long gen = 0;                       // incremented by start(): measurements issued before it are discarded
  std::function<void()> before_report;  // reads the last pending event measurements
  void add(int id, double s) { ttot[id] += s; ++ncall[id]; }

  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void tic(int id) {
    if (!on || paused) return;
    if (sync_gpu) sync();
    tbeg[id] = now();
  }
  void toc(int id) {
    if (!on || paused) return;
    if (sync_gpu) sync();
    ttot[id] += now() - tbeg[id];
    ++ncall[id];
  }

  // ------------------------------------------------------------ per-step records
  // columns of timing_steps.dat after step, t, dt: step time (max, min, mean over the ranks), then the time of
  // the step (max over the ranks) in the nonlinear terms, the pressure, all-to-alls, halo exchanges and output
  static constexpr int NPART = 5, NCOL = 1 + NPART, NBUF = 200;
  double part(int c) const {
    switch (c) {
      case 0: return ttot[tm_nl];
      case 1: return ttot[tm_p];
      case 2: return ttot[tm_a2a];
      case 3: return ttot[tm_halo];
      default: return ttot[tm_log] + ttot[tm_stats] + ttot[tm_io];
    }
  }
  double prev[NPART] = {}, mark = 0;
  std::vector<double> buf, bufh;  // NCOL and 3 values per buffered step
  std::vector<double> hist;       // rank 0: step, t_max, t_min, t_mean, parts (max) of every step
  std::FILE* fs = nullptr;

  // call just before the time loop (all ranks)
  void start(const std::string& dir) {
    if (!on) return;
    sync();
    // count only the time loop (not the set-up, the initial projection and the first log line)
    for (int i = 0; i < NTM; ++i) { ttot[i] = 0; ncall[i] = 0; }
    ++gen;
    if (g_comm.root()) {
      fs = std::fopen((dir + "/timing_steps.dat").c_str(), "w");
      if (!fs) fatal("cannot open timing_steps.dat");
      std::fprintf(fs, "# wall-clock time per time step [s]: max/min/mean over the MPI ranks, and the time (max over the "
                       "ranks) spent in parts of the step\n");
      std::fprintf(fs, "#    step          time            dt    t_step_max    t_step_min   t_step_mean"
                       "   t_nonlinear    t_pressure   t_alltoall       t_halo      t_output\n");
    }
    for (int c = 0; c < NPART; ++c) prev[c] = part(c);
    mark = now();
    tic(tm_loop);
  }
  // call at the end of every time step (all ranks)
  void step(long istep, double t, double dt) {
    if (!on) return;
    sync();
    buf.push_back(now() - mark);
    for (int c = 0; c < NPART; ++c) { buf.push_back(part(c) - prev[c]); prev[c] = part(c); }
    bufh.push_back(double(istep)); bufh.push_back(t); bufh.push_back(dt);
    if (int(bufh.size()) / 3 == NBUF) flush();
    mark = now();  // the flush is not counted in the next step
  }
  void flush() {
    const int nb = int(bufh.size()) / 3;
    if (nb == 0) return;
    std::vector<double> mx = buf, mn(static_cast<size_t>(nb)), sm(static_cast<size_t>(nb));
    for (int j = 0; j < nb; ++j) mn[size_t(j)] = sm[size_t(j)] = buf[size_t(j * NCOL)];
    g_comm.allmax(mx.data(), int(mx.size()));
    g_comm.allmin(mn.data(), nb);
    g_comm.allsum(sm.data(), nb);
    if (g_comm.root()) {
      for (int j = 0; j < nb; ++j) {
        const double* m = &mx[size_t(j * NCOL)];
        const double mean = sm[size_t(j)] / g_comm.size;
        std::fprintf(fs, "%9ld %13.6e %13.6e", long(bufh[size_t(3 * j)]), bufh[size_t(3 * j + 1)], bufh[size_t(3 * j + 2)]);
        std::fprintf(fs, " %13.5e %13.5e %13.5e", m[0], mn[size_t(j)], mean);
        for (int c = 1; c < NCOL; ++c) std::fprintf(fs, " %13.5e", m[c]);
        std::fprintf(fs, "\n");
        hist.push_back(bufh[size_t(3 * j)]);
        hist.push_back(m[0]);
        hist.push_back(mn[size_t(j)]);
        hist.push_back(mean);
        for (int c = 1; c < NCOL; ++c) hist.push_back(m[c]);
      }
      std::fflush(fs);
    }
    buf.clear();
    bufh.clear();
  }

  // ------------------------------------------------------------ report
  // call after the time loop and the final output (all ranks)
  void report(long nsteps, double npoints, const std::string& dir) {
    if (!on) return;
    toc(tm_loop);
    if (before_report) before_report();
    flush();
    const int np = g_comm.size;
    double tmin[NTM], tmax[NTM], tsum[NTM];
    for (int i = 0; i < NTM; ++i) tmin[i] = tmax[i] = tsum[i] = ttot[i];
    g_comm.allmin(tmin, NTM);
    g_comm.allmax(tmax, NTM);
    g_comm.allsum(tsum, NTM);
    if (!g_comm.root()) return;
    if (fs) std::fclose(fs);
    fs = nullptr;
    std::FILE* fr = std::fopen((dir + "/timing_report.txt").c_str(), "w");
    std::FILE* out[2] = {stdout, fr};
    const double tloop = std::max(tsum[tm_loop] / np, 1e-30), ns = double(std::max(nsteps, 1L));
    const bool nccl = g_comm.use_nccl;
    struct Row { const char* name; int id; };
    const Row rows[] = {
        {"time loop (total)", tm_loop},
        {"  RK steps", tm_rk},
        {"    nonlinear terms (incl. x-FFTs, halos)", tm_nl},
        {"      of which scalars", tm_snl},
        {"    time-step limit (CFL, MPI_Allreduce)", tm_dt},
        {"    right-hand side (viscous terms, RK)", tm_rhs},
        {"    pressure", tm_p},
        {"      right-hand side (divergence, halo)", tm_p_rhs},
        {"      packing for the all-to-alls", tm_pack},
        {np == 1 ? "      all-to-all transposes (local copy)"
                 : nccl ? "      all-to-all transposes (NCCL)" : "      all-to-all transposes (MPI)", tm_a2a},
        {"      z-FFTs", tm_zfft},
        {"      banded LU solves (phi, D1 phi)", tm_p_lu},
        {"      gradient correction (halo, D1y phi)", tm_p_grad},
        {"      rest of the pressure", -3},
        {"    flow-rate correction (cfr)", tm_cfr},
        {"    implicit viscous y-solve (grad p, u v w, p)", tm_vsolve},
        {"    scalars (update, implicit y-solve)", tm_ssolve},
        {"    rest of the RK steps", -1},
        {"x-FFTs (all calls)", tm_xfft},
        {np == 1 ? "halo exchanges (local copies, all calls)"
                 : nccl ? "halo exchanges (NCCL, all calls)" : "halo exchanges (MPI, all calls)", tm_halo},
        {"log output (diagnostics, log.dat)", tm_log},
        {"statistics (sample, write)", tm_stats},
        {"restart files", tm_io},
        {"rest of the time loop", -2},
    };
    const char* line = "==========================================================================================\n";
    const char* dash = "------------------------------------------------------------------------------------------\n";
    for (std::FILE* u : out) {
      if (!u) continue;
      std::fprintf(u, "%s FDCHAN timing report: %ld time steps, %d MPI rank(s), timing_sync = %d, halos and "
                   "all-to-alls with %s\n", line, nsteps, np, int(sync_gpu), np == 1 ? "local copies" : nccl ? "NCCL" : "MPI");
      std::fprintf(u, " wall-clock times in s; min/mean/max over the ranks; %% of the mean time-loop time\n%s", dash);
      std::fprintf(u, "%-44s%8s%11s%11s%11s%8s%11s\n", " part of the code", "calls", "min", "mean", "max", "%", "ms/step");
      for (const Row& r : rows) {
        if ((r.id == tm_snl || r.id == tm_ssolve || r.id == tm_vsolve) && ncall[r.id] == 0) continue;  // not used
        if (r.id >= 0) {
          const double m = tsum[r.id] / np;
          std::fprintf(u, " %-43s%8ld%11.3f%11.3f%11.3f%8.1f%11.3f\n", r.name, ncall[r.id], tmin[r.id], m, tmax[r.id],
                       100 * m / tloop, 1000 * m / ns);
        } else {
          const double s =
              r.id == -1 ? (tsum[tm_rk] - tsum[tm_nl] - tsum[tm_dt] - tsum[tm_rhs] - tsum[tm_p] - tsum[tm_cfr] -
                              tsum[tm_ssolve] - tsum[tm_vsolve]) / np
              : r.id == -3 ? (tsum[tm_p] - tsum[tm_p_rhs] - tsum[tm_pack] - tsum[tm_a2a] - tsum[tm_zfft] - tsum[tm_p_lu] -
                              tsum[tm_p_grad]) / np
                           : (tsum[tm_loop] - tsum[tm_rk] - tsum[tm_log] - tsum[tm_stats] - tsum[tm_io]) / np;
          std::fprintf(u, " %-43s%8s%11s%11.3f%11s%8.1f%11.3f\n", r.name, "", "", s, "", 100 * s / tloop, 1000 * s / ns);
        }
      }
      const double comm = (tsum[tm_a2a] + tsum[tm_halo]) / np;
      std::fprintf(u, " %-43s%8s%11s%11.3f%11s%8.1f%11.3f\n", "communication (all-to-alls + halos)", "", "", comm, "",
                   100 * comm / tloop, 1000 * comm / ns);
      std::fprintf(u, " (x-FFTs and halo exchanges include the calls in the diagnostics of the log output)\n");
      if (!sync_gpu) std::fprintf(u, " (timing_sync = 0: GPU work may be attributed to a later part)\n");
      if (ncall[tm_pp_total] > 0) {
        // the pipelined pressure step: the main stream runs packing, z-FFTs and solves of one chunk while the
        // all-to-alls of the other chunks run on the communication stream
        const Row pr[] = {
            {"pipelined pressure step (main stream)", tm_pp_total},
            {"  packing, unpacking, transposes", tm_pp_pack},
            {"  z-FFTs", tm_pp_zfft},
            {"  banded LU solves (phi, D1 phi)", tm_pp_lu},
            {"  waiting for the all-to-alls", tm_pp_wait},
            {np == 1 ? "all-to-alls to the kx-slabs (local copy)" : "all-to-alls to the kx-slabs (comm. stream)", tm_pp_a2af},
            {np == 1 ? "all-to-alls back (local copy)" : "all-to-alls back (comm. stream)", tm_pp_a2ab},
        };
        std::fprintf(u, "%s pipelined pressure step (p_chunks): GPU time on the streams from timing events (no "
                     "synchronisation),\n part of 'rest of the pressure' above\n", dash);
        for (const Row& r : pr) {
          const double m = tsum[r.id] / np;
          std::fprintf(u, " %-43s%8ld%11.3f%11.3f%11.3f%8.1f%11.3f\n", r.name, ncall[r.id], tmin[r.id], m, tmax[r.id],
                       100 * m / tloop, 1000 * m / ns);
        }
        const double a2a = (tsum[tm_pp_a2af] + tsum[tm_pp_a2ab]) / np, hid = a2a - tsum[tm_pp_wait] / np;
        std::fprintf(u, " %-43s%8s%11s%11.3f%11s%8.1f%11.3f\n", "all-to-all time hidden behind computation", "", "", hid,
                     "", 100 * hid / tloop, 1000 * hid / ns);
#ifdef FD_GPU
        if (a2a > 0) std::fprintf(u, " (%.0f %% of the all-to-all time is hidden)\n", 100 * hid / a2a);
#else
        std::fprintf(u, " (CPU build: nothing overlaps; the all-to-alls run between the parts of the main stream and are\n"
                        " included in its total, so 'waiting' and 'hidden' have no meaning here)\n");
#endif
      }
    }
    // time per step: distribution and spikes
    const int W = 4 + NPART, nh = int(hist.size()) / W;
    if (nh > 0) {
      std::vector<double> ts(static_cast<size_t>(nh));
      for (int j = 0; j < nh; ++j) ts[size_t(j)] = hist[size_t(j * W + 1)];
      std::vector<double> srt = ts;
      std::sort(srt.begin(), srt.end());
      const double med = 0.5 * (srt[size_t((nh - 1) / 2)] + srt[size_t(nh / 2)]);
      double sum = 0;
      int nspike = 0;
      for (double x : ts) { sum += x; nspike += x > 2 * med; }
      std::vector<int> order(static_cast<size_t>(nh));
      for (int j = 0; j < nh; ++j) order[size_t(j)] = j;
      const int ntop = std::min(10, nh);
      std::partial_sort(order.begin(), order.begin() + ntop, order.end(),
                        [&](int a, int b) { return ts[size_t(a)] > ts[size_t(b)]; });
      for (std::FILE* u : out) {
        if (!u) continue;
        std::fprintf(u, "%s time per step (slowest rank), see timing_steps.dat:\n", dash);
        std::fprintf(u, "   min / median / mean / max [s] : %11.3e%11.3e%11.3e%11.3e\n", srt.front(), med, sum / nh, srt.back());
        std::fprintf(u, "   per step and grid point       : %11.3e s x #ranks\n", sum / nh / npoints * np);
        std::fprintf(u, "   steps slower than 2 x median  : %d (%.2f %%)\n", nspike, 100.0 * nspike / nh);
        std::fprintf(u, "   slowest steps [s]:     step     t_step  nonlin.   press.  alltoall    halo    output\n");
        for (int k = 0; k < ntop; ++k) {
          const double* h = &hist[size_t(order[size_t(k)] * W)];
          std::fprintf(u, "%17s%12ld%9.4f", "", long(h[0]), h[1]);
          for (int c = 0; c < NPART; ++c) std::fprintf(u, "%9.4f", h[4 + c]);
          std::fprintf(u, "\n");
        }
        std::fprintf(u, "%s", line);
      }
    }
    if (fr) std::fclose(fr);
    std::fflush(stdout);
  }
};

inline Timer g_timer;

}  // namespace fd

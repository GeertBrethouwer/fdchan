// Input: a plain text file with lines `key = value`; '!' or '#' start a comment.
#pragma once
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "backend.hpp"

namespace fd {

constexpr int NSMAX = 8;  // maximum number of scalars

struct Params {
  // grid
  int nx = 64, ny = 65, nz = 64;
  double lx = 4 * M_PI, lz = 2 * M_PI;
  std::string grid_type = "tanh";
  double grid_alpha = 3.0;
  int fd_order = 6;
  std::string y_scheme = "compact";  // compact (4, 6, 8) | explicit (2, 4, 6, 8)
  std::string nl_form = "rotational";  // FDCHAN: rotational (9 x-FFTs per stage) | advective (15);
                                       // SCCHAN: divergence (default for it, 13) | skew (33)
  std::string y_closure = "hichan";  // compact wall closures: hichan | explicit_wall
  int fd_order_z = 0;  // 0: same as fd_order
  std::string z_scheme = "explicit";  // explicit (fd_order_z 2, 4, 6, 8) | compact (fd_order_z 4, 6, 8)
  bool dealias = true;
  // physics
  double re = 2800;               // U h / nu
  std::string forcing = "cfr";    // cfr | cpg
  double ubulk = 1.0, dpdx = 0.0;  // dpdx: -dp/dx for cpg
  // time
  long nstep = 1000;
  double tmax = 1e30, wall_time_max = 1e30;
  bool final_restart = true;  // write data_dir/restart.bin at the end of the run (false: e.g. profiling runs)
  bool fixed_dt = false;
  double dt = 1e-4, dt_max = 0.05, dt_growth = 1.1;
  double cfl = 1.2, cfl_visc = 2.0;
  // theta of the viscous term in x and y (0: explicit; > 0: theta-method with the implicit y-solve and an
  // incremental pressure correction, as the scalars; z always explicit)
  double visc_theta = 0;
  int rk_stages = 3;  // low-storage RK3: 3 stages (Wray) or 4 stages (SIMSON user guide, Table 5.1)
  // initial condition
  std::string init_type = "laminar";  // laminar | noise | zero | zero_noise | mode | restart
  double init_amp = 0.1;
  int init_seed = 1;
  int mode_kx = 1, mode_kz = 0;
  std::string mode_file;  // optional v(y) profile for init_type = mode: lines "y Re(v) Im(v)"
  std::string restart_file = "restart.bin";
  bool reset_time = false;
  // output
  std::string data_dir = "data";
  int iout_log = 100, iout_stats = 0, iout_save_stats = 0, iout_restart = 0;
  double tstats_start = 0;
  bool stats_restart = true;  // init_type = restart: continue the averages of <restart_file>.stats (if present)
  // numbered restart files (time samples, e.g. for spectra): <samples_dir>/restart_t<time>.bin every iout_samples
  // steps and/or every tout_samples of simulation time, from tsamples_start on (0: off)
  int iout_samples = 0;
  double tout_samples = 0, tsamples_start = 0;
  std::string samples_dir;  // default: <data_dir>/samples
  int mode_log_kx = -1, mode_log_kz = 0;  // energy of one Fourier mode in log.dat (as HiCHAN; kx < 0: none)
  bool timing = false;       // timers: report at the end (timing_report.txt), time per step in timing_steps.dat
  bool timing_sync = true;   // timers wait for the GPU (exact attribution, a little overhead)
  std::string comm_backend;  // nccl | mpi: halo exchanges and all-to-alls; default nccl if built with NCCL=1
  bool overlap_scalars = false;  // scalars on their own GPU stream, at the same time as the pressure step
  bool stream_priority = true;   // GPU streams with priorities: all-to-alls (p_chunks) > main > scalars (overlap_scalars)
  int p_chunks = 1;              // > 1: pipelined pressure step (all-to-alls of chunks overlapped with z-FFTs, solves)
  bool fuse_y = true;  // FDCHAN: y-derivatives formed inside the kernels that use them (one thread per line)
  // scalars (as HiCHAN's &scalars and &buoyancy; per-scalar values are comma- or space-separated lists, entries
  // not given keep the default)
  int nscal = 0;
  double pr[NSMAX], scal_theta[NSMAX], sval_bot[NSMAX], sval_top[NSMAX], ssrc_const[NSMAX], ssrc_u[NSMAX], ri[NSMAX];
  std::string sbc_bot[NSMAX], sbc_top[NSMAX], sinit[NSMAX];
  std::string scal_form = "advective";  // advective u.grad(s) | divergence div(u s) | skew (average of both)
  double gravity[3] = {0, -1, 0};       // direction of gravity (normalised internally)
  Params() {
    for (int n = 0; n < NSMAX; ++n) {
      pr[n] = 1; scal_theta[n] = 0.5; sval_bot[n] = 1; sval_top[n] = -1; ssrc_const[n] = 0; ssrc_u[n] = 0; ri[n] = 0;
      sbc_bot[n] = "D"; sbc_top[n] = "D"; sinit[n] = "linear";
    }
  }
  // CPU only
  int nthreads = 0;

  void read(const std::string& file) {
    std::ifstream in(file);
    if (!in) fatal(("cannot open input file " + file).c_str());
    std::map<std::string, std::string> kv;
    std::string line;
    while (std::getline(in, line)) {
      for (char c : {'!', '#'}) {
        auto p = line.find(c);
        if (p != std::string::npos) line = line.substr(0, p);
      }
      auto e = line.find('=');
      if (e == std::string::npos) continue;
      auto trim = [](std::string s) {
        const char* ws = " \t\r\n'\"";
        s.erase(0, s.find_first_not_of(ws));
        s.erase(s.find_last_not_of(ws) + 1);
        return s;
      };
      kv[trim(line.substr(0, e))] = trim(line.substr(e + 1));
    }
    auto I = [&](const char* k, int& v) { if (kv.count(k)) { v = std::stoi(kv[k]); kv.erase(k); } };
    auto L = [&](const char* k, long& v) { if (kv.count(k)) { v = std::stol(kv[k]); kv.erase(k); } };
    auto D = [&](const char* k, double& v) { if (kv.count(k)) { v = std::stod(kv[k]); kv.erase(k); } };
    auto S = [&](const char* k, std::string& v) { if (kv.count(k)) { v = kv[k]; kv.erase(k); } };
    // lists: "a, b, c" or "a b c"; quotes around entries are removed
    auto items = [&](const char* k) {
      std::vector<std::string> out;
      if (!kv.count(k)) return out;
      std::string s = kv[k];
      for (char& ch : s)
        if (ch == ',') ch = ' ';
      std::istringstream is(s);
      std::string t;
      while (is >> t) {
        const char* q = "'\"";
        t.erase(0, t.find_first_not_of(q));
        t.erase(t.find_last_not_of(q) + 1);
        out.push_back(t);
      }
      kv.erase(k);
      return out;
    };
    auto DL = [&](const char* k, double* v, int nmax) {
      std::vector<std::string> it = items(k);
      if (int(it.size()) > nmax) fatal((std::string("too many values for ") + k).c_str());
      for (size_t m = 0; m < it.size(); ++m) v[m] = std::stod(it[m]);
    };
    auto SL = [&](const char* k, std::string* v) {
      std::vector<std::string> it = items(k);
      if (int(it.size()) > NSMAX) fatal((std::string("too many values for ") + k).c_str());
      for (size_t m = 0; m < it.size(); ++m) v[m] = it[m];
    };
    auto B = [&](const char* k, bool& v) {
      if (kv.count(k)) {
        const std::string s = kv[k];
        v = (s == "1" || s == "true" || s == ".true." || s == "yes");
        kv.erase(k);
      }
    };
    I("nx", nx); I("ny", ny); I("nz", nz); D("lx", lx); D("lz", lz); S("grid_type", grid_type);
    D("grid_alpha", grid_alpha); I("fd_order", fd_order); S("y_scheme", y_scheme); S("y_closure", y_closure); S("nl_form", nl_form); I("fd_order_z", fd_order_z); S("z_scheme", z_scheme); B("dealias", dealias);
    D("re", re); S("forcing", forcing); D("ubulk", ubulk); D("dpdx", dpdx);
    L("nstep", nstep); D("tmax", tmax); D("wall_time_max", wall_time_max); B("fixed_dt", fixed_dt); B("final_restart", final_restart);
    D("dt", dt); D("dt_max", dt_max); D("dt_growth", dt_growth); D("cfl", cfl); D("cfl_visc", cfl_visc); D("visc_theta", visc_theta); I("rk_stages", rk_stages);
    S("init_type", init_type); D("init_amp", init_amp); I("init_seed", init_seed); I("mode_kx", mode_kx);
    I("mode_kz", mode_kz); S("restart_file", restart_file); S("mode_file", mode_file); B("reset_time", reset_time);
    S("data_dir", data_dir); I("iout_log", iout_log); I("iout_stats", iout_stats);
    I("iout_save_stats", iout_save_stats); I("iout_restart", iout_restart); D("tstats_start", tstats_start); B("stats_restart", stats_restart);
    I("iout_samples", iout_samples); D("tout_samples", tout_samples); D("tsamples_start", tsamples_start);
    S("samples_dir", samples_dir);
    I("mode_log_kx", mode_log_kx); I("mode_log_kz", mode_log_kz); B("timing", timing); B("timing_sync", timing_sync); B("fuse_y", fuse_y); B("overlap_scalars", overlap_scalars); B("stream_priority", stream_priority); I("p_chunks", p_chunks); S("comm_backend", comm_backend); I("nthreads", nthreads);
    I("nscal", nscal);
    DL("pr", pr, NSMAX); DL("scal_theta", scal_theta, NSMAX); DL("sval_bot", sval_bot, NSMAX); DL("sval_top", sval_top, NSMAX);
    DL("ssrc_const", ssrc_const, NSMAX); DL("ssrc_u", ssrc_u, NSMAX); DL("ri", ri, NSMAX);
    SL("sbc_bot", sbc_bot); SL("sbc_top", sbc_top); SL("sinit", sinit); S("scal_form", scal_form);
    DL("gravity", gravity, 3);
    for (auto& p : kv) std::fprintf(stderr, "warning: unknown input item '%s'\n", p.first.c_str());
    if (nx % 2) fatal("nx must be even");
    if (fd_order % 2 || fd_order < 2 || fd_order > 8) fatal("fd_order must be 2, 4, 6 or 8");
    if (y_scheme != "compact" && y_scheme != "explicit") fatal("y_scheme must be compact or explicit");
    if (y_scheme == "compact" && fd_order != 4 && fd_order != 6 && fd_order != 8) fatal("compact y_scheme: fd_order must be 4, 6 or 8");
    if (nl_form != "rotational" && nl_form != "advective" && nl_form != "divergence" && nl_form != "skew")
      fatal("nl_form must be rotational, advective, divergence or skew");
    if (fd_order_z == 0) fd_order_z = fd_order;
    if (comm_backend != "" && comm_backend != "nccl" && comm_backend != "mpi") fatal("comm_backend must be nccl or mpi");
    if (p_chunks < 1) fatal("p_chunks must be >= 1");
    if (visc_theta < 0 || visc_theta > 1) fatal("0 <= visc_theta <= 1 required");
    if (fd_order_z % 2 || fd_order_z < 2 || fd_order_z > 8) fatal("fd_order_z must be 2, 4, 6 or 8");
    if (z_scheme != "explicit" && z_scheme != "compact") fatal("z_scheme must be explicit or compact");
    if (z_scheme == "compact" && fd_order_z < 4) fatal("compact z_scheme: fd_order_z must be 4, 6 or 8");
    if (nscal < 0 || nscal > NSMAX) fatal("nscal must be between 0 and 8");
    if (scal_form != "advective" && scal_form != "divergence" && scal_form != "skew")
      fatal("scal_form must be advective, divergence or skew");
    for (int n = 0; n < nscal; ++n) {
      if ((sbc_bot[n] != "D" && sbc_bot[n] != "N") || (sbc_top[n] != "D" && sbc_top[n] != "N"))
        fatal("sbc_bot, sbc_top must be D (Dirichlet) or N (Neumann)");
      if (scal_theta[n] < 0 || scal_theta[n] > 1) fatal("0 <= scal_theta <= 1 required");
      if (sinit[n] != "linear" && sinit[n] != "zero" && sinit[n] != "noise") fatal("sinit must be linear, zero or noise");
      if (pr[n] <= 0) fatal("pr must be > 0");
    }
    if (std::sqrt(gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]) == 0) fatal("gravity must not be zero");
    if (iout_samples < 0 || tout_samples < 0) fatal("iout_samples, tout_samples must be >= 0");
    if (samples_dir.empty()) samples_dir = data_dir + "/samples";
  }
  void print() const {
    std::printf("grid      nx = %d, ny = %d, nz = %d, lx = %.6g, lz = %.6g, %s (alpha = %g), order %d (y) %d (z), dealias %d\n",
                nx, ny, nz, lx, lz, grid_type.c_str(), grid_alpha, fd_order, fd_order_z, int(dealias));
    std::printf("physics   re = %g, forcing = %s, ubulk = %g, dpdx = %g\n", re, forcing.c_str(), ubulk, dpdx);
    std::printf("time      nstep = %ld, tmax = %g, fixed_dt = %d, dt = %g, cfl = %g, cfl_visc = %g, rk_stages = %d\n",
                nstep, tmax, int(fixed_dt), dt, cfl, cfl_visc, rk_stages);
    if (visc_theta > 0)
      std::printf("          viscous terms in x and y implicit (theta = %.2f, incremental pressure correction), in z explicit\n",
                  visc_theta);
    std::printf("init      %s, amp = %g\n", init_type.c_str(), init_amp);
    if ((init_type == "zero" || init_type == "zero_noise") && forcing == "cfr")
      std::printf("          note: no flow at t = 0, but forcing = cfr imposes U_b = %g from the first step on "
                  "(impulsive start; forcing = cpg with dpdx = 0 for a flow driven only by buoyancy)\n", ubulk);
    if (iout_samples > 0 || tout_samples > 0) {
      std::printf("samples   restart files restart_t<time>.bin in %s,", samples_dir.c_str());
      if (iout_samples > 0) std::printf(" every %d steps", iout_samples);
      if (tout_samples > 0) std::printf("%s every %g time units", iout_samples > 0 ? " and" : "", tout_samples);
      std::printf(", from t = %g\n", tsamples_start);
    }
    if (timing) std::printf("timing    on%s (timing_report.txt, timing_steps.dat)\n", timing_sync ? ", GPU-synchronised" : "");
    if (nscal > 0) {
      std::printf("scalars   %d, %s form; gravity (%g, %g, %g)\n", nscal, scal_form.c_str(), gravity[0], gravity[1], gravity[2]);
      for (int n = 0; n < nscal; ++n)
        std::printf("  scalar %d: Pr = %g, theta = %.2f, bottom %s = %g, top %s = %g, Q_c = %g, Q_u = %g, Ri = %g, init %s\n",
                    n + 1, pr[n], scal_theta[n], sbc_bot[n].c_str(), sval_bot[n], sbc_top[n].c_str(), sval_top[n],
                    ssrc_const[n], ssrc_u[n], ri[n], sinit[n].c_str());
    }
  }
};

}  // namespace fd

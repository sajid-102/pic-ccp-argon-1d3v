#ifndef NOMINMAX
#define NOMINMAX
#endif

// pic1d3v_ccp_gap1_cuda.cu
// CUDA port of the 1D3V electron/Ar+ PIC-MCC capacitive discharge (Gap 1: circuit + surface-emission feedback).
// Build (NVIDIA GPU, e.g. RTX laptop):  nvcc -O3 -std=c++17 -arch=native pic1d3v_ccp_gap1_cuda.cu -o pic_gpu
//   (older nvcc without -arch=native: use e.g. -arch=sm_86 for RTX 30xx, sm_89 for RTX 40xx, sm_75 for RTX 20xx/GTX 16xx)
// Run:  ./pic_gpu ncycles=2000 navg=200 nharm=3 theta_deg=0 delta_e=0.2 outdir=run_peaks
// Extra options: ncompact=16 (steps between dead-particle compaction), capfac=3 (particle array capacity / initial N), block=256
// CPU emulation of the kernels for debugging (no GPU needed):  g++ -O2 -std=c++17 -DEMU_CUDA -x c++ pic1d3v_ccp_gap1_cuda.cu -o pic_emu
//
// Design: particles are float4 {x,vx,vy,vz}; field/diagnostic arrays live in device memory; the whole time step
// (field solve, ion move, electron move+MCC, deposition, wall events) runs on the GPU. The host only launches kernels,
// compacts dead particles every `ncompact` steps and reads diagnostics once per cycle.
// Cross sections are coarse PLACEHOLDERS (replace with LXCat data).
#ifdef EMU_CUDA
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#define __global__
#define __device__
#define __host__
#define __constant__
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
struct Dim1 { unsigned x; };
static Dim1 blockIdx, threadIdx, blockDim, gridDim;
typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
template <class T> cudaError_t cudaMalloc(T** p, size_t n) { *p = (T*)std::malloc(n); return 0; }
static cudaError_t cudaFree(void* p) { std::free(p); return 0; }
static cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return 0; }
static cudaError_t cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return 0; }
static cudaError_t cudaMemsetAsync(void* d, int v, size_t n) { std::memset(d, v, n); return 0; }
template <class T> cudaError_t cudaMemcpyToSymbol(T& s, const void* src, size_t n) { std::memcpy((void*)&s, src, n); return 0; }
template <class T> cudaError_t cudaMemcpyFromSymbol(void* dst, const T& s, size_t n) { std::memcpy(dst, (const void*)&s, n); return 0; }
template <class T> cudaError_t cudaGetSymbolAddress(void** p, T& s) { *p = (void*)&s; return 0; }
static cudaError_t cudaDeviceSynchronize() { return 0; }
static cudaError_t cudaGetLastError() { return 0; }
static const char* cudaGetErrorString(cudaError_t) { return "emu"; }
static inline float atomicAdd(float* a, float v) { float o = *a; *a += v; return o; }
static inline unsigned atomicAdd(unsigned* a, unsigned v) { unsigned o = *a; *a += v; return o; }
static inline unsigned long long atomicAdd(unsigned long long* a, unsigned long long v) { auto o = *a; *a += v; return o; }
#define LAUNCH(k, g, b, ...) do { gridDim.x = (g); blockDim.x = (b); \
  for (unsigned bi_ = 0; bi_ < (unsigned)(g); bi_++) { blockIdx.x = bi_; \
    for (unsigned ti_ = 0; ti_ < (unsigned)(b); ti_++) { threadIdx.x = ti_; k(__VA_ARGS__); } } } while (0)
#else
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/remove.h>
#define LAUNCH(k, g, b, ...) k<<<(g), (b)>>>(__VA_ARGS__)
#endif

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <cerrno>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

// ---------------- constants ----------------
constexpr double Kde = 1.602176634e-19, Kdme = 9.1093837015e-31, Kdeps0 = 8.8541878128e-12;
constexpr double KdkB = 1.380649e-23, Kdamu = 1.66053906660e-27, KdM = 39.948 * Kdamu;
constexpr float QE = 1.602176634e-19f, ME = 9.1093837015e-31f, MI = (float)KdM;
constexpr float QM_E = -1.602176634e-19f / 9.1093837015e-31f, QM_I = 1.602176634e-19f / (float)KdM;
constexpr int NPH = 32, NEN = 200, NANG = 45, MAXN = 1025;
// tabulated cross sections on a log-spaced energy grid [XS_EMIN, XS_EMAX] eV, read from CSV at start-up
constexpr int XS_N = 4096;
constexpr double XS_EMIN = 1e-4, XS_EMAX = 1e4;
constexpr float XS_INVDL = (float)((XS_N - 1) / 18.420680743952367);  // (N-1)/ln(EMAX/EMIN)

struct DP {
  double dxd, Ld, Wd, Cb, Vcd;
  unsigned long long seed;
  float dx, invdx, L, dt, dti, Pnull_e, Pnull_i, numax_e, numax_i, ng, vth_n, vEs, R_e, delta_e, gamma_i, Eex, Eiz;
  int N, ksub;
};
struct DevState {
  unsigned long long births, ion_left, ion_right, e_inside, e_outside;
  unsigned long long qabs;               // net absorbed charge on powered electrode in units of e*W (two's complement)
  double phi0, phimid, vb_acc, phimid_acc, p0min, p0max;
  unsigned int n_el, n_io, nsnap_el, nsnap_io, limit_el, limit_io, overflow, tot_e, tot_i, win_e, emit_cnt, pad;
};
struct StepArgs { double Vrf; unsigned step; int pb, avg, cur, nxt; };

__constant__ DP c_P;
__device__ float d_xs_el[XS_N], d_xs_ex[XS_N], d_xs_iz[XS_N], d_xs_cx[XS_N], d_xs_is[XS_N];
__device__ DevState d_s;
__device__ float d_E[MAXN + 1], d_cnte[2][MAXN + 1], d_cnti[MAXN + 1];
__device__ double d_neavg[MAXN + 1], d_niavg[MAXN + 1], d_phiavg[MAXN + 1];
__device__ unsigned int d_hE[2 * NPH * NEN], d_hI[2 * NPH * NEN], d_hA[2 * NPH * NANG], d_fe[2 * NPH], d_fi[2 * NPH];

// ---------------- device RNG (counter based) ----------------
struct DRng {
  unsigned long long s;
  __device__ DRng(unsigned long long seed, unsigned long long a, unsigned long long b) {
    s = seed ^ (a * 0x9E3779B97F4A7C15ULL) ^ (b * 0xD1B54A32D192ED03ULL); next(); next();
  }
  __device__ unsigned long long next() {
    s += 0x9e3779b97f4a7c15ULL; unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31);
  }
  __device__ float uni() { return (float)((next() >> 40) + 0.5) * (1.0f / 16777216.0f); }
  __device__ float gauss() { float u1 = uni(), u2 = uni(); return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2); }
};
__device__ inline void rand_dir(DRng& r, float& a, float& b, float& c) {
  float ct = 2.f * r.uni() - 1.f, st = sqrtf(fmaxf(0.f, 1.f - ct * ct)), ph = 6.2831853f * r.uni();
  a = ct; b = st * cosf(ph); c = st * sinf(ph);
}

// ---------------- device cross sections ----------------
__device__ inline float xs_lookup(const float* t, float e) {
  if (!(e > (float)XS_EMIN)) return t[0];
  float q = logf(e * (float)(1.0 / XS_EMIN)) * XS_INVDL;
  if (q >= (float)(XS_N - 1)) return t[XS_N - 1];
  int j = (int)q; float f = q - (float)j;
  return t[j] * (1.f - f) + t[j + 1] * f;
}
__device__ inline float sig_el_d(float eps) { return xs_lookup(d_xs_el, eps); }
__device__ inline float sig_ex_d(float eps) { return eps <= c_P.Eex ? 0.f : xs_lookup(d_xs_ex, eps); }
__device__ inline float sig_iz_d(float eps) { return eps <= c_P.Eiz ? 0.f : xs_lookup(d_xs_iz, eps); }
// Phelps Ar+/Ar tables are tabulated versus centre-of-mass energy = 0.5 * (lab-equivalent energy Eeq)
__device__ inline float sig_cx_d(float Eeq) { return xs_lookup(d_xs_cx, 0.5f * Eeq); }   // backscatter (charge exchange)
__device__ inline float sig_is_d(float Eeq) { return xs_lookup(d_xs_is, 0.5f * Eeq); }   // isotropic scattering

// ---------------- deposit / gather ----------------
__device__ inline void dep(float* cnt, float x) {
  float sx = x * c_P.invdx; int j = (int)sx; if (j < 0) j = 0; if (j > c_P.N - 1) j = c_P.N - 1;
  float f = sx - (float)j; atomicAdd(&cnt[j], 1.f - f); atomicAdd(&cnt[j + 1], f);
}
__device__ inline float gatherE(float x) {
  float sx = x * c_P.invdx; int j = (int)sx; if (j < 0) j = 0; if (j > c_P.N - 1) j = c_P.N - 1;
  float f = sx - (float)j; return d_E[j] * (1.f - f) + d_E[j + 1] * f;
}
__device__ inline double rho_at(int j, int cur) {   // charge density at node j [C/m^3]
  double r = Kde * c_P.Wd * ((double)d_cnti[j] - (double)d_cnte[cur][j]) / c_P.dxd;
  return (j == 0 || j == c_P.N) ? 2.0 * r : r;
}

// ---------------- kernels ----------------
__global__ void k_init_dep(const float4* p, unsigned n, int sp) {
  float* cn = (sp == 0) ? d_cnte[0] : d_cnti;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dep(cn, p[i].x);
}

// Poisson (closed-form inverse of the Dirichlet 1D Laplacian) + blocking-capacitor coupling + E field.
// One thread per node; no shared memory/barriers. E at half cells follows Gauss's law (identical to central differences).
__global__ void k_field(StepArgs sa) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, N = c_P.N;
  if (i == 0) { d_s.nsnap_el = d_s.n_el < d_s.limit_el ? d_s.n_el : d_s.limit_el; d_s.nsnap_io = d_s.n_io < d_s.limit_io ? d_s.n_io : d_s.limit_io; }
  if (i > N) return;
  const double dx = c_P.dxd, L = c_P.Ld, Cb = c_P.Cb;
  double s1 = 0.0;
  for (int j = 1; j < N; j++) s1 += (double)(N - j) * rho_at(j, sa.cur);
  const double phip1 = dx * dx / Kdeps0 / N * s1;
  const double r0 = rho_at(0, sa.cur);
  const double Sp = -Kdeps0 * phip1 / dx - r0 * dx / 2.0;
  const double Qabs = (double)(long long)d_s.qabs * Kde * c_P.Wd;
  const double phi0 = (sa.Vrf + (Qabs - Sp) / Cb) / (1.0 + Kdeps0 / (L * Cb));
  const double Ehalf0 = phi0 / L - phip1 / dx;                    // E at x = dx/2
  double Ei;
  if (i == 0) Ei = Ehalf0 - r0 * dx / (2.0 * Kdeps0);
  else {
    double cum = 0.0; for (int j = 1; j < i; j++) cum += rho_at(j, sa.cur);
    const double Em = Ehalf0 + dx / Kdeps0 * cum;                  // E at i-1/2
    if (i == N) Ei = Em + rho_at(N, sa.cur) * dx / (2.0 * Kdeps0);
    else Ei = Em + 0.5 * dx / Kdeps0 * rho_at(i, sa.cur);          // average of i-1/2 and i+1/2
  }
  d_E[i] = (float)Ei;
  const int Nmid = N / 2;
  double phi_i = 0.0;
  if (sa.avg || i == Nmid) {
    double A = 0.0, B = 0.0;
    for (int j = 1; j < N; j++) { double rj = rho_at(j, sa.cur); if (j <= i) A += j * rj; else B += (double)(N - j) * rj; }
    phi_i = dx * dx / Kdeps0 / N * ((double)(N - i) * A + (double)i * B) + phi0 * (1.0 - i * dx / L);
    if (i == 0 || i == N) phi_i = (i == 0) ? phi0 : 0.0;
  }
  if (i == 0) { d_s.phi0 = phi0; d_s.vb_acc += phi0 - sa.Vrf; if (phi0 < d_s.p0min) d_s.p0min = phi0; if (phi0 > d_s.p0max) d_s.p0max = phi0; }
  if (i == Nmid) { d_s.phimid = phi_i; d_s.phimid_acc += phi_i; }
  if (sa.avg) {
    double fac = c_P.Wd / dx * ((i == 0 || i == N) ? 2.0 : 1.0);
    d_neavg[i] += fac * d_cnte[sa.cur][i]; d_niavg[i] += fac * d_cnti[i]; d_phiavg[i] += phi_i;
  }
}

__global__ void k_ions(float4* el, float4* io, StepArgs sa) {
  const unsigned n = d_s.nsnap_io;
  const float L = c_P.L, dti = c_P.dti;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float4 p = io[i]; if (p.x < 0.f) continue;
    DRng r(c_P.seed, sa.step, 2ull * i + 1ull);
    float x = p.x, vx = p.y, vy = p.z, vz = p.w;
    vx += QM_I * gatherE(x) * dti; x += vx * dti;
    if (x < 0.f || x > L) {
      int w = x < 0.f ? 0 : 1;
      atomicAdd(w == 0 ? &d_s.ion_left : &d_s.ion_right, 1ULL);
      float v2 = vx * vx + vy * vy + vz * vz;
      if (sa.avg) {
        int eb = (int)(0.5f * MI * v2 / QE); if (eb >= NEN) eb = NEN - 1;
        atomicAdd(&d_hI[(w * NPH + sa.pb) * NEN + eb], 1u);
        atomicAdd(&d_fi[w * NPH + sa.pb], 1u);
        if (w == 0) atomicAdd(&d_s.tot_i, 1u);
      }
      if (w == 0) atomicAdd(&d_s.qabs, 1ULL);
      if (r.uni() < c_P.gamma_i) {
        unsigned idx = atomicAdd(&d_s.n_el, 1u);
        if (idx < d_s.limit_el) {
          float xn = (w == 0) ? 1e-4f * c_P.dx : L - 1e-4f * c_P.dx;
          float vn = c_P.vEs * sqrtf(-2.f * logf(r.uni()));
          el[idx] = make_float4(xn, (w == 0 ? 1.f : -1.f) * vn, c_P.vEs * r.gauss(), c_P.vEs * r.gauss());
          dep(d_cnte[sa.nxt], xn);
        } else atomicAdd(&d_s.overflow, 1u);
        if (w == 0) atomicAdd(&d_s.qabs, 1ULL);
      }
      io[i] = make_float4(-1.f, 0.f, 0.f, 0.f); continue;
    }
    if (r.uni() < c_P.Pnull_i) {
      float nx = c_P.vth_n * r.gauss(), ny = c_P.vth_n * r.gauss(), nz = c_P.vth_n * r.gauss();
      float gx = vx - nx, gy = vy - ny, gz = vz - nz, g = sqrtf(gx * gx + gy * gy + gz * gz);
      float Eeq = 0.5f * MI * g * g / QE;
      float nu_cx = c_P.ng * sig_cx_d(Eeq) * g, nu_is = c_P.ng * sig_is_d(Eeq) * g, rr = r.uni() * c_P.numax_i;
      if (rr < nu_cx) { vx = nx; vy = ny; vz = nz; }
      else if (rr < nu_cx + nu_is) {
        float a, b, c; rand_dir(r, a, b, c);
        float cx = 0.5f * (vx + nx), cy = 0.5f * (vy + ny), cz = 0.5f * (vz + nz);
        vx = cx + 0.5f * g * a; vy = cy + 0.5f * g * b; vz = cz + 0.5f * g * c;
      }
    }
    io[i] = make_float4(x, vx, vy, vz); dep(d_cnti, x);
  }
}

__global__ void k_electrons(float4* el, float4* io, StepArgs sa) {
  const unsigned n = d_s.nsnap_el;
  const float L = c_P.L, dt = c_P.dt;
  const bool inwin = fabs(d_s.phimid - d_s.phi0) < c_P.Vcd;
  float* cn = d_cnte[sa.nxt];
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float4 p = el[i]; if (p.x < 0.f) continue;
    DRng r(c_P.seed, sa.step, 2ull * i);
    float x = p.x, vx = p.y, vy = p.z, vz = p.w;
    vx += QM_E * gatherE(x) * dt; x += vx * dt;
    if (x < 0.f || x > L) {
      int w = x < 0.f ? 0 : 1;
      if (w == 0) atomicAdd(inwin ? &d_s.e_inside : &d_s.e_outside, 1ULL);
      float v2 = vx * vx + vy * vy + vz * vz, v = sqrtf(v2);
      if (sa.avg) {
        int eb = (int)(0.5f * ME * v2 / QE); if (eb >= NEN) eb = NEN - 1;
        int ab = (int)(acosf(fminf(1.f, fabsf(vx) / v)) * (90.f / 3.14159265f)); if (ab >= NANG) ab = NANG - 1;
        atomicAdd(&d_hE[(w * NPH + sa.pb) * NEN + eb], 1u);
        atomicAdd(&d_hA[(w * NPH + sa.pb) * NANG + ab], 1u);
        atomicAdd(&d_fe[w * NPH + sa.pb], 1u);
        if (w == 0) { atomicAdd(&d_s.tot_e, 1u); if (inwin) atomicAdd(&d_s.win_e, 1u); }
      }
      float u = r.uni();
      if (u < c_P.R_e) { x = (w == 0) ? -x : 2.f * L - x; vx = -vx; }
      else if (u < c_P.R_e + c_P.delta_e) {
        float vn = c_P.vEs * sqrtf(-2.f * logf(r.uni()));
        vx = (w == 0 ? 1.f : -1.f) * vn; vy = c_P.vEs * r.gauss(); vz = c_P.vEs * r.gauss();
        x = (w == 0) ? 1e-4f * c_P.dx : L - 1e-4f * c_P.dx;
        if (w == 0 && sa.avg) atomicAdd(&d_s.emit_cnt, 1u);
      } else {
        if (w == 0) atomicAdd(&d_s.qabs, (unsigned long long)(-1LL));
        el[i] = make_float4(-1.f, 0.f, 0.f, 0.f); continue;
      }
    }
    if (r.uni() < c_P.Pnull_e) {
      float v2 = vx * vx + vy * vy + vz * vz, v = sqrtf(v2), eps = 0.5f * ME * v2 / QE;
      float nu_el = c_P.ng * sig_el_d(eps) * v, nu_ex = c_P.ng * sig_ex_d(eps) * v, nu_iz = c_P.ng * sig_iz_d(eps) * v;
      float rr = r.uni() * c_P.numax_e, a, b, c;
      if (rr < nu_el) {
        float ct = 2.f * r.uni() - 1.f, vn = v * sqrtf(fmaxf(0.f, 1.f - 2.f * ME / MI * (1.f - ct)));
        rand_dir(r, a, b, c); vx = vn * a; vy = vn * b; vz = vn * c;
      } else if (rr < nu_el + nu_ex) {
        float vn = sqrtf(2.f * (eps - c_P.Eex) * QE / ME);
        rand_dir(r, a, b, c); vx = vn * a; vy = vn * b; vz = vn * c;
      } else if (rr < nu_el + nu_ex + nu_iz) {
        float vn = sqrtf(2.f * 0.5f * (eps - c_P.Eiz) * QE / ME);
        rand_dir(r, a, b, c); vx = vn * a; vy = vn * b; vz = vn * c;
        rand_dir(r, a, b, c);
        unsigned ie = atomicAdd(&d_s.n_el, 1u);
        if (ie < d_s.limit_el) { el[ie] = make_float4(x, vn * a, vn * b, vn * c); dep(cn, x); } else atomicAdd(&d_s.overflow, 1u);
        unsigned ii = atomicAdd(&d_s.n_io, 1u);
        if (ii < d_s.limit_io) { io[ii] = make_float4(x, c_P.vth_n * r.gauss(), c_P.vth_n * r.gauss(), c_P.vth_n * r.gauss()); dep(d_cnti, x); atomicAdd(&d_s.births, 1ULL); } else atomicAdd(&d_s.overflow, 1u);
      }
    }
    el[i] = make_float4(x, vx, vy, vz); dep(cn, x);
  }
}

// ---------------- host side ----------------
struct Rng {
  uint64_t s[4];
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  explicit Rng(uint64_t seed) { for (int i = 0; i < 4; i++) { seed += 0x9e3779b97f4a7c15ULL; uint64_t z = seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; s[i] = z ^ (z >> 31); } }
  uint64_t next() { const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
  double uni() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
  double gauss() { double u1 = uni(), u2 = uni(); return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2); }
};
struct XSTables { std::vector<double> el, ex, iz, cx, is; double Eex = 0, Eiz = 0; };
static double xs_h(const std::vector<double>& t, double e) {
  if (!(e > XS_EMIN)) return t[0];
  double q = std::log(e / XS_EMIN) * (double)XS_INVDL;
  if (q >= XS_N - 1) return t[XS_N - 1];
  int j = (int)q; double f = q - j; return t[j] * (1 - f) + t[j + 1] * f;
}
static bool load_xs(const std::string& path, XSTables& X) {
  std::ifstream in(path);
  if (!in) { std::fprintf(stderr, "Cannot open cross-section file %s\n", path.c_str()); return false; }
  struct Pr { double thr = 0; std::vector<double> E, S; };
  std::map<std::string, Pr> P; std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#' || line.compare(0, 7, "process") == 0) continue;
    std::vector<std::string> f; size_t p0 = 0;
    for (;;) { size_t q = line.find(',', p0); f.push_back(line.substr(p0, q == std::string::npos ? q : q - p0)); if (q == std::string::npos) break; p0 = q + 1; }
    if (f.size() < 4) continue;
    Pr& pr = P[f[0]]; pr.thr = std::atof(f[1].c_str()); pr.E.push_back(std::atof(f[2].c_str())); pr.S.push_back(std::atof(f[3].c_str()));
  }
  const char* need[5] = {"e_effective_mt", "e_excitation", "e_ionization", "ion_backscat", "ion_isotropic"};
  for (const char* k : need) if (!P.count(k) || P[k].E.size() < 2) { std::fprintf(stderr, "Cross-section file lacks process %s\n", k); return false; }
  for (auto& kv2 : P) for (size_t i = 1; i < kv2.second.E.size(); i++) if (!(kv2.second.E[i] > kv2.second.E[i - 1])) { std::fprintf(stderr, "Energies not increasing in %s\n", kv2.first.c_str()); return false; }
  auto interp = [&](const Pr& pr, double e) -> double {   // linear in E (LXCat convention), end values held constant
    if (e <= pr.E.front()) return pr.S.front();
    if (e >= pr.E.back()) return pr.S.back();
    size_t j = std::upper_bound(pr.E.begin(), pr.E.end(), e) - pr.E.begin() - 1;
    double f = (e - pr.E[j]) / (pr.E[j + 1] - pr.E[j]); return pr.S[j] * (1 - f) + pr.S[j + 1] * f; };
  X.Eex = P["e_excitation"].thr; X.Eiz = P["e_ionization"].thr;
  X.el.assign(XS_N, 0); X.ex = X.iz = X.cx = X.is = X.el;
  for (int i = 0; i < XS_N; i++) {
    double e = XS_EMIN * std::exp(i * std::log(XS_EMAX / XS_EMIN) / (XS_N - 1));
    double ex = e > X.Eex ? interp(P["e_excitation"], e) : 0.0, iz = e > X.Eiz ? interp(P["e_ionization"], e) : 0.0;
    X.ex[i] = ex; X.iz[i] = iz;
    X.el[i] = std::max(interp(P["e_effective_mt"], e) - ex - iz, 0.0);   // elastic momentum transfer = effective - inelastic
    X.cx[i] = interp(P["ion_backscat"], e); X.is[i] = interp(P["ion_isotropic"], e);
  }
  return true;
}

struct Dead { __host__ __device__ bool operator()(const float4& p) const { return p.x < 0.f; } };
static unsigned compact(float4* d, unsigned n) {
#ifdef EMU_CUDA
  return (unsigned)(std::remove_if(d, d + n, [](const float4& p) { return p.x < 0.f; }) - d);
#else
  thrust::device_ptr<float4> b = thrust::device_pointer_cast(d);
  return (unsigned)(thrust::remove_if(b, b + n, Dead()) - b);
#endif
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> kv;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto q = a.find('='); if (q != std::string::npos) kv[a.substr(0, q)] = a.substr(q + 1); }
  auto gd = [&](const char* k, double d) { return kv.count(k) ? std::atof(kv[k].c_str()) : d; };
  auto gi = [&](const char* k, int d) { return kv.count(k) ? std::atoi(kv[k].c_str()) : d; };
  const double freq = gd("freq", 13.56e6), Vpp = gd("Vpp", 400.0), L = gd("L", 0.025), p_Pa = gd("p_Pa", 10.0), Tg = gd("Tg", 300.0);
  const double n0 = gd("n0", 5e15), Te0 = gd("Te0", 3.0), Ti0 = gd("Ti0", 0.05), Cb = gd("Cb", 1e-7);
  const double gamma_i = gd("gamma_i", 0.0), delta_e = gd("delta_e", 0.0), R_e = gd("R_e", 0.0), Es = gd("Es", 2.0);
  const double theta_deg = gd("theta_deg", 0.0), Vcollapse = gd("Vcollapse", 10.0);
  const int N = gi("Ncell", 400), ppc = gi("ppc", 100), spc = gi("spc", 2400), ksub = gi("ksub", 20), ncycles = gi("ncycles", 100);
  const int navg = gi("navg", 20), nharm = gi("nharm", 1), ncompact = gi("ncompact", 16), BLK = gi("block", 256);
  const double capfac = gd("capfac", 3.0);
  const uint64_t seed = kv.count("seed") ? std::strtoull(kv["seed"].c_str(), 0, 10) : 12345ULL;
  const std::string outdir = kv.count("outdir") ? kv["outdir"] : "run_gpu";
  if (N + 1 > MAXN) { std::fprintf(stderr, "Ncell too large (max %d)\n", MAXN - 1); return 1; }
  if (N < 2 || ppc < 1 || ksub < 1 || spc < 1 || spc % ksub ||
      navg < 1 || navg > ncycles || nharm < 1 || ncompact < 1 ||
      BLK < 1 || BLK > 1024 || capfac < 1.0) {
    std::fprintf(stderr, "Invalid simulation parameters\n"); return 1;
  }
#ifdef _WIN32
  const int dir_status = _mkdir(outdir.c_str());
#else
  const int dir_status = mkdir(outdir.c_str(), 0755);
#endif
  if (dir_status != 0 && errno != EEXIST) {
    std::perror(outdir.c_str()); return 1;
  }

#ifndef EMU_CUDA
  { cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); std::printf("GPU: %s, %d SMs, %.1f GB\n", pr.name, pr.multiProcessorCount, pr.totalGlobalMem / 1e9); }
#endif
  const double dx = L / N, T = 1.0 / freq, dt = T / spc, dti = dt * ksub, ng = p_Pa / (KdkB * Tg);
  const double W = n0 * L / ((double)ppc * N);
  std::vector<double> ak(nharm);
  for (int k = 0; k < nharm; k++) ak[k] = double(nharm - k) / nharm;
  const double th = theta_deg * M_PI / 180.0;
  auto vraw = [&](double t) { double v = 0; for (int k = 0; k < nharm; k++) v += ak[k] * std::cos(2 * M_PI * (k + 1) * freq * t + th); return v; };
  double vmin = 1e30, vmax = -1e30;
  for (int i = 0; i < 8192; i++) { double v = vraw(T * i / 8192.0); vmin = std::min(vmin, v); vmax = std::max(vmax, v); }
  const double vscale = Vpp / (vmax - vmin);

  XSTables X;
  const std::string xsfile = kv.count("xsfile") ? kv["xsfile"] : "ar_xs_phelps.csv";
  if (!load_xs(xsfile, X)) return 1;
  std::printf("cross sections: %s  Eex=%.2f eV  Eiz=%.2f eV\n", xsfile.c_str(), X.Eex, X.Eiz);
  double numax_e = 0, numax_i = 0;
  for (double eps = 1e-3; eps < 2000; eps *= 1.005) {
    numax_e = std::max(numax_e, ng * (xs_h(X.el, eps) + (eps > X.Eex ? xs_h(X.ex, eps) : 0.0) + (eps > X.Eiz ? xs_h(X.iz, eps) : 0.0)) * std::sqrt(2 * eps * Kde / Kdme));
    numax_i = std::max(numax_i, ng * (xs_h(X.cx, 0.5 * eps) + xs_h(X.is, 0.5 * eps)) * std::sqrt(2 * eps * Kde / KdM));
  }
  DP hp;
  hp.dxd = dx; hp.Ld = L; hp.Wd = W; hp.Cb = Cb; hp.Vcd = Vcollapse; hp.seed = seed;
  hp.dx = (float)dx; hp.invdx = (float)(1.0 / dx); hp.L = (float)L; hp.dt = (float)dt; hp.dti = (float)dti;
  hp.Pnull_e = (float)(1 - std::exp(-numax_e * dt)); hp.Pnull_i = (float)(1 - std::exp(-numax_i * dti));
  hp.numax_e = (float)numax_e; hp.numax_i = (float)numax_i; hp.ng = (float)ng; hp.vth_n = (float)std::sqrt(KdkB * Tg / KdM);
  hp.vEs = (float)std::sqrt(Es * Kde / Kdme); hp.R_e = (float)R_e; hp.delta_e = (float)delta_e; hp.gamma_i = (float)gamma_i; hp.Eex = (float)X.Eex; hp.Eiz = (float)X.Eiz;
  hp.N = N; hp.ksub = ksub;
  CK(cudaMemcpyToSymbol(c_P, &hp, sizeof(DP)));
  {
    std::vector<float> tf(XS_N); const size_t nb = XS_N * sizeof(float);
    for (int i = 0; i < XS_N; i++) tf[i] = (float)X.el[i]; CK(cudaMemcpyToSymbol(d_xs_el, tf.data(), nb));
    for (int i = 0; i < XS_N; i++) tf[i] = (float)X.ex[i]; CK(cudaMemcpyToSymbol(d_xs_ex, tf.data(), nb));
    for (int i = 0; i < XS_N; i++) tf[i] = (float)X.iz[i]; CK(cudaMemcpyToSymbol(d_xs_iz, tf.data(), nb));
    for (int i = 0; i < XS_N; i++) tf[i] = (float)X.cx[i]; CK(cudaMemcpyToSymbol(d_xs_cx, tf.data(), nb));
    for (int i = 0; i < XS_N; i++) tf[i] = (float)X.is[i]; CK(cudaMemcpyToSymbol(d_xs_is, tf.data(), nb));
  }
  const double wpe = std::sqrt(n0 * Kde * Kde / (Kdeps0 * Kdme)), lD = std::sqrt(Kdeps0 * Te0 * Kde / (n0 * Kde * Kde));
  std::printf("dx=%.3e lambdaD=%.3e (dx/lD=%.2f) dt=%.3e wpe*dt=%.3f W=%.3e ng=%.3e numax_e=%.3e Pnull_e=%.3e\n", dx, lD, dx / lD, dt, wpe * dt, W, ng, numax_e, (double)hp.Pnull_e);

  const unsigned Np0 = (unsigned)ppc * N, cap = (unsigned)(capfac * Np0);
  std::vector<float4> hel(Np0), hio(Np0);
  Rng rng(seed);
  const double ve0 = std::sqrt(Te0 * Kde / Kdme), vi0 = std::sqrt(Ti0 * Kde / KdM);
  for (unsigned i = 0; i < Np0; i++) {
    hel[i] = make_float4((float)(L * rng.uni()), (float)(ve0 * rng.gauss()), (float)(ve0 * rng.gauss()), (float)(ve0 * rng.gauss()));
    hio[i] = make_float4((float)(L * rng.uni()), (float)(vi0 * rng.gauss()), (float)(vi0 * rng.gauss()), (float)(vi0 * rng.gauss()));
  }
  float4 *d_el, *d_io;
  CK(cudaMalloc(&d_el, cap * sizeof(float4))); CK(cudaMalloc(&d_io, cap * sizeof(float4)));
  CK(cudaMemcpy(d_el, hel.data(), Np0 * sizeof(float4), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_io, hio.data(), Np0 * sizeof(float4), cudaMemcpyHostToDevice));

  DevState hs; std::memset(&hs, 0, sizeof hs);
  hs.n_el = hs.n_io = Np0; hs.limit_el = hs.limit_io = cap; hs.p0min = 1e30; hs.p0max = -1e30;
  CK(cudaMemcpyToSymbol(d_s, &hs, sizeof hs));
  float *p_cnte, *p_cnti;
  CK(cudaGetSymbolAddress((void**)&p_cnte, d_cnte)); CK(cudaGetSymbolAddress((void**)&p_cnti, d_cnti));
  CK(cudaMemset(p_cnte, 0, 2 * (MAXN + 1) * sizeof(float))); CK(cudaMemset(p_cnti, 0, (MAXN + 1) * sizeof(float)));
  auto grid_for = [&](unsigned n) { unsigned g = (n + BLK - 1) / BLK; return (int)std::max(1u, std::min(g, 65535u)); };
  StepArgs z{}; z.cur = 0; z.nxt = 0;
  LAUNCH(k_init_dep, grid_for(Np0), BLK, d_el, Np0, 0);
  LAUNCH(k_init_dep, grid_for(Np0), BLK, d_io, Np0, 1);
  CK(cudaDeviceSynchronize());

  const int Nmid = N / 2;
  const int fgrid = (N + 1 + 127) / 128;
  unsigned nel = Np0, nio = Np0;
  long navg_steps = 0; unsigned long long gstep = 0;
  std::ofstream ts(outdir + "/timeseries.csv"); ts << "cycle,Ne,Ni,Vdc_bias,phi0_min,phi0_max,ne_mid,phi_mid_avg\n";
  std::ofstream balance(outdir + "/balance.csv");
  if (!balance) { std::fprintf(stderr, "Cannot open balance.csv\n"); return 1; }
  balance.precision(16);
  balance << "cycle,Ni_start,Ni_end,ionization_births,ion_loss_powered,ion_loss_grounded,e_impact_inside,e_impact_outside,delta_qabs_eW,delta_qabs_C_m2,ion_balance_residual\n";
  auto t0 = std::chrono::steady_clock::now();
  auto compact_all = [&]() {
    CK(cudaDeviceSynchronize());
    DevState h; CK(cudaMemcpyFromSymbol(&h, d_s, sizeof h));
    if (h.overflow) {
      std::fprintf(stderr, "Particle capacity exceeded; discard this run and increase capfac.\n");
      std::exit(EXIT_FAILURE);
    }
    unsigned a = std::min(h.n_el, h.limit_el), b = std::min(h.n_io, h.limit_io);
    nel = compact(d_el, a); nio = compact(d_io, b);
    h.n_el = nel; h.n_io = nio; CK(cudaMemcpyToSymbol(d_s, &h, sizeof h));
    if (h.overflow) { std::fprintf(stderr, "WARNING: particle array overflow (%u dropped); raise capfac\n", h.overflow); }
  };

  for (int cyc = 0; cyc < ncycles; cyc++) {
    const int avg = (cyc >= ncycles - navg) ? 1 : 0;
    const unsigned ni_start = nio;
    unsigned long long q_start;
    { DevState h; CK(cudaMemcpyFromSymbol(&h, d_s, sizeof h));
      q_start = h.qabs;
      h.births = h.ion_left = h.ion_right = h.e_inside = h.e_outside = 0;
      h.vb_acc = 0; h.phimid_acc = 0; h.p0min = 1e30; h.p0max = -1e30; CK(cudaMemcpyToSymbol(d_s, &h, sizeof h)); }
    for (int st = 0; st < spc; st++) {
      const double t = ((double)cyc * spc + st) * dt;
      StepArgs sa; sa.Vrf = vscale * vraw(t); sa.step = (unsigned)gstep; sa.avg = avg;
      sa.pb = std::min(NPH - 1, (int)(std::fmod(t * freq, 1.0) * NPH));
      sa.cur = (int)(gstep & 1ULL); sa.nxt = sa.cur ^ 1;
      CK(cudaMemsetAsync(p_cnte + sa.nxt * (MAXN + 1), 0, (MAXN + 1) * sizeof(float)));
      LAUNCH(k_field, fgrid, 128, sa);
      const bool ion_step = (st % ksub == 0);
      const int gg = grid_for((unsigned)(std::max(nel, nio) * 1.3) + 1024);
      if (ion_step) {
        CK(cudaMemsetAsync(p_cnti, 0, (MAXN + 1) * sizeof(float)));
        LAUNCH(k_ions, gg, BLK, d_el, d_io, sa);
      }
      LAUNCH(k_electrons, gg, BLK, d_el, d_io, sa);
      if (avg) navg_steps++;
      gstep++;
      if (gstep % ncompact == 0) compact_all();
    }
    compact_all();
    DevState h; CK(cudaMemcpyFromSymbol(&h, d_s, sizeof h));
    const unsigned long long dq_bits = h.qabs - q_start;
    const long long dq = dq_bits <= 0x7fffffffffffffffULL
        ? static_cast<long long>(dq_bits)
        : -1LL - static_cast<long long>(~dq_bits);
    const long long residual = static_cast<long long>(nio) - ni_start
        - static_cast<long long>(h.births)
        + static_cast<long long>(h.ion_left) + static_cast<long long>(h.ion_right);
    balance << cyc << ',' << ni_start << ',' << nio << ',' << h.births << ','
            << h.ion_left << ',' << h.ion_right << ',' << h.e_inside << ','
            << h.e_outside << ',' << dq << ',' << dq * Kde * W << ',' << residual << '\n';
    balance.flush();
    if (residual != 0) {
      std::fprintf(stderr, "Ion balance failed at cycle %d; see balance.csv\n", cyc);
      return 1;
    }
    float cne[2][MAXN + 1]; CK(cudaMemcpyFromSymbol(cne, d_cnte, sizeof cne));
    const double ne_mid = W * cne[(int)(gstep & 1ULL)][Nmid] / dx;
    ts << cyc << "," << nel << "," << nio << "," << h.vb_acc / spc << "," << h.p0min << "," << h.p0max << "," << ne_mid << "," << h.phimid_acc / spc << "\n";
    if (cyc % 10 == 0 || cyc == ncycles - 1) {
      double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("cyc %5d Ne=%u Ni=%u Vdc=%8.2f V  phi0=[%7.1f,%7.1f]  n_mid=%.3e  wall=%.1fs\n", cyc, nel, nio, h.vb_acc / spc, h.p0min, h.p0max, ne_mid, el_s);
      std::fflush(stdout); ts.flush();
    }
    if (nel < 100 || nel >= cap - 10) { std::printf("particle count out of range, abort\n"); break; }
  }

  DevState h; CK(cudaMemcpyFromSymbol(&h, d_s, sizeof h));
  static double ne_a[MAXN + 1], ni_a[MAXN + 1], ph_a[MAXN + 1];
  CK(cudaMemcpyFromSymbol(ne_a, d_neavg, sizeof ne_a)); CK(cudaMemcpyFromSymbol(ni_a, d_niavg, sizeof ni_a)); CK(cudaMemcpyFromSymbol(ph_a, d_phiavg, sizeof ph_a));
  const double ns = (double)std::max(1L, navg_steps);
  std::ofstream pf(outdir + "/profiles.csv"); pf << "x,ne,ni,phi\n";
  for (int j = 0; j <= N; j++) pf << j * dx << "," << ne_a[j] / ns << "," << ni_a[j] / ns << "," << ph_a[j] / ns << "\n";
  static unsigned hE[2 * NPH * NEN], hI[2 * NPH * NEN], hA[2 * NPH * NANG], fe[2 * NPH], fi[2 * NPH];
  CK(cudaMemcpyFromSymbol(hE, d_hE, sizeof hE)); CK(cudaMemcpyFromSymbol(hI, d_hI, sizeof hI)); CK(cudaMemcpyFromSymbol(hA, d_hA, sizeof hA));
  CK(cudaMemcpyFromSymbol(fe, d_fe, sizeof fe)); CK(cudaMemcpyFromSymbol(fi, d_fi, sizeof fi));
  const char* wn[2] = {"powered", "grounded"};
  for (int w = 0; w < 2; w++) {
    std::ofstream a(outdir + "/hist_" + wn[w] + ".csv"); a << "type,phase_bin,bin,count\n";
    for (int p = 0; p < NPH; p++) for (int b = 0; b < NEN; b++) { a << "Ee," << p << "," << b << "," << hE[(w * NPH + p) * NEN + b] << "\n"; a << "Ei," << p << "," << b << "," << hI[(w * NPH + p) * NEN + b] << "\n"; }
    for (int p = 0; p < NPH; p++) for (int b = 0; b < NANG; b++) a << "Ae," << p << "," << 2 * b << "," << hA[(w * NPH + p) * NANG + b] << "\n";
    for (int p = 0; p < NPH; p++) a << "Fe," << p << ",0," << fe[w * NPH + p] << "\n" << "Fi," << p << ",0," << fi[w * NPH + p] << "\n";
  }
  const double RQ = h.tot_i ? (double)h.win_e / h.tot_i : 0.0, ratio = h.tot_i ? (double)h.tot_e / h.tot_i : 0.0;
  std::ofstream sm(outdir + "/summary.txt");
  sm << "W=" << W << "\ndt=" << dt << "\nnavg_cycles=" << navg << "\nNPH=" << NPH << "\nVscale=" << vscale
     << "\npowered_e_fluence_total=" << h.tot_e << "\npowered_e_fluence_in_window=" << h.win_e << "\npowered_i_fluence_total=" << h.tot_i
     << "\nR_Q_window=" << RQ << "\nVcollapse=" << Vcollapse << "\nsecondary_emitted_powered=" << h.emit_cnt << "\n";
  std::printf("R_Q(window)=%.4f  e_total/i_total(powered)=%.4f\n", RQ, ratio);
  CK(cudaFree(d_el)); CK(cudaFree(d_io));
  return 0;
}

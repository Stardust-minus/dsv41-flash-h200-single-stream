// H200 L2 partition microbenchmark (12-16). Run on one idle GPU via CUDA_VISIBLE_DEVICES.
// Test D: per-SM latency after SM0 warms a 4 MB buffer (pass1), and again (pass2) -> near/far groups, duplication.
// Test A: single-SM pointer-chase latency vs footprint.
// Test B: all-SM bandwidth, private chunk per SM (persistent, one block per SM).
// Test C: all-SM bandwidth, every SM reads the whole shared buffer.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__device__ __forceinline__ unsigned get_smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned get_nsmid() { unsigned r; asm volatile("mov.u32 %0, %%nsmid;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }
__device__ __forceinline__ unsigned ldcg(const unsigned* p) { unsigned v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ float4 ldcg4(const float4* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory"); return v; }

struct ChaseOut { unsigned long long ns, cyc; unsigned sink; int found; };

__global__ void k_nsmid(unsigned* out) { if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = get_nsmid(); }

// Only one thread on SM `target` runs the chase.
__global__ void k_chase(const unsigned* buf, unsigned start, long long steps, unsigned target, ChaseOut* o) {
  if (threadIdx.x != 0 || get_smid() != target) return;
  if (atomicCAS(&o->found, 0, 1) != 0) return;
  unsigned cur = start;
  unsigned long long g0 = gtimer(); long long c0 = clock64();
  for (long long i = 0; i < steps; i++) cur = ldcg(buf + cur);
  long long c1 = clock64(); unsigned long long g1 = gtimer();
  o->ns = g1 - g0; o->cyc = (unsigned long long)(c1 - c0); o->sink = cur;
}

// Evict L2 by streaming a big buffer through it.
__global__ void k_flush(const float4* p, size_t n4, float* sink) {
  float acc = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    float4 v = ldcg4(p + i); acc += v.x;
  }
  if (acc == 1234.5f) sink[0] = acc;
}

// Persistent: one block per SM, block b reads its own chunk `reps` times.
__global__ void k_bw_private(const float4* buf, size_t n4_per_block, int reps, float* sink) {
  const float4* p = buf + (size_t)blockIdx.x * n4_per_block;
  float acc = 0.f;
  for (int r = 0; r < reps; r++) {
    size_t i = threadIdx.x;
    for (; i + 3 * blockDim.x < n4_per_block; i += 4 * blockDim.x) {
      float4 a = ldcg4(p + i), b = ldcg4(p + i + blockDim.x), c = ldcg4(p + i + 2 * blockDim.x), d = ldcg4(p + i + 3 * blockDim.x);
      acc += a.x + b.y + c.z + d.w;
    }
    for (; i < n4_per_block; i += blockDim.x) { float4 a = ldcg4(p + i); acc += a.x; }
  }
  if (acc == 1234.5f) sink[0] = acc;
}

// Persistent: one block per SM, every block reads the whole buffer (rotated start) `reps` times.
__global__ void k_bw_shared(const float4* buf, size_t n4, int reps, float* sink) {
  size_t off = ((size_t)blockIdx.x * (n4 / gridDim.x)) / blockDim.x * blockDim.x;
  float acc = 0.f;
  for (int r = 0; r < reps; r++) {
    for (size_t i = threadIdx.x; i < n4; i += 4 * blockDim.x) {
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        size_t k = i + u * blockDim.x;
        if (k < n4) { size_t j = k + off; if (j >= n4) j -= n4; float4 a = ldcg4(buf + j); acc += a.x; }
      }
    }
  }
  if (acc == 1234.5f) sink[0] = acc;
}

static unsigned* g_chase = nullptr;
static float4* g_flushbuf = nullptr; static size_t g_flush_n4 = 0;
static float* g_sink = nullptr;
static ChaseOut* g_o = nullptr;
static int g_nsm = 0;

// Build a random cyclic permutation over 128-byte lines (Sattolo), stored as uint32 indices.
static unsigned build_chase(size_t bytes, size_t* nlines_out) {
  size_t nl = bytes / 128; std::vector<unsigned> ord(nl);
  for (size_t i = 0; i < nl; i++) ord[i] = (unsigned)i;
  std::mt19937_64 rng(12345);
  for (size_t i = nl - 1; i > 0; i--) { std::uniform_int_distribution<size_t> d(0, i - 1); std::swap(ord[i], ord[d(rng)]); }
  std::vector<unsigned> h(bytes / 4, 0);
  for (size_t i = 0; i < nl; i++) h[(size_t)i * 32] = ord[i] * 32;  // next pointer in uint32 units
  CK(cudaMemcpy(g_chase, h.data(), bytes, cudaMemcpyHostToDevice));
  *nlines_out = nl; return 0;
}

static void flush() { k_flush<<<g_nsm * 4, 1024>>>(g_flushbuf, g_flush_n4, g_sink); CK(cudaDeviceSynchronize()); }

// Returns ns per load, or -1 if the target SM was not found.
static double chase_on(unsigned sm, long long steps, double* cyc_per_load) {
  for (int mult = 4; mult <= 64; mult *= 4) {
    CK(cudaMemset(g_o, 0, sizeof(ChaseOut)));
    k_chase<<<g_nsm * mult, 32>>>(g_chase, 0, steps, sm, g_o);
    CK(cudaDeviceSynchronize());
    ChaseOut o; CK(cudaMemcpy(&o, g_o, sizeof(o), cudaMemcpyDeviceToHost));
    if (o.found) { if (cyc_per_load) *cyc_per_load = (double)o.cyc / steps; return (double)o.ns / steps; }
  }
  return -1;
}

int main() {
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  g_nsm = prop.multiProcessorCount;
  int clk_khz = 0; CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
  printf("device %s  SMs %d  L2 %d bytes  persistingL2Max %d  clock %d MHz\n",
         prop.name, g_nsm, prop.l2CacheSize, prop.persistingL2CacheMaxSize, clk_khz / 1000);
  unsigned* d_ns; CK(cudaMalloc(&d_ns, 4)); k_nsmid<<<1, 32>>>(d_ns); unsigned nsmid; CK(cudaMemcpy(&nsmid, d_ns, 4, cudaMemcpyDeviceToHost));
  printf("%%nsmid = %u\n", nsmid);

  const size_t MAXCHASE = 128ull << 20;
  CK(cudaMalloc(&g_chase, MAXCHASE));
  g_flush_n4 = (512ull << 20) / 16; CK(cudaMalloc(&g_flushbuf, g_flush_n4 * 16)); CK(cudaMemset(g_flushbuf, 0, g_flush_n4 * 16));
  CK(cudaMalloc(&g_sink, 16)); CK(cudaMalloc(&g_o, sizeof(ChaseOut)));

  // ---------- Test D ----------
  {
    size_t nl; build_chase(4ull << 20, &nl);
    printf("\n[D] 4 MB buffer: flush -> SM0 warms (1 pass) -> SM b pass1 -> SM b pass2   (ns/load)\n");
    // cold reference
    flush(); double cold = chase_on(0, nl, nullptr);
    flush(); chase_on(0, nl, nullptr); double self1 = chase_on(0, nl, nullptr);
    printf("[D] SM0 cold (HBM) %.1f ns, SM0 after own warm %.1f ns\n", cold, self1);
    printf("[D] sm pass1 pass2\n");
    for (unsigned b = 0; b < nsmid; b++) {
      flush();
      if (chase_on(0, nl, nullptr) < 0) { printf("SM0 not found\n"); return 1; }
      double p1 = chase_on(b, nl, nullptr);
      if (p1 < 0) { printf("[D] %u absent\n", b); continue; }
      double p2 = chase_on(b, nl, nullptr);
      printf("[D] %u %.1f %.1f\n", b, p1, p2);
    }
  }

  // ---------- Test A ----------
  {
    printf("\n[A] single SM (SM0) pointer chase, 128B random stride, after one warm pass\n[A] MB ns/load cyc/load\n");
    int mbs[] = {2, 4, 8, 12, 16, 20, 22, 24, 26, 28, 32, 36, 40, 44, 48, 56, 64, 96, 128};
    for (int mb : mbs) {
      size_t nl; build_chase((size_t)mb << 20, &nl);
      flush(); chase_on(0, nl, nullptr);
      long long steps = std::min<long long>(nl, 1 << 18);
      double cyc; double ns = chase_on(0, steps, &cyc);
      printf("[A] %d %.1f %.0f\n", mb, ns, cyc);
    }
  }

  // ---------- Test B / C ----------
  {
    const size_t MAXBW = 256ull << 20; float4* buf; CK(cudaMalloc(&buf, MAXBW)); CK(cudaMemset(buf, 0, MAXBW));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    // 128 KB dynamic smem per block forces exactly one persistent block per SM.
    const int SMEM = 128 * 1024;
    CK(cudaFuncSetAttribute(k_bw_private, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    CK(cudaFuncSetAttribute(k_bw_shared, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    printf("\n[B] private chunk per SM (each SM re-reads only its own slice), TB/s\n[B] MB TB/s\n");
    int mbB[] = {8, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 96, 192};
    for (int mb : mbB) {
      size_t n4pb = ((size_t)mb << 20) / 16 / g_nsm; size_t bytes = n4pb * 16 * g_nsm;
      int reps = (int)std::max<size_t>(4, (24ull << 30) / bytes);
      k_bw_private<<<g_nsm, 1024, SMEM>>>(buf, n4pb, 2, g_sink); CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0)); k_bw_private<<<g_nsm, 1024, SMEM>>>(buf, n4pb, reps, g_sink); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      printf("[B] %d %.2f\n", mb, (double)bytes * reps / (ms * 1e-3) / 1e12);
    }
    printf("\n[C] shared buffer (every SM reads the whole buffer), aggregate TB/s\n[C] MB TB/s\n");
    int mbC[] = {4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64};
    for (int mb : mbC) {
      size_t n4 = ((size_t)mb << 20) / 16; size_t bytes = n4 * 16 * (size_t)g_nsm;
      int reps = (int)std::max<size_t>(2, (24ull << 30) / bytes);
      k_bw_shared<<<g_nsm, 1024, SMEM>>>(buf, n4, 1, g_sink); CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0)); k_bw_shared<<<g_nsm, 1024, SMEM>>>(buf, n4, reps, g_sink); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      printf("[C] %d %.2f\n", mb, (double)bytes * reps / (ms * 1e-3) / 1e12);
    }
  }
  printf("\ndone\n");
  return 0;
}

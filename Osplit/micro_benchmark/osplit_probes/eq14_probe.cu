// Inputs for the paper's decode model (eq. 14) on this A100, measured on one GPU:
//   1. dependent-load latency (pointer chase, 1 thread): DRAM (cold, 512 MB ring) and L2 (2 MB ring, warm)
//   2. read bandwidth of ONE block vs number of concurrent blocks (128 threads, cp.async 16 B x 36 per thread =
//      73.7 KB per round then wait: one KV tile of the MLA decode kernel with block_N=64, stages=1)
// Times use %globaltimer (ns) and clock64 (SM cycles), so the result is valid at whatever SM clock runs.
//   nvcc -O3 -arch=sm_80 eq14_probe.cu -o eq14_probe && CUDA_VISIBLE_DEVICES=2 ./eq14_probe
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

__global__ void chase(const uint32_t* __restrict__ next, int steps, uint32_t start, uint64_t* out) {
    uint32_t p = start;
    for (int i = 0; i < 64; ++i) p = next[p];  // touch the TLB / warm path a little
    uint64_t t0 = gtimer(); long long c0 = clock64();
    for (int i = 0; i < steps; ++i) p = __ldcg(next + p);
    long long c1 = clock64(); uint64_t t1 = gtimer();
    out[0] = t1 - t0; out[1] = (uint64_t)(c1 - c0); out[2] = p;
}

// Each block streams its own region into shared memory exactly like the TileLang kernel's stages=1 KV load:
// per round every thread issues 36 cp.async.cg 16-byte copies (73.7 KB per 128-thread block), commit, wait, sync.
__global__ void stream(const int4* __restrict__ src, size_t per_block_vec, int4* sink, uint64_t* tblk) {
    extern __shared__ int4 sbuf[];
    const int4* base = src + blockIdx.x * per_block_vec;
    __syncthreads();
    uint64_t t0 = gtimer();
    for (size_t r = 0; r < per_block_vec; r += 36 * blockDim.x) {
#pragma unroll
        for (int j = 0; j < 36; ++j) {
            int k = j * blockDim.x + threadIdx.x;
            unsigned saddr = (unsigned)__cvta_generic_to_shared(sbuf + k);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(base + r + k));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_all;");
        __syncthreads();
    }
    uint64_t t1 = gtimer();
    if (sbuf[threadIdx.x].x == 0x7fffffff) sink[0] = sbuf[threadIdx.x];
    if (threadIdx.x == 0) tblk[blockIdx.x] = t1 - t0;
}

__global__ void spin(float* x, int n) {  // keeps the SM clock at its boost level before timing
    float a = threadIdx.x;
    for (int i = 0; i < n; ++i) a = a * 0.999f + 1.0f;
    if (a == 0.0f) x[0] = a;
}

static void check(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { printf("CUDA error after %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

static void hold_clock(float* d) {  // ~0.6 s of full load: the unlocked clock needs ~0.3 s to reach 1410 MHz
    for (int i = 0; i < 1000; ++i) spin<<<216, 256>>>(d, 200000);
    cudaDeviceSynchronize();
    check("spin");
}

int main() {
    float* dspin; cudaMalloc(&dspin, 4);
    uint64_t* dout; cudaMalloc(&dout, 4096 * sizeof(uint64_t));
    // ---- latency
    for (int pass = 0; pass < 2; ++pass) {
        size_t bytes = pass == 0 ? (512ull << 20) : (2ull << 20);
        size_t stride = 128 / 4;  // one 128-byte line per hop
        size_t n = bytes / 4, hops = n / stride;
        std::vector<uint32_t> perm(hops);
        for (size_t i = 0; i < hops; ++i) perm[i] = (uint32_t)i;
        std::shuffle(perm.begin() + 1, perm.end(), std::mt19937(1));
        std::vector<uint32_t> next(n, 0);
        for (size_t i = 0; i < hops; ++i) next[perm[i] * stride] = perm[(i + 1) % hops] * stride;
        uint32_t* dnext; cudaMalloc(&dnext, bytes);
        cudaMemcpy(dnext, next.data(), bytes, cudaMemcpyHostToDevice);
        int steps = pass == 0 ? 20000 : 200000;
        if (pass == 1) chase<<<1, 1>>>(dnext, (int)hops, 0, dout);  // warm the 2 MB ring into L2
        hold_clock(dspin);
        cudaStream_t sb; cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking);
        for (int i = 0; i < 200; ++i) spin<<<107, 256, 0, sb>>>(dspin, 200000);  // other SMs busy -> clock stays up
        chase<<<1, 1>>>(dnext, steps, 0, dout);
        cudaDeviceSynchronize();
        uint64_t h[3]; cudaMemcpy(h, dout, sizeof(h), cudaMemcpyDeviceToHost);
        printf("LAT %s ns_per_load=%.1f cycles_per_load=%.1f sm_mhz=%.0f\n", pass == 0 ? "dram" : "l2",
               (double)h[0] / steps, (double)h[1] / steps, (double)h[1] / (double)h[0] * 1e3);
        cudaFree(dnext);
    }
    // ---- single-block bandwidth vs concurrent blocks
    const size_t per_block = 4718592;  // = one MLA decode block's KV bytes at kv=4096 (4096*576*2)
    int counts[] = {1, 2, 4, 8, 16, 32, 64, 108, 216};
    size_t maxb = 216;
    int4* dsrc; cudaMalloc(&dsrc, per_block * maxb);
    cudaMemset(dsrc, 1, per_block * maxb);
    int4* dsink; cudaMalloc(&dsink, 64);
    void* flush; cudaMalloc(&flush, 80 << 20);
    cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, 36 * 128 * 16);
    for (int nb : counts) {
        hold_clock(dspin);
        cudaMemset(flush, 0, 80 << 20);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        stream<<<nb, 128, 36 * 128 * 16>>>(dsrc, per_block / 16, dsink, dout);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        check("stream");
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        std::vector<uint64_t> t(nb); cudaMemcpy(t.data(), dout, nb * 8, cudaMemcpyDeviceToHost);
        double mean_ns = 0; for (auto v : t) mean_ns += v; mean_ns /= nb;
        printf("BW blocks=%d per_block_GBps=%.1f aggregate_GBps=%.1f kernel_ms=%.3f\n", nb,
               per_block / mean_ns, per_block * (double)nb / (ms * 1e6), ms);
    }
    return 0;
}

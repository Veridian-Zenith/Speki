// SPDX-License-Identifier: OSL-3.0
// kernels_bench.c — throughput of the hand-rolled FP16 kernels.
//
// Hosted on purpose: it needs a clock and a formatter, and the number it
// reports is about this machine's memory and FMA ports, not about the
// freestanding binary. The kernels are the same header, so what is measured
// here is what the runtime runs.
//
//   cmake --build build/cmake --target speki_kernels_bench
//   ./build/speki_kernels_bench
//
// Decode (gemv) is bandwidth-bound: one token at a time, so time per call is
// what sets tokens/s. Prefill (gemm) is compute-bound, so GFLOP/s is the
// figure to watch. Sizes are the SmolLM2 shapes (hidden 576, intermediate
// 1536) plus larger ones for comparison.

#include "runtime/runtime/kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static volatile float sink;

static fp16* alloc_w(unsigned long long n) {
    fp16* p = (fp16*)malloc((size_t)n * sizeof(fp16));
    if (!p) { fprintf(stderr, "out of memory (%llu fp16)\n", n); exit(1); }
    for (unsigned long long i = 0; i < n; i++) p[i] = f32_to_f16(0.01f);
    return p;
}

static fp32* alloc_f(unsigned long long n) {
    fp32* p = (fp32*)malloc((size_t)n * sizeof(fp32));
    if (!p) { fprintf(stderr, "out of memory (%llu fp32)\n", n); exit(1); }
    for (unsigned long long i = 0; i < n; i++) p[i] = 0.02f;
    return p;
}

static void bench_gemv(unsigned N, unsigned K) {
    fp16* W = alloc_w((unsigned long long)N * K);
    fp32* x = alloc_f(K);
    fp32* y = alloc_f(N);

    double best = 1e9;
    for (int r = 0; r < 5; r++) {
        double t0 = now_s();
        gemv_f16_f32(y, W, x, N, K);
        double t1 = now_s();
        if (t1 - t0 < best) best = t1 - t0;
    }
    sink = y[0] + y[N - 1];

    double gb = (double)N * K * sizeof(fp16) / 1e9;
    printf("gemv  %5u x %5u   %7.3f ms   %6.1f GB/s   %7.0f rows/s\n",
           N, K, best * 1e3, gb / best, 1.0 / best);
    free(W); free(x); free(y);
}

static void bench_gemm(unsigned M, unsigned N, unsigned K) {
    fp16* A = alloc_w((unsigned long long)M * K);
    fp16* B = alloc_w((unsigned long long)K * N);
    fp32* C = alloc_f((unsigned long long)M * N);

    double best = 1e9;
    for (int r = 0; r < 3; r++) {
        double t0 = now_s();
        gemm_f16_f32(C, A, B, M, N, K);
        double t1 = now_s();
        if (t1 - t0 < best) best = t1 - t0;
    }
    sink = C[0] + C[(unsigned long long)M * N - 1];

    double gflop = 2.0 * M * N * K / 1e9;
    printf("gemm  %5u x %5u x %5u   %7.3f ms   %6.1f GFLOP/s   %6.1f GB/s\n",
           M, N, K, best * 1e3, gflop / best,
           (double)K * N * sizeof(fp16) / 1e9 / best);
    free(A); free(B); free(C);
}

// rope: a table build per sequence plus one apply per position per head set.
// The apply is the number that scales with prefill length; the fill happens
// once, so it is reported separately rather than amortised into a fake total.
static void bench_rope(unsigned heads, unsigned hd, unsigned npos) {
    unsigned half = hd / 2;
    fp32* cs = alloc_f((unsigned long long)npos * half);
    fp32* sn = alloc_f((unsigned long long)npos * half);
    fp32* x  = alloc_f((unsigned long long)heads * hd);

    double best_fill = 1e9, best_apply = 1e9;
    for (int r = 0; r < 5; r++) {
        double t0 = now_s();
        rope_fill_f32(cs, sn, npos, half, 10000.0f);
        double t1 = now_s();
        if (t1 - t0 < best_fill) best_fill = t1 - t0;

        t0 = now_s();
        for (unsigned p = 0; p < npos; p++) {
            rope_f32(x, heads, hd, cs + (unsigned long long)p * half,
                                     sn + (unsigned long long)p * half);
        }
        t1 = now_s();
        if (t1 - t0 < best_apply) best_apply = t1 - t0;
    }
    sink = x[0];

    printf("rope  %2u heads x %3u dim x %4u pos   fill %7.1f us   apply %7.1f us  "
           "%5.1f ns/position\n",
           heads, hd, npos, best_fill * 1e6, best_apply * 1e6,
           best_apply * 1e9 / (double)npos);
    free(cs); free(sn); free(x);
}

int main(void) {
    printf("decode path (gemv, FP16 weights, FP32 vector)\n");
    unsigned gv[][2] = {
        { 576,  576},    // SmolLM2-135M q/k/v/o/gate/up/down
        {1536,  576},    // 135M gate/up
        { 576, 1536},    // 135M down
        {2048, 2048},    // 1B-ish hidden
        {4096, 4096},
        {8192, 8192},    // past L3 on purpose
    };
    for (unsigned i = 0; i < sizeof(gv) / sizeof(gv[0]); i++)
        bench_gemv(gv[i][0], gv[i][1]);

    printf("\nprefill path (gemm, FP16 x FP16 -> FP32)\n");
    unsigned gm[][3] = {
        { 128,  576,  576},
        { 128, 1536,  576},
        { 512, 1536, 1536},
        {1024, 2048, 2048},
    };
    for (unsigned i = 0; i < sizeof(gm) / sizeof(gm[0]); i++)
        bench_gemm(gm[i][0], gm[i][1], gm[i][2]);

    printf("\nrope (FP32, table build + per-position apply)\n");
    bench_rope(9, 64, 576);     // SmolLM2-135M: 9 heads, head_dim 64
    bench_rope(9, 64, 2048);

    return 0;
}

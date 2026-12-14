// SPDX-License-Identifier: OSL-3.0
// kernels.h — Speki hand-rolled SIMD kernels (AVX2 + FMA + F16C).
//
// All kernels are header-only inline functions. They target the
// `-march=alderlake` microarchitecture, which gives us:
//   - AVX2: 256-bit SIMD, 8 lanes of FP32 per register
//   - FMA:  3-operand fused multiply-add
//   - F16C: scalar + 8-wide half↔single conversion
//   - BMI1/BMI2/ADX/GFNI: bit-manipulation helpers
//
// We do NOT use AVX-512 (fused off on consumer Alder Lake).
// AVX-VNNI is present on this CPU (i3-1215U) but no kernel uses it yet.
// AVX-512 VNNI and AMX are absent.
//
// Kernels provided:
//   dot_f32_f32:    single FP32 dot product
//   dot_f16_f32:    single FP16 · FP16 → FP32 (with F16C promote)
//   gemv_f16_f32:   (N, K) FP16 weights · FP32 vector → FP32, the decode path
//   gemm_f16_f32:   (M, N, K) FP16×FP16→FP32 matmul, the prefill path
//   rmsnorm_f32:    per-row RMSNorm (faster, no mean subtraction)
//   layernorm_f32:  per-row LayerNorm mean/var, gamma + beta (encoder path)
//   softmax_f32:    row-wise softmax
//   silu_f32:       x * sigmoid(x), element-wise
//   residual_add_f32: element-wise y[i] += x[i]
//   mul_f32:        element-wise y[i] *= x[i]
//   relu_sq_f32:    y = max(y,0)^2, the MLP activation
//   alibi_slopes_f32: per-head ALiBi slopes, once per model
//   alibi_bias_f32: add the ALiBi distance bias to a block of scores
//   rope_fill_f32:  cos/sin table for rotary position embedding, once
//   rope_f32:       apply one table row to every head, the per-token work
//
// Planned, not implemented: layernorm_f32, gelu_f32, attention_f16_f32.
// Do not list them as provided until they exist.
//
// `static inline` on the dot products is load-bearing for the host suite:
// a plain `static` that a test TU does not call warns under -Wunused-function.
//
// All functions are no_stack_protector (avoids the %fs canary problem)
// and noinline when they have local stack arrays > 8 bytes.

#ifndef SPEKI_KERNELS_H
#define SPEKI_KERNELS_H

#include "../crt/raw_syscalls.h"
#include "types.h"
#include "tensor.h"
#include "f16c.h"
#include "mathf.h"

#include <immintrin.h>  // AVX2 + FMA + F16C intrinsics, header-only

// ─── Vector reduction helpers ──────────────────────────────────────────────

// horizontal_sum(v) — sum 8 FP32 lanes into a scalar FP32.
static inline fp32 hsum8(__m256 v) {
    // [a b c d e f g h] -> [a+b c+d e+f g+h ...]
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);              // [a+b c+d e+f g+h]
    __m128 sh = _mm_movehdup_ps(s);              // [c+d c+d g+h g+h]
    __m128 su = _mm_add_ps(s, sh);               // [a+b+c+d ...]
    __m128 s2 = _mm_movehl_ps(sh, su);           // [g+h g+h ...]
    __m128 sf = _mm_add_ss(su, s2);              // [a+b+c+d+e+f+g+h ...]
    return _mm_cvtss_f32(sf);
}

// horizontal_max(v) — max of 8 FP32 lanes.
static inline fp32 hmax8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    __m128 mh = _mm_movehl_ps(m, m);
    __m128 mm = _mm_max_ps(m, mh);
    mh = _mm_movehdup_ps(mm);
    mm = _mm_max_ss(mm, mh);
    return _mm_cvtss_f32(mm);
}

// ─── dot_f16_f32: scalar FP16·FP16 dot product → FP32 ─────────────────────
//
// Used for small reductions, benchmarking, and as a building block.
// The inner loop reads 8 FP16 values at a time, promotes via F16C, and
// multiplies with the FP32 accumulator vector.
__attribute__((no_stack_protector))
static inline fp32 dot_f16_f32(const fp16* a, const fp16* b, u32 n) {
    __m256 acc = _mm256_setzero_ps();
    u32 i = 0;
    // Process 8 at a time via F16C promotion.
    for (; i + 8 <= n; i += 8) {
        __m128i ha = _mm_loadu_si128((const __m128i*)(a + i));
        __m128i hb = _mm_loadu_si128((const __m128i*)(b + i));
        __m256 fa = _mm256_cvtph_ps(ha);
        __m256 fb = _mm256_cvtph_ps(hb);
        acc = _mm256_fmadd_ps(fa, fb, acc);
    }
    fp32 s = hsum8(acc);
    // Tail.
    for (; i < n; i++) {
        s += f16_to_f32(a[i]) * f16_to_f32(b[i]);
    }
    return s;
}

// ─── dot_f32_f32: scalar FP32 dot product → FP32 ──────────────────────────
__attribute__((no_stack_protector))
static inline fp32 dot_f32_f32(const fp32* a, const fp32* b, u32 n) {
    __m256 acc = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    fp32 s = hsum8(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

// ─── gemv_f16_f32: (N, K) FP16 weights · FP32 vector → FP32 ────────────────
//
// y[N] = W[N, K] · x[K], with W in FP16 and x, y in FP32. This is the decode
// path: one token at a time, so the cost is reading W, not arithmetic.
//
// Four weight rows share one load of x, so each 8-wide step of x feeds four
// FMAs. That is what took this from 0.8 GB/s (one row at a time, reloading x
// for every row) to 22-27 GB/s on the i3-1215U, which is close to the 25.7
// GB/s this chip reads with eight threads. The loop is a pure memory stream,
// so the only thing that matters is issuing the loads early enough.

#define GEMV_NR  4   // weight rows per register block

// gemv_f16_f32(y, W, x, N, K)
//   y: fp32*, size N
//   W: fp16*, size N*K, row-major
//   x: fp32*, size K
__attribute__((no_stack_protector, noinline))
void gemv_f16_f32(fp32* __restrict__ y, const fp16* __restrict__ W,
                  const fp32* __restrict__ x, u32 N, u32 K) {
    u32 n = 0;
    for (; n + GEMV_NR <= N; n += GEMV_NR) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        u32 k = 0;
        for (; k + 8 <= K; k += 8) {
            __m256 xv = _mm256_loadu_ps(x + k);
            const fp16* w = W + n * K + k;
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + 0 * K))), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + 1 * K))), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + 2 * K))), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + 3 * K))), xv, a3);
        }

        fp32 s0 = hsum8(a0), s1 = hsum8(a1), s2 = hsum8(a2), s3 = hsum8(a3);
        // K tail: fewer than 8 weights left in each row.
        for (; k < K; k++) {
            fp32 xv = x[k];
            s0 += f16_to_f32(W[(n + 0) * K + k]) * xv;
            s1 += f16_to_f32(W[(n + 1) * K + k]) * xv;
            s2 += f16_to_f32(W[(n + 2) * K + k]) * xv;
            s3 += f16_to_f32(W[(n + 3) * K + k]) * xv;
        }
        y[n + 0] = s0;
        y[n + 1] = s1;
        y[n + 2] = s2;
        y[n + 3] = s3;
    }

    // N tail: fewer than 4 rows left. Scalar, so the 8-wide loads above never
    // read across a row boundary.
    for (; n < N; n++) {
        fp32 s = 0.0f;
        for (u32 k = 0; k < K; k++) s += f16_to_f32(W[n * K + k]) * x[k];
        y[n] = s;
    }
}

// ─── gemm_f16_f32: (M, N, K) FP16·FP16 → FP32 matmul ──────────────────────
//
// Computes C[M, N] = A[M, K] * B[K, N] where A and B are FP16, C is FP32.
// Row-major layout: A[m, k] = A_data[m*K + k], B[k, n] = B_data[k*N + n].
//
// Shape: an n panel of 16 columns, a k block of 256, and 4 rows of A in a
// register tile of 8 __m256 accumulators.
//
// The B panel is copied into a packed fp32 buffer once per (n, k) block. B is
// row-major, so reading it in place walks one 32-byte chunk per 4 KB row: the
// prefetcher cannot follow that and every k step is a new page. Packing turns
// the k loop into a sequential stream and removes the FP16 convert from the
// inner loop. The A tile is converted the same way, once per (m, k) block,
// so the critical path is 4 broadcasts + 2 loads + 8 FMAs per k.
//
// Measured on the i3-1215U (i3-1215U, single thread):
//   128x576x576      46 GFLOP/s
//   512x1536x1536    43
//   1024x2048x2048   37
// The in-place version this replaced did 33 / 23 / 10 on the same shapes: B
// did not fit in cache at the larger sizes and every FMA waited on it.

#define GEMM_MR  4    // rows of A per register block
#define GEMM_NR 16    // columns of B per register block (two __m256)
#define GEMM_KB 256   // K elements per block; sets the packed buffer size

// gemm_f16_f32(C, A, B, M, N, K)
//   C: fp32*, size M*N, row-major
//   A: fp16*, size M*K, row-major
//   B: fp16*, size K*N, row-major
__attribute__((no_stack_protector, noinline))
void gemm_f16_f32(fp32* __restrict__ C, const fp16* __restrict__ A,
                  const fp16* __restrict__ B, u32 M, u32 N, u32 K) {
    __attribute__((aligned(32))) fp32 pb[GEMM_KB * GEMM_NR]; // packed B panel
    __attribute__((aligned(32))) fp32 ab[GEMM_MR][GEMM_KB];  // converted A tile

    u32 mf = M & ~(u32)(GEMM_MR - 1);   // rows covered by full tiles
    u32 nf = N & ~(u32)(GEMM_NR - 1);   // columns covered by full tiles

    // C is accumulated to across k blocks, so start from zero. Every later
    // k block adds to what the previous one stored.
    for (u32 i = 0; i < M * N; i++) C[i] = 0.0f;

    for (u32 n = 0; n < nf; n += GEMM_NR) {
        for (u32 k0 = 0; k0 < K; k0 += GEMM_KB) {
            u32 kb = K - k0;
            if (kb > GEMM_KB) kb = GEMM_KB;

            // Pack this B panel: contiguous in k afterwards.
            for (u32 k = 0; k < kb; k++) {
                const fp16* src = B + (k0 + k) * N + n;
                fp32* dst = pb + k * GEMM_NR;
                u32 j = 0;
                for (; j + 8 <= GEMM_NR; j += 8) {
                    __m128i h = _mm_loadu_si128((const __m128i*)(src + j));
                    _mm256_store_ps(dst + j, _mm256_cvtph_ps(h));
                }
                for (; j < GEMM_NR; j++) dst[j] = f16_to_f32(src[j]);
            }

            for (u32 m = 0; m < mf; m += GEMM_MR) {
                // Convert the A tile once, then broadcast from memory.
                for (u32 r = 0; r < GEMM_MR; r++) {
                    const fp16* src = A + (m + r) * K + k0;
                    u32 i = 0;
                    for (; i + 8 <= kb; i += 8) {
                        __m128i h = _mm_loadu_si128((const __m128i*)(src + i));
                        _mm256_store_ps(ab[r] + i, _mm256_cvtph_ps(h));
                    }
                    for (; i < kb; i++) ab[r][i] = f16_to_f32(src[i]);
                }

                fp32* c0 = C + (m + 0) * N + n;
                fp32* c1 = C + (m + 1) * N + n;
                fp32* c2 = C + (m + 2) * N + n;
                fp32* c3 = C + (m + 3) * N + n;
                __m256 c00 = _mm256_loadu_ps(c0 + 0), c01 = _mm256_loadu_ps(c0 + 8);
                __m256 c10 = _mm256_loadu_ps(c1 + 0), c11 = _mm256_loadu_ps(c1 + 8);
                __m256 c20 = _mm256_loadu_ps(c2 + 0), c21 = _mm256_loadu_ps(c2 + 8);
                __m256 c30 = _mm256_loadu_ps(c3 + 0), c31 = _mm256_loadu_ps(c3 + 8);

                for (u32 k = 0; k < kb; k++) {
                    const fp32* p = pb + k * GEMM_NR;
                    __m256 b0 = _mm256_loadu_ps(p + 0);
                    __m256 b1 = _mm256_loadu_ps(p + 8);
                    __m256 a0 = _mm256_broadcast_ss(ab[0] + k);
                    __m256 a1 = _mm256_broadcast_ss(ab[1] + k);
                    __m256 a2 = _mm256_broadcast_ss(ab[2] + k);
                    __m256 a3 = _mm256_broadcast_ss(ab[3] + k);
                    c00 = _mm256_fmadd_ps(a0, b0, c00);
                    c01 = _mm256_fmadd_ps(a0, b1, c01);
                    c10 = _mm256_fmadd_ps(a1, b0, c10);
                    c11 = _mm256_fmadd_ps(a1, b1, c11);
                    c20 = _mm256_fmadd_ps(a2, b0, c20);
                    c21 = _mm256_fmadd_ps(a2, b1, c21);
                    c30 = _mm256_fmadd_ps(a3, b0, c30);
                    c31 = _mm256_fmadd_ps(a3, b1, c31);
                }

                _mm256_storeu_ps(c0 + 0, c00); _mm256_storeu_ps(c0 + 8, c01);
                _mm256_storeu_ps(c1 + 0, c10); _mm256_storeu_ps(c1 + 8, c11);
                _mm256_storeu_ps(c2 + 0, c20); _mm256_storeu_ps(c2 + 8, c21);
                _mm256_storeu_ps(c3 + 0, c30); _mm256_storeu_ps(c3 + 8, c31);
            }
        }
    }

    // Right edge: columns nf..N-1 for every row. Scalar, so the packed path
    // above never reads or writes past a row. Without a tail, N = 5 read 16
    // bytes past B and wrote 8 floats past C.
    for (u32 m = 0; m < M; m++) {
        for (u32 n = nf; n < N; n++) {
            fp32 acc = 0.0f;
            for (u32 k = 0; k < K; k++)
                acc += f16_to_f32(A[m * K + k]) * f16_to_f32(B[k * N + n]);
            C[m * N + n] = acc;
        }
    }

    // Bottom edge: rows mf..M-1, columns 0..nf-1.
    for (u32 m = mf; m < M; m++) {
        for (u32 n = 0; n < nf; n++) {
            fp32 acc = 0.0f;
            for (u32 k = 0; k < K; k++)
                acc += f16_to_f32(A[m * K + k]) * f16_to_f32(B[k * N + n]);
            C[m * N + n] = acc;
        }
    }
}

// ─── silu_f32: y = x * sigmoid(x) (element-wise) ──────────────────────────
//
// silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
//
// Computed with mathf.h's exp, which is exact to ~1 ulp of fp32 across the
// whole range. There is no clamping and no polynomial here any more: the
// previous version evaluated a 5-term Taylor series over a [-8, 8] clamp,
// which is invalid outside |x| < 1 and returned NEGATIVE values for x > ~1.5
// (at x = 3.5 it produced -5.4259 where silu(3.5) = 3.3974).
//
// Asymptotics are handled by exp itself: for large positive x, exp(-x)
// underflows to 0 and sigmoid -> 1, which is correct. For large negative x,
// exp(-x) overflows to +inf and x/inf -> -0.0, also correct. Neither needs a
// special case here.
//
// tanh-based formulations are deliberately NOT used: they would need tanh,
// which means another transcendental to hand-roll for no accuracy gain.

__attribute__((no_stack_protector, noinline))
void silu_f32(fp32* x, u32 n) {
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v    = _mm256_loadu_ps(x + i);
        __m256 neg  = _mm256_sub_ps(_mm256_setzero_ps(), v);
        __m256 ex   = speki_exp8_ps(neg);
        __m256 den  = _mm256_add_ps(_mm256_set1_ps(1.0f), ex);
        // v / (1 + exp(-v))
        __m256 sig  = _mm256_div_ps(_mm256_set1_ps(1.0f), den);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(v, sig));
    }
    for (; i < n; i++) {
        fp32 v = x[i];
        x[i] = v * (1.0f / (1.0f + speki_expf(-v)));
    }
}

// ─── softmax_f32: row-wise softmax ─────────────────────────────────────────
//
// We treat `x` as a 1D array of n elements. For 2D softmax, call once
// per row.
//
// softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
//
// We subtract the max for numerical stability (prevents exp overflow).
__attribute__((no_stack_protector, noinline))
void softmax_f32(fp32* x, u32 n) {
    if (n == 0) return;

    // Find max.
        //
        // This MUST be hmax8, not hsum8. The previous version called hsum8 here,
        // which sums the 8 lanes instead of maximising them: for the test input
        // x = i*0.3 (i < 16) it produced a "maximum" of 27.6 where the true max
        // was 4.5. Every subsequent exp(x - 27.6) then hit the clamp, all 16
        // outputs collapsed to the same value, and the row went uniform. The
        // test only noticed because softmax_order failed while
        // softmax_sums_to_1 passed — uniform output still sums to 1.
        __m256 vmax = _mm256_set1_ps(x[0]);
        u32 i = 0;
        for (; i + 8 <= n; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
        }
        fp32 maxv = hmax8(vmax);
        for (; i < n; i++) {
            if (x[i] > maxv) maxv = x[i];
        }

        // Compute exp(x_i - max) and accumulate sum.
        __m256 vsum  = _mm256_setzero_ps();
        __m256 vmaxv = _mm256_set1_ps(maxv);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmaxv);
            // No clamp needed: subtracting the max guarantees v <= 0, so exp
            // cannot overflow, and underflow to 0 is the correct answer for
            // negligible terms.
            __m256 e = speki_exp8_ps(v);
            _mm256_storeu_ps(x + i, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        for (; i < n; i++) {
            x[i] = speki_expf(x[i] - maxv);
        }
        fp32 sum = hsum8(vsum);
        for (u32 j = (n & ~7u); j < n; j++) sum += x[j];

        // A row of zeros has max 0 and every exp is 1, so sum == n > 0. sum can
        // only be 0 if n == 0, which is handled above; the guard stays as a
        // belt-and-braces measure against a denormal-only row.
        if (!(sum > 0.0f)) sum = 1.0f;

    // Normalize.
    __m256 vsumv = _mm256_set1_ps(sum);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, vsumv));
    }
    for (; i < n; i++) x[i] /= sum;
}

// ─── rmsnorm_f32: per-row RMSNorm ─────────────────────────────────────────
//
// RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma
//
// We treat x as a 1D vector of n elements; for 2D, call once per row.
// gamma is optional (NULL → no scaling).

__attribute__((no_stack_protector, noinline))
void rmsnorm_f32(fp32* x, const fp32* gamma, u32 n, fp32 eps);

// A small inline sqrtf_approx — uses hardware _mm_sqrt_ss for accuracy.
static inline fp32 sqrtf_approx(fp32 x) {
    if (x <= 0.0f) return 0.0f;
    __m128 v = _mm_set_ss(x);
    __m128 r = _mm_sqrt_ss(v);
    return _mm_cvtss_f32(r);
}

// rmsnorm_f32 body — separate from the forward decl so kernel files that
// only call sqrtf_approx don't pull in the full body.
__attribute__((no_stack_protector, noinline))
void rmsnorm_f32(fp32* x, const fp32* gamma, u32 n, fp32 eps) {
    if (n == 0) return;

    // Compute mean of squares.
    __m256 vacc = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        vacc = _mm256_fmadd_ps(v, v, vacc);
    }
    fp32 sumsq = hsum8(vacc);
    for (; i < n; i++) sumsq += x[i] * x[i];

    fp32 mean = sumsq / (fp32)n;
    fp32 rms  = 1.0f / sqrtf_approx(mean + eps);
    __m256 vrms = _mm256_set1_ps(rms);

    i = 0;
    if (gamma) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            __m256 g = _mm256_loadu_ps(gamma + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(v, vrms), g));
        }
        for (; i < n; i++) x[i] = x[i] * rms * gamma[i];
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(v, vrms));
        }
        for (; i < n; i++) x[i] *= rms;
    }
}

// ─── layernorm_f32: per-row LayerNorm ──────────────────────────────────────
//
// Encoder models use LayerNorm, not RMSNorm: BERT and its descendants subtract
// the mean as well as dividing by the spread, and they scale AND shift with a
// learned gamma and beta.
//
//   mean = sum(x)/n
//   var  = sum((x-mean)^2)/n
//   y    = (x - mean) / sqrt(var + eps) * gamma + beta
//
// eps goes INSIDE the square root and is added to the variance, not to the
// standard deviation. BERT configs use 1e-12, which is below fp32 eps for most
// inputs: at that size the term only matters when the variance is exactly zero.
//
// Three passes over the row, which is what the definition needs: the mean
// before the variance, and both before the output. For 384-768 elements the
// row is in L1 and the passes are cheap next to the matmuls around them.
__attribute__((no_stack_protector, noinline))
void layernorm_f32(fp32* x, const fp32* gamma, const fp32* beta,
                   u32 n, fp32 eps) {
    if (n == 0) return;

    __m256 acc = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(x + i));
    fp32 sum = hsum8(acc);
    for (; i < n; i++) sum += x[i];
    const fp32 mean = sum / (fp32)n;

    const __m256 vmean = _mm256_set1_ps(mean);
    __m256 vacc = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vacc = _mm256_fmadd_ps(d, d, vacc);
    }
    fp32 var = hsum8(vacc);
    for (; i < n; i++) { fp32 d = x[i] - mean; var += d * d; }
    var /= (fp32)n;

    const fp32 rstd = 1.0f / sqrtf_approx(var + eps);
    const __m256 vr = _mm256_set1_ps(rstd);

    i = 0;
    if (gamma && beta) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vr);
            v = _mm256_fmadd_ps(v, _mm256_loadu_ps(gamma + i),
                                _mm256_loadu_ps(beta + i));
            _mm256_storeu_ps(x + i, v);
        }
        for (; i < n; i++) x[i] = (x[i] - mean) * rstd * gamma[i] + beta[i];
    } else if (gamma) {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vr);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(v, _mm256_loadu_ps(gamma + i)));
        }
        for (; i < n; i++) x[i] = (x[i] - mean) * rstd * gamma[i];
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vr);
            _mm256_storeu_ps(x + i, v);
        }
        for (; i < n; i++) x[i] = (x[i] - mean) * rstd;
    }
}

// ─── residual_add_f32: y[i] += x[i] ────────────────────────────────────────
__attribute__((no_stack_protector, noinline))
void residual_add_f32(fp32* y, const fp32* x, u32 n) {
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 yv = _mm256_loadu_ps(y + i);
        __m256 xv = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_add_ps(yv, xv));
    }
    for (; i < n; i++) y[i] += x[i];
}

// ─── mul_f32: y[i] *= x[i] ─────────────────────────────────────────────────
//
// The SwiGLU combine: silu_f32 runs in place on the gate buffer, then this
// multiplies it by the up buffer. Same in-place shape as residual_add_f32 so
// the MLP block reads as two calls in a row.
__attribute__((no_stack_protector, noinline))
void mul_f32(fp32* __restrict__ y, const fp32* __restrict__ x, u32 n) {
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 yv = _mm256_loadu_ps(y + i);
        __m256 xv = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(yv, xv));
    }
    for (; i < n; i++) y[i] *= x[i];
}

// ─── relu_sq_f32: y = max(y, 0)^2 ────────────────────────────────────────
//
// The MLP activation for the custom model. SwiGLU needs three weight matrices
// and an exp per element; squared ReLU needs two matrices and one max. On a
// decoder whose time per token is weight bytes divided by memory bandwidth,
// one fewer matrix per layer is a direct 20% saving, and the exp goes away.
__attribute__((no_stack_protector, noinline))
void relu_sq_f32(fp32* y, u32 n) {
    const __m256 zero = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_max_ps(_mm256_loadu_ps(y + i), zero);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(v, v));
    }
    for (; i < n; i++) {
        fp32 v = y[i] > 0.0f ? y[i] : 0.0f;
        y[i] = v * v;
    }
}

// ─── ALiBi ────────────────────────────────────────────────────────────────
//
// Attention with a linear bias on distance, instead of rope. The bias is
//
//   score[q][k] += slope[h] * (k - q)
//
// with a negative slope per head, so a key further back loses score. Nothing
// rotates, nothing multiplies per Q or K element, and there is no per-position
// table to build: the whole position signal is one add per score.
//
// The head slopes are the ALiBi geometric sequence, 2^(-8*(h+1)/H), which is
// what makes different heads look at different distances: head 0 has the
// steepest decay and head H-1 the flattest.
//
// Slopes are stored NEGATIVE. A positive slope would reward distant keys,
// which trains but means the sign is applied in a second place, and a sign in
// two places is a sign that eventually disagrees with itself.

__attribute__((no_stack_protector, noinline))
void alibi_slopes_f32(fp32* slopes, u32 n_heads) {
    for (u32 h = 0; h < n_heads; h++) {
        // 2^e = exp(e * ln2), in fp64, rounded once.
        fp64 e = -8.0 * (fp64)(h + 1) / (fp64)n_heads;
        slopes[h] = (fp32)-speki_expd(e * SPEKI_LN2);
    }
}

// alibi_bias_f32(s, row_stride, n_q, n_k, q0, slope)
//   s: fp32 score block, s[q*row_stride + k]
//   q0: absolute position of the first query in this block
//
// Adds the bias to every key in 0..n_k-1, including keys a query cannot see;
// the causal mask is the attention kernel's job, and masking before or after
// an addition gives the same answer for the entries that survive.
__attribute__((no_stack_protector, noinline))
void alibi_bias_f32(fp32* __restrict__ s, u32 row_stride, u32 n_q, u32 n_k,
                    u32 q0, fp32 slope) {
    const __m256 vs    = _mm256_set1_ps(slope);
    const __m256 eight = _mm256_set1_ps(8.0f);

    for (u32 q = 0; q < n_q; q++) {
        const u32 t = q0 + q;
        fp32* row = s + (u64)q * row_stride;

        // bias(k) = slope*k - slope*t, so the vector form is one fmsub and an
        // add per 8 keys. The scalar tail continues from the same value, and
        // the result is exact for the distances an attention block sees.
        __m256 idx = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
        __m256 off = _mm256_set1_ps(slope * (fp32)t);

        u32 k = 0;
        for (; k + 8 <= n_k; k += 8) {
            __m256 b = _mm256_fmsub_ps(vs, idx, off);
            _mm256_storeu_ps(row + k,
                             _mm256_add_ps(_mm256_loadu_ps(row + k), b));
            idx = _mm256_add_ps(idx, eight);
        }
        fp32 b = slope * ((fp32)k - (fp32)t);
        for (; k < n_k; k++, b += slope) row[k] += b;
    }
}

// ─── rope_fill_f32: cos/sin table for rotary position embedding ────────────
//
// Llama-family rope, which is what SmolLM2 uses: rotate the pair
//
//   (x[i], x[i + head_dim/2])
//
// by the angle  position * theta^(-2i/head_dim), for i < head_dim/2. The other
// common convention (GPT-J) interleaves neighbouring elements instead; this
// kernel does the Llama pairing, so a mismatch against the model's weights
// shows up as wrong attention, not as a small error.
//
// The table is built once per sequence, not per layer: the angles depend only
// on the position, never on a weight. Layout is [position][i], so one
// position's half-line of cosines is contiguous.
//
// TWO WAYS TO GET THE ANGLES, AND WHY THIS ONE
// The angles are  p * theta^(-i*ln(theta)/half). Evaluating exp per pair per
// position costs n_pos*half exps plus n_pos*half*2 trig calls: at 576
// positions and half = 32 that is 37k scalar cos/sin, milliseconds of work for
// a 135M model whose whole prefill is tens of milliseconds.
//
// Instead the frequencies are one exp each (they are a geometric sequence in
// log space, so a single ln(theta) covers the table), and the positions are a
// rotation recurrence: rotating by i*f once, then twice, then three times is
// the same as rotating by i*f*p, and each step is 4 fp64 mults. Position 0 is
// scored exactly (1, 0), so the table starts exact.
//
// The cost is accumulated rounding, one fp64 ulp per step, so ~1e-13 at 576
// positions and ~1e-11 at 100k. That is four orders of magnitude below fp32
// eps, which is where the table is stored. tests/host/kernels_accuracy.c
// measures the real drift against an fp128 reference rather than trusting
// this estimate.

// rope_fill_f32(cos, sin, n_pos, half, theta)
//   cos, sin: fp32*, n_pos*half each, filled as [position][pair]
//   half:     head_dim / 2
//   theta:    rope base from the model config (SmolLM2-135M uses 100000,
//             Llama 2 uses 10000 -- do not guess, read it)
__attribute__((no_stack_protector, noinline))
void rope_fill_f32(fp32* __restrict__ cos, fp32* __restrict__ sin,
                   u32 n_pos, u32 half, fp32 theta) {
    if (half == 0 || n_pos == 0) return;

    // exp(i * -ln(theta)/half) is theta^(-i/half); head_dim = 2*half, so this
    // is theta^(-2i/head_dim) as rope defines it.
    const fp64 step = -speki_lnd((fp64)theta) / (fp64)half;

    for (u32 i = 0; i < half; i++) {
        fp64 f  = speki_expd(step * (fp64)i);   // this pair's frequency
        fp64 cf = speki_cosd(f);
        fp64 sf = speki_sind(f);

        fp64 c = 1.0, s = 0.0;                  // position 0, exact by design
        fp32* cp = cos + i;
        fp32* sp = sin + i;
        for (u32 p = 0; p < n_pos; p++) {
            *cp = (fp32)c;
            *sp = (fp32)s;
            cp += half;
            sp += half;

            fp64 nc = c * cf - s * sf;          // rotate by one more step
            fp64 ns = s * cf + c * sf;
            c = nc;
            s = ns;
        }
    }
}

// ─── rope_f32: apply one table row to every head ──────────────────────────
//
// x is [n_heads][head_dim], contiguous, as a projection produces it. For a
// whole sequence, call this once per position with cos/sin pointing at that
// position's row.
//
// Two 8-lane chains per step (low half and high half), so the FMA units are
// busy while the second load waits: 2 loads, 2 loads of table, 4 multiplies
// and 2 FMAs per 8 pairs.
//
// head_dim must be even; an odd head_dim leaves the last element untouched,
// which is a caller bug rather than something to paper over here.
__attribute__((no_stack_protector, noinline))
void rope_f32(fp32* __restrict__ x, u32 n_heads, u32 head_dim,
              const fp32* __restrict__ cos, const fp32* __restrict__ sin) {
    const u32 half = head_dim >> 1;

    for (u32 h = 0; h < n_heads; h++) {
        fp32* lo = x + (u64)h * head_dim;
        fp32* hi = lo + half;

        u32 i = 0;
        for (; i + 8 <= half; i += 8) {
            __m256 a = _mm256_loadu_ps(lo + i);
            __m256 b = _mm256_loadu_ps(hi + i);
            __m256 c = _mm256_loadu_ps(cos + i);
            __m256 s = _mm256_loadu_ps(sin + i);
            __m256 o0 = _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s));  // a*c - b*s
            __m256 o1 = _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c));  // a*s + b*c
            _mm256_storeu_ps(lo + i, o0);
            _mm256_storeu_ps(hi + i, o1);
        }
        for (; i < half; i++) {
            fp32 a = lo[i], b = hi[i];
            lo[i] = a * cos[i] - b * sin[i];
            hi[i] = a * sin[i] + b * cos[i];
        }
    }
}

#endif // SPEKI_KERNELS_H
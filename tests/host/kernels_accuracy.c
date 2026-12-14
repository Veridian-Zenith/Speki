// SPDX-License-Identifier: OSL-3.0
// kernels_accuracy.c — host-side ground truth for the speki kernels.
//
// The freestanding binary cannot measure its own numerical error: it has no
// libm to compare against, and adding one would defeat the point of the
// project. This test compiles the SAME header-only kernels on the host and
// checks them against an independent reference (see ref.h) — independent in
// both senses: not libc's exp, and not the same algorithm as mathf.h.
//
// It links no C library. See ref.h for why.
//
// Run via ctest, or directly:
//   cmake -B build/cmake --preset dev
//   cmake --build build/cmake --target speki_kernels_host
//   ./build/speki_kernels_host

#include "runtime/runtime/mathf.h"
#include "runtime/runtime/f16c.h"
#include "runtime/runtime/kernels.h"

#include "tests/host/ref.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;
static int checks   = 0;

static void check(const char* name, int ok, const char* detail) {
    checks++;
    if (ok) {
        printf("  PASS  %-28s %s\n", name, detail ? detail : "");
    } else {
        failures++;
        printf("  FAIL  %-28s %s\n", name, detail ? detail : "");
    }
}

// Relative error, which is the number that matters here: everything
// downstream of these kernels is scale-invariant.
static double relerr(double got, double want) {
    if (want == 0.0) return ref_fabs(got);
    return ref_fabs(got - want) / ref_fabs(want);
}

static void fmt(char* buf, size_t n, const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, n, f, ap);
    va_end(ap);
}

// ─── exp ───────────────────────────────────────────────────────────────────

static void test_exp(void) {
    printf("exp:\n");

    // Scalar path across the range that matters for fp32 output. We stop at
    // -87.3 because exp(x) below that is subnormal in fp32, where relative
    // error is dominated by denormal rounding rather than by our algorithm.
    double worst = 0.0, worst_x = 0.0;
    for (int i = -870; i <= 887; i++) {
        // Round the input to fp32 FIRST, then ask the reference about that
        // same value. Evaluating the reference at the unrounded double and
        // comparing against the kernel's fp32 result measures the input
        // rounding, not our exp — that showed up as a bogus 3.1e-06 "error"
        // near x=81.8, where the kernel is in fact within 4.4e-08.
        fp32 xf = (fp32)(i / 10.0);
        double got = (double)speki_expf(xf);
        double want = ref_exp_f64((double)xf);
        if (want == 0.0) continue;
        double e = relerr(got, want);
        if (e > worst) { worst = e; worst_x = (double)xf; }
    }
    char d[160];
    fmt(d, sizeof d, "max_rel_err=%.3e at x=%.1f", worst, worst_x);
    // 1 ulp of fp32 is 1.19e-7. Allow slack for the double rounding at the end.
    check("expf_scalar_range", worst < 5e-7, d);

    // Vector path must agree with the scalar path EXACTLY. If these drift, a
    // kernel mixing both is subtly wrong in a way no tolerance would catch.
    float in[64], vs[64], sc[64];
    for (int i = 0; i < 64; i++) in[i] = -20.0f + (float)i * 0.7f;
    speki_exp_arr_ps(vs, in, 64);
    for (int i = 0; i < 64; i++) sc[i] = speki_expf(in[i]);
    int mismatch = 0;
    for (int i = 0; i < 64; i++) if (vs[i] != sc[i]) mismatch++;
    fmt(d, sizeof d, "%d/64 lanes differ", mismatch);
    check("exp_vec_matches_scalar", mismatch == 0, d);

    // Tail lengths: a non-multiple-of-8 n must not drop or duplicate elements.
    // Compare against our own scalar path — the point here is that the tail
    // loop covers exactly the lanes the vector loop skipped. Accuracy against
    // the reference is covered above.
    {
        int bad_len = 0;
        for (unsigned n = 1; n <= 17; n++) {
            float a[20], b[20], s[20];
            for (unsigned i = 0; i < n; i++) a[i] = (float)i * 0.5f - 4.0f;
            speki_exp_arr_ps(b, a, n);
            for (unsigned i = 0; i < n; i++) s[i] = speki_expf(a[i]);
            for (unsigned i = 0; i < n; i++) if (b[i] != s[i]) bad_len++;
        }
        fmt(d, sizeof d, "%d lanes differ from scalar, n=1..17", bad_len);
        check("exp_tail_lengths_1_17", bad_len == 0, d);
    }

    // Overflow / underflow edges.
    check("exp_overflow_is_inf", ref_isinf((double)speki_expf(100.0f)),
          "exp(100) = +inf");
    check("exp_underflow_is_zero", speki_expf(-200.0f) == 0.0f,
          "exp(-200) = 0");

    // Known values.
    check("exp_0_is_1", speki_expf(0.0f) == 1.0f, "exp(0) = 1");
    check("exp_1_is_e",
          relerr(speki_expf(1.0f), 2.718281828459045) < 1e-7, "exp(1) = e");
}

// ─── silu ──────────────────────────────────────────────────────────────────

// ─── ln ────────────────────────────────────────────────────────────────────

static void test_ln(void) {
    printf("ln:\n");

    check("ln_1_is_0", speki_lnd(1.0) == 0.0, "ln(1) = 0 exactly");
    check("ln_0_is_neg_inf", ref_isinf(speki_lnd(0.0)), "ln(0) = -inf");
    check("ln_negative_is_nan", ref_isnan(speki_lnd(-2.0)), "ln(-2) = NaN");

    // Sweep the fp32 range end to end: below 1, where the mantissa is folded to
    // the low half of [sqrt(1/2), sqrt(2)), and above it. The reference solves
    // exp(y) = x by Newton, so agreement here is not agreement with the same
    // series — the only shared fact is that ln inverts exp.
    // The sample count is printed because a sweep that accidentally runs on an
    // empty range reports max_rel_err = 0.0, which looks perfect. Count what
    // was compared, not just the worst result.
    double worst = 0.0, worst_x = 0.0;
    int samples = 0, exact = 0;
    for (int i = -60; i <= 60; i++) {
        double x = (double)ref_exp((ref_fp)i * 1.5q);   // ~1e-39 .. 1e39
        double want = ref_ln_f64(x);
        double e = relerr(speki_lnd(x), want);
        samples++;
        if (speki_lnd(x) == want) exact++;
        if (e > worst) { worst = e; worst_x = x; }
    }
    char d[200];
    fmt(d, sizeof d, "max_rel_err=%.3e at x=%.6g, %d/%d bit-exact",
        worst, worst_x, exact, samples);
    check("ln_relative_accuracy", samples == 121 && worst < 1e-15, d);

    // Reference-free known values, so the sweep above cannot be the only
    // evidence: these digits come from outside this codebase.
    //
    // The tolerance is two ulp of fp64 (eps = 2.22e-16), not one. A single
    // fp64 ulp of error is not a bug here -- ln(10000) lands one ulp low --
    // and demanding 1e-16 made these two checks fail on a correct
    // implementation, which is a test that lies.
    check("ln_2", relerr(speki_lnd(2.0), 0.69314718055994531) < 5e-16, "ln(2)");
    check("ln_10", relerr(speki_lnd(10.0), 2.302585092994046) < 5e-16, "ln(10)");
    check("ln_10000", relerr(speki_lnd(10000.0), 9.210340371976184) < 5e-16,
          "ln(10000), the rope base");

    // Subnormal input: the exponent field is zero, so an implementation that
    // reads it directly gets k = 0 and answers ln(mantissa) for a number near
    // 1e-310 -- 707 off, with no NaN or inf to make it obvious.
    double x = 1e-310;
    fmt(d, sizeof d, "ln(1e-310)=%.17g want=%.17g",
        speki_lnd(x), ref_ln_f64(x));
    check("ln_subnormal", relerr(speki_lnd(x), ref_ln_f64(x)) < 1e-15, d);

    // A power of two has mantissa 1, so t = 0 and the series contributes
    // nothing; the answer is k*ln2 with one rounding.
    fmt(d, sizeof d, "ln(1024)=%.17g", speki_lnd(1024.0));
    check("ln_pow2_is_k_ln2",
          relerr(speki_lnd(1024.0), 10.0 * 0.6931471805599453094) < 1e-15, d);
}

// ─── silu ──────────────────────────────────────────────────────────────────

static void test_silu(void) {
    printf("silu:\n");
    // enum, not `const int`: in C a const int is not a constant expression, so
    // `static float x[N]` would be a static VLA folded as a GNU extension.
    enum { N = 512 };
    static float x[N], y[N];

    for (int i = 0; i < N; i++) x[i] = -12.0f + (float)i * (24.0f / (N - 1));
    memcpy(y, x, sizeof x);
    silu_f32(y, N);

    double worst = 0.0, worst_x = 0.0;
    for (int i = 0; i < N; i++) {
        double e_ref = ref_exp_f64(-(double)x[i]);
        double want = (double)x[i] / (1.0 + e_ref);
        double e = relerr(y[i], want);
        if (e > worst) { worst = e; worst_x = x[i]; }
    }
    char d[160];
    fmt(d, sizeof d, "max_rel_err=%.3e at x=%.2f", worst, worst_x);
    check("silu_relative_accuracy", worst < 1e-5, d);

    // The regression this guards: the old polynomial returned NEGATIVE values
    // for x >= ~1.5 because the Horner recurrence was y^k*poly + c_k instead
    // of poly*y + c_k.
    int negatives = 0;
    for (int i = 0; i < N; i++) if (x[i] > 0.0f && y[i] < 0.0f) negatives++;
    fmt(d, sizeof d, "%d negative outputs for x>0", negatives);
    check("silu_never_negative_for_pos_x", negatives == 0, d);

    // silu is strictly increasing, so this also catches shape errors.
    //
    // CAREFUL: for x < 0, silu(x) is negative and INCREASING means the value
    // moves TOWARD zero, i.e. |y| shrinks and the fp32 bit pattern gets
    // numerically larger. Comparing y[i] < y[i-1] on the raw values therefore
    // reports every correctly-rising negative sample as a "drop" -- 228 false
    // positives out of 511 steps. The sign-aware form below is the real
    // monotonicity test: (y[i] - y[i-1]) * (x[i] - x[i-1]) >= 0.
    // Monotonicity, checked the only way that is actually sound here: compare
    // the KERNEL against the REFERENCE step by step, rather than reasoning
    // about sign conventions on the kernel's output.
    //
    // Three hand-written formulations of "y never decreases" were wrong before
    // this one, all for the same reason. silu is negative for x < 0, so a rise
    // means moving toward zero, and:
    //   - "b < a"                      -> 228/511 false positives
    //   - "(b-a)*dx < 0"               -> subtracting two negatives that close
    //                                     on zero yields a negative difference
    //   - "|b| must not shrink for a,b <= 0" -> right in the deep tail, wrong
    //                                     again once |silu| stops shrinking,
    //                                     which it does near x = -1.29
    // Deriving the rule from first principles kept producing a version that
    // was right in one region and wrong in another. Measuring against the
    // reference sidesteps the whole question: if the reference rises and the
    // kernel does not, the kernel is wrong.
    int mono = 1;
    for (int i = 1; i < N; i++) {
        double r_prev = (double)x[i-1] / (1.0 + (double)ref_exp((ref_fp)-(double)x[i-1]));
        double r_cur  = (double)x[i]   / (1.0 + (double)ref_exp((ref_fp)-(double)x[i]));
        // Only steps where the reference genuinely rises.
        if (r_cur <= r_prev) continue;
        if ((double)y[i] < (double)y[i-1]) { mono = 0; break; }
    }
    check("silu_monotonic", mono, "kernel tracks the reference's rises");
}

// ─── softmax ───────────────────────────────────────────────────────────────

// softmax_denominator — max-subtracted sum in fp128, the way the kernel is
// supposed to compute it.
static double softmax_denom(const float* x, int n) {
    ref_fp m = (ref_fp)x[0];
    for (int i = 1; i < n; i++) if ((ref_fp)x[i] > m) m = (ref_fp)x[i];
    ref_fp s = 0.0q;
    for (int i = 0; i < n; i++) s += ref_exp((ref_fp)x[i] - m);
    return (double)s;
}

static void test_softmax(void) {
    printf("softmax:\n");
    enum { N = 64 };
    static float x[N], y[N];

    // The critical regression: softmax used hsum8 where it needed hmax8, so it
    // took the SUM of the row as the maximum. Every exp(x - sum) then hit the
    // clamp and the whole row collapsed to a uniform distribution.
    for (int i = 0; i < N; i++) x[i] = (float)i * 0.3f;
    memcpy(y, x, sizeof y);
    softmax_f32(y, N);

    double sum = 0.0;
    for (int i = 0; i < N; i++) sum += y[i];
    char d[160];
    fmt(d, sizeof d, "sum=%.9f", sum);
    check("softmax_sums_to_one", ref_fabs(sum - 1.0) < 1e-6, d);

    // Denominator first, so both sides share it.
    double denom = softmax_denom(x, N);
    ref_fp maxv = (ref_fp)x[0];
    for (int i = 1; i < N; i++) if ((ref_fp)x[i] > maxv) maxv = (ref_fp)x[i];

    double worst = 0.0;
    for (int i = 0; i < N; i++) {
        double want = (double)(ref_exp((ref_fp)x[i] - maxv) / (ref_fp)denom);
        double e = relerr(y[i], want);
        if (e > worst) worst = e;
    }
    fmt(d, sizeof d, "max_rel_err=%.3e", worst);
    check("softmax_matches_reference", worst < 1e-5, d);

    // Order preservation on increasing input. This is what the hsum8 bug
    // destroyed: uniform output has no order at all.
    int mono = 1;
    for (int i = 1; i < N; i++) if (y[i] <= y[i-1]) { mono = 0; break; }
    check("softmax_order_preserved", mono,
          "strictly increasing for increasing input");

    // Invariance to a constant shift — the defining property, and the reason
    // max-subtraction exists at all.
    float a[16], b[16];
    for (int i = 0; i < 16; i++) a[i] = (float)i * 0.7f - 5.0f;
    memcpy(b, a, sizeof a);
    softmax_f32(a, 16);
    for (int i = 0; i < 16; i++) b[i] += 3.0f;
    softmax_f32(b, 16);
    int diff = 0;
    for (int i = 0; i < 16; i++) if (ref_fabs(a[i] - b[i]) > 1e-5f) diff++;
    fmt(d, sizeof d, "%d/16 differ under +3 shift", diff);
    check("softmax_shift_invariant", diff == 0, d);

    // Extreme input must not overflow or go uniform.
    float big[16], bigout[16];
    for (int i = 0; i < 16; i++) big[i] = (i == 0) ? 100.0f : -100.0f;
    memcpy(bigout, big, sizeof big);
    softmax_f32(bigout, 16);
    check("softmax_extreme_one_hot", ref_fabs(bigout[0] - 1.0f) < 1e-6,
          "softmax([100,-100,...]) = [1,0,...]");
}

// ─── sin / cos ─────────────────────────────────────────────────────────────

static void test_trig(void) {
    printf("sin/cos:\n");

    double worst_s = 0.0, worst_c = 0.0, xs = 0.0, xc = 0.0;
    for (int i = -20000; i <= 20000; i++) {
        double x = (double)i * 0.01;
        double es = ref_fabs((double)speki_sind(x) - (double)ref_sin((ref_fp)x));
        double ec = ref_fabs((double)speki_cosd(x) - (double)ref_cos((ref_fp)x));
        if (es > worst_s) { worst_s = es; xs = x; }
        if (ec > worst_c) { worst_c = ec; xc = x; }
    }
    char d[160];
    fmt(d, sizeof d, "max_abs_err=%.3e at x=%.2f", worst_s, xs);
    check("sin_accuracy", worst_s < 2e-6, d);
    fmt(d, sizeof d, "max_abs_err=%.3e at x=%.2f", worst_c, xc);
    check("cos_accuracy", worst_c < 2e-6, d);

    // Large arguments, where the 2pi reduction matters.
    double big[] = {100.0, 1000.0, 12345.678, 100000.0};
    int bad = 0;
    for (unsigned i = 0; i < sizeof big / sizeof *big; i++) {
        double x = big[i];
        if (ref_fabs((double)speki_sind(x) - (double)ref_sin((ref_fp)x)) > 2e-6) bad++;
        if (ref_fabs((double)speki_cosd(x) - (double)ref_cos((ref_fp)x)) > 2e-6) bad++;
    }
    fmt(d, sizeof d, "%d bad of %zu", bad, 2 * (sizeof big / sizeof *big));
    check("trig_large_args", bad == 0, d);

    // Past the documented limit the result must be NaN, not a wrong number.
    check("trig_arg_limit_is_nan", ref_isnan((double)speki_sind(1e9)),
          "sin(1e9) = NaN");
}

// ─── rope ──────────────────────────────────────────────────────────────────

static void test_rope(void) {
    printf("rope:\n");
    enum { HALF = 32, HD = 64, NPOS = 8 };
    static float cs[NPOS * HALF], sn[NPOS * HALF];
    rope_fill_f32(cs, sn, NPOS, HALF, 10000.0f);

    // Reference angle for (position p, pair i), built from scratch in fp128:
    // p * theta^(-2i/head_dim), with exp, ln, cos and sin all from ref.h. The
    // kernel builds positions by a rotation recurrence instead, so this
    // measures what that recurrence costs rather than restating the formula.
    double worst_c = 0.0, worst_s = 0.0;
    int wp = 0, wi = 0;
    for (int p = 0; p < NPOS; p++) {
        for (int i = 0; i < HALF; i++) {
            ref_fp ang = (ref_fp)p *
                ref_exp(-(ref_fp)(2 * i) * ref_ln(10000.0q) / (ref_fp)HD);
            double ec = relerr(cs[p * HALF + i], (double)ref_cos(ang));
            double es = relerr(sn[p * HALF + i], (double)ref_sin(ang));
            if (ec > worst_c) { worst_c = ec; wp = p; wi = i; }
            if (es > worst_s) worst_s = es;
        }
    }
    char d[200];
    fmt(d, sizeof d, "cos %.2e  sin %.2e  (worst cos at pos %d pair %d)",
        worst_c, worst_s, wp, wi);
    check("rope_table_matches_reference",
          worst_c < 1e-6 && worst_s < 1e-6, d);

    // The rotation itself against fp128. The inputs are exact powers of two,
    // so the error reported is the kernel's, not the test data's.
    float x[HD], y[HD];
    for (int i = 0; i < HALF; i++) {
        x[i]        =  (float)(i + 1) * 0.125f;
        x[HALF + i] = -(float)(i + 1) * 0.25f;
    }
    memcpy(y, x, sizeof x);
    enum { POS = 3 };
    rope_f32(y, 1, HD, cs + POS * HALF, sn + POS * HALF);

    double worst = 0.0;
    int wj = 0;
    for (int i = 0; i < HALF; i++) {
        ref_fp ang = (ref_fp)POS *
            ref_exp(-(ref_fp)(2 * i) * ref_ln(10000.0q) / (ref_fp)HD);
        ref_fp a = (ref_fp)x[i], b = (ref_fp)x[HALF + i];
        ref_fp c = ref_cos(ang), s = ref_sin(ang);
        double wlo = (double)(a * c - b * s);
        double whi = (double)(a * s + b * c);
        double e = relerr(y[i], wlo);
        if (e > worst) { worst = e; wj = i; }
        e = relerr(y[HALF + i], whi);
        if (e > worst) { worst = e; wj = HALF + i; }
    }
    fmt(d, sizeof d, "max_rel_err=%.3e at index %d", worst, wj);
    check("rope_rotation_matches_reference", worst < 2e-6, d);
}

int main(void) {
    printf("speki kernel accuracy (reference = independent fp128 Taylor)\n\n");
    test_exp();
    test_silu();
    test_softmax();
    test_trig();
    test_ln();
    test_rope();
    printf("\n%d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
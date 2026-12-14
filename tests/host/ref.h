// SPDX-License-Identifier: OSL-3.0
// ref.h — an independent, libc-free reference for the values speki computes.
//
// WHY NOT JUST LINK libm AND COMPARE
// ───────────────────────────────────
// It is tempting to use the host's exp() as ground truth. Two problems:
//
//   1. On glibc, -lm IS glibc. speki exists specifically to not depend on a
//      libc, so a test suite that validates speki by calling glibc's exp
//      would be validating it against the very thing it is built to avoid.
//   2. A reference must be INDEPENDENT of the code under test. Our exp uses
//      range reduction plus a degree-7 Horner polynomial in fp64. If the
//      reference used the same method, a shared conceptual error would pass.
//
// So the reference here is deliberately naive and obviously-correct: Taylor
// series in __float128 (x87 80-bit extended, 64-bit mantissa) evaluated term
// by term until the term stops mattering. That is slow and inelegant, which
// is exactly what you want from a reference — no range reduction to get
// subtly wrong, no coefficient table to mistype, no shared assumptions.
//
// __float128 needs libgcc for the few soft-float helpers (__addtf3 etc.).
// Those are compiler support routines, not libc, and they are only linked
// into THIS test binary — the freestanding speki binary never sees them.
//
// Accuracy: fp128 eps is ~1.1e-34, and Taylor at |r| <= 1 converges to well
// under that, so the reference is accurate to roughly 1e-30 relative. That is
// 23 orders of magnitude tighter than the ~1e-7 we are measuring.

#ifndef SPEKI_TEST_REF_H
#define SPEKI_TEST_REF_H

typedef __float128 ref_fp;

// Number of Taylor terms. exp(x) for |x| <= 1 needs ~30 terms for fp128
// precision; we use a generous 60 and stop early once a term is negligible.
#define REF_TERMS 60

// ref_exp — exp(x) by direct Taylor series in extended precision.
//
// Only valid for a modest argument range; callers reduce first.
static ref_fp ref_exp_small(ref_fp x) {
    // Sum term_n = x^n / n!
    ref_fp sum = 1.0q;
    ref_fp term = 1.0q;
    for (int n = 1; n <= REF_TERMS; n++) {
        term *= x / (ref_fp)n;
        ref_fp next = sum + term;
        if (next == sum) break;          // term is below the rounding floor
        sum = next;
    }
    return sum;
}

// ref_ln2 — ln(2) to fp128, via the atanh series.
//
// ln(2) = 2 * atanh(1/3), where atanh(z) = z + z^3/3 + z^5/5 + ...
// z = 1/3 makes the ratio z^2 = 1/9, so each term is 9x smaller than the last:
// 60 terms puts us far below fp128 eps. This is deliberately NOT a hardcoded
// constant — a hardcoded ln2 would be a transcription risk, and computing it
// means the reference shares no constants with mathf.h either.
static ref_fp ref_ln2(void) {
    const ref_fp z = 1.0q / 3.0q;
    const ref_fp z2 = z * z;
    ref_fp term = z;
    ref_fp sum = 0.0q;
    for (int n = 0; n < REF_TERMS; n++) {
        sum += term / (ref_fp)(2 * n + 1);
        term *= z2;
        if (term == 0.0q) break;
    }
    return 2.0q * sum;
}

// ref_exp2i — 2^k by bit pattern, for the reference's own range reduction.
// Independent of speki_exp2i on purpose: same idea, separately written.
//
// __float128 layout (IEEE 128-bit quadruple): 1 sign, 15 exponent bits,
// 112 mantissa bits. The exponent field sits at bits 112..126, biased by
// 16383. It is NOT fp64's layout — an fp64 shift of 52 would be badly wrong
// here, and silently so: it makes 2^k come out as 0 or denormal for positive k
// without erroring.
//
// The normal range is 2^-16382 .. 2^16383. Outside that, scale in two steps.
static ref_fp ref_exp2i(int k) {
    if (k > 16383)  return ref_exp2i(16383)  * ref_exp2i(k - 16383);
    if (k < -16382) return ref_exp2i(-16382) * ref_exp2i(k + 16382);

    union { unsigned __int128 u; ref_fp f; } v;
    v.u = ((unsigned __int128)(unsigned short)(k + 16383)) << 112;
    return v.f;
}

// ref_exp — exp(x) for any x in fp64 range, to ~1e-30 relative.
//
// Range reduction x = k*ln2 + r with |r| <= ln2/2, then Taylor on r. Same
// SHAPE as the implementation, which is unavoidable — but the arithmetic is
// 33 bits wider and there is no polynomial to get wrong, so the two agreeing
// to 1e-7 is real evidence rather than a shared assumption.
static ref_fp ref_exp(ref_fp x) {
    if (x != x) return x;                       // NaN
    const ref_fp LN2 = ref_ln2();
    const ref_fp LOG2E = 1.0q / LN2;

    // Round to nearest integer.
    ref_fp kf = x * LOG2E;
    long k = (long)(kf >= 0 ? kf + 0.5q : kf - 0.5q);

    ref_fp r = x - (ref_fp)k * LN2;
    return ref_exp_small(r) * ref_exp2i((int)k);
}

// ref_exp_f64 — ref_exp narrowed to double, for comparison against fp32 kernels.
static double ref_exp_f64(double x) {
    return (double)ref_exp((ref_fp)x);
}

// ref_ln — natural log, by Newton's method on the reference's own exp.
//
// Deliberately NOT a log series: mathf.h's ln folds the mantissa and sums
// 2*atanh(t). Solving exp(y) - x = 0 instead shares no series coefficients
// with it at all — only the definition of ln as the inverse of exp, and a
// reference that does not share a method is the whole point of this file.
//
// The start value is the textbook coarse estimate: scale x to [0.5, 2), then
// y0 = k*ln2 + (m - 1). Newton doubles the digits per step from there.
static ref_fp ref_ln(ref_fp x) {
    if (x != x) return x;
    if (x <= 0.0q) return 0.0q / 0.0q;   // caller keeps x > 0

    // Keep the original: Newton below solves on the scaled mantissa only, and
    // the k*ln2 term is added back at the end. Folding the term into the start
    // value and then iterating on the mantissa was the first version of this
    // function, and it returned ln(mantissa) -- about 0.02 for 6.7e35, whose
    // true ln is 82.
    ref_fp m = x;
    long k = 0;
    while (m > 2.0q) { m *= 0.5q; k++; }
    while (m < 0.5q) { m *= 2.0q; k--; }

    ref_fp y = m - 1.0q;                 // ln(1+u) ~ u, |u| <= 1
    for (int i = 0; i < 200; i++) {
        ref_fp step = m * ref_exp(-y) - 1.0q;
        y += step;
        if (step == 0.0q) break;
    }
    return (ref_fp)k * ref_ln2() + y;
}

static double ref_ln_f64(double x) { return (double)ref_ln((ref_fp)x); }

// ─── sin / cos ─────────────────────────────────────────────────────────────
//
// Same rule as exp: the reference must not share a method with the code under
// test. mathf.h reduces by 2pi in fp64 and evaluates a Taylor series in fp64.
// This reduces by 2pi in fp128 and evaluates a Taylor series in fp128, with pi
// computed from Machin's formula rather than copied from a constant.

// ref_atan_inv(n) — atan(1/n) by its Taylor series, in fp128.
static ref_fp ref_atan_inv(int n) {
    ref_fp z = 1.0q / (ref_fp)n;
    ref_fp z2 = z * z;
    ref_fp term = z;
    ref_fp sum = 0.0q;
    for (int k = 0; k < 400; k++) {
        ref_fp add = term / (ref_fp)(2 * k + 1);
        sum += (k & 1) ? -add : add;
        term *= z2;
        if (term == 0.0q) break;
    }
    return sum;
}

// ref_pi — Machin: pi = 16*atan(1/5) - 4*atan(1/239).
static ref_fp ref_pi(void) {
    return 16.0q * ref_atan_inv(5) - 4.0q * ref_atan_inv(239);
}

static ref_fp ref_two_pi(void) {
    static ref_fp v;
    static int init;
    if (!init) { v = 2.0q * ref_pi(); init = 1; }
    return v;
}

// ref_sin / ref_cos — reduce by 2pi in fp128, then Taylor.
static ref_fp ref_sin(ref_fp x) {
    if (x != x) return x;
    ref_fp tp = ref_two_pi();
    ref_fp kf = x / tp;
    long k = (long)(kf >= 0 ? kf + 0.5q : kf - 0.5q);
    x -= (ref_fp)k * tp;
    ref_fp x2 = x * x;
    ref_fp term = x;
    ref_fp sum = x;
    for (int n = 1; n < 80; n++) {
        term *= -x2 / (ref_fp)((2 * n) * (2 * n + 1));
        sum += term;
        if (term == 0.0q) break;
    }
    return sum;
}

static ref_fp ref_cos(ref_fp x) {
    if (x != x) return x;
    ref_fp tp = ref_two_pi();
    ref_fp kf = x / tp;
    long k = (long)(kf >= 0 ? kf + 0.5q : kf - 0.5q);
    x -= (ref_fp)k * tp;
    ref_fp x2 = x * x;
    ref_fp term = 1.0q;
    ref_fp sum = 1.0q;
    for (int n = 1; n < 80; n++) {
        term *= -x2 / (ref_fp)((2 * n - 1) * (2 * n));
        sum += term;
        if (term == 0.0q) break;
    }
    return sum;
}

// ─── Small utilities, also libc-free ───────────────────────────────────────

static double ref_fabs(double x) {
    return x < 0.0 ? -x : x;
}

static int ref_isnan(double x) {
    return x != x;
}

// Infinity test without <math.h>: compare against the largest double.
static int ref_isinf(double x) {
    return (x == x) && (x > 1.7976931348623157e308 ||
                        x < -1.7976931348623157e308);
}

#endif // SPEKI_TEST_REF_H
// SPDX-License-Identifier: OSL-3.0
// sycl_gemm.cpp — a custom SYCL GEMM for this machine's iGPU, next to oneMKL.
//
// The runtime itself is freestanding C and stays CPU-only: SYCL and Level Zero
// are shared libraries, and a static freestanding ELF cannot load them. So the
// iGPU lives here, in a hosted tool, and the runtime holds the contract (the
// same C[m,n] = sum_k A[m,k]*B[k,n]) rather than the implementation.
//
// oneMKL is the ceiling in this comparison, not the shipping path. If the
// custom kernel cannot get within reach of it on the prefill shapes, the iGPU
// path is not worth carrying.
//
//   ./tools/gpu/build.sh
//   ./build/sycl_gemm                    # default shapes
//   ./build/sycl_gemm 1024 2048 2048     # one shape
//
// Needs the oneAPI environment: source /opt/intel/oneapi/setvars.sh.

#include <sycl/sycl.hpp>
#include <oneapi/mkl/blas.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int TS = 16;   // work-group tile (both dimensions, in elements)
constexpr int WI = 16;   // work-items per work-group edge (TS/... = 1 row each)
constexpr int TM = TS / WI;   // rows per work-item: 1 at TI=16, TS=16

// tiled_gemm — C[M,N] = A[M,K] * B[K,N], all row-major fp32.
//
// Each work-group computes one TS x TS tile of C. A and B tiles are staged in
// local memory, so the global traffic per tile is 2*TS*TS instead of
// TS*TS*K. That is the whole reason a tiled kernel beats the naive one on a
// bandwidth-limited part like this iGPU.
void tiled_gemm(sycl::queue& q, const float* A, const float* B, float* C,
                int M, int N, int K) {
    sycl::range<2> global((size_t)M, (size_t)N);
    sycl::range<2> local((size_t)TS, (size_t)TS);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> ta(sycl::range<2>(TS, TS), h);
        sycl::local_accessor<float, 2> tb(sycl::range<2>(TS, TS), h);

        h.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> it) {
            const int m = (int)it.get_global_id(0);
            const int n = (int)it.get_global_id(1);
            const int lm = (int)it.get_local_id(0);
            const int ln = (int)it.get_local_id(1);

            // The last tile on each edge is partial unless M, N and K are
            // multiples of TS. Guard the loads and the store rather than
            // leave a shape-dependent overread.
            const bool in_c = (m < M) && (n < N);

            float acc = 0.0f;
            for (int k0 = 0; k0 < K; k0 += TS) {
                // The A tile is indexed [row][k], the B tile [k][col]. Using the
                // same k index for both (ln for A, lm for B) is the whole
                // trick: with one index for both, the B tile is filled with a
                // diagonal and every product is wrong. It still passes any
                // test whose B is constant along n, which is how this hid.
                const int ka = k0 + ln;
                const int kb = k0 + lm;
                ta[lm][ln] = (in_c && ka < K) ? A[m * K + ka] : 0.0f;
                tb[lm][ln] = (kb < K && n < N) ? B[kb * N + n] : 0.0f;
                it.barrier(sycl::access::fence_space::local_space);

                for (int t = 0; t < TS; t++) acc += ta[lm][t] * tb[t][ln];

                it.barrier(sycl::access::fence_space::local_space);
            }
            if (in_c) C[m * N + n] = acc;
        });
    });
}

double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

} // namespace

int main(int argc, char** argv) {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    const auto dev = q.get_device();
    std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    std::printf("max work-group: %zu, local mem: %zu bytes\n",
                dev.get_info<sycl::info::device::max_work_group_size>(),
                dev.get_info<sycl::info::device::local_mem_size>());

    std::vector<std::array<int, 3>> shapes;
    if (argc == 4) {
        shapes.push_back({std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3])});
    } else {
        shapes = {{128, 576, 576}, {128, 1536, 576}, {512, 1536, 1536}, {1024, 2048, 2048}};
    }

    std::printf("\n%14s %12s %12s %10s\n", "shape", "custom", "oneMKL", "ratio");
    for (auto s : shapes) {
        const int M = s[0], N = s[1], K = s[2];
        const size_t sa = (size_t)M * K, sb = (size_t)K * N, sc = (size_t)M * N;

        float* A = sycl::malloc_shared<float>(sa, q);
        float* B = sycl::malloc_shared<float>(sb, q);
        float* C = sycl::malloc_shared<float>(sc, q);
        for (size_t i = 0; i < sa; i++) A[i] = 0.001f * (float)(i % 37);
        for (size_t i = 0; i < sb; i++) B[i] = 0.001f * (float)(i % 41);
        for (size_t i = 0; i < sc; i++) C[i] = 0.0f;
        q.wait();

        double best_custom = 1e9, best_mkl = 1e9;
        for (int r = 0; r < 3; r++) {
            double t0 = now_s();
            tiled_gemm(q, A, B, C, M, N, K);
            q.wait();
            double t1 = now_s();
            if (t1 - t0 < best_custom) best_custom = t1 - t0;
        }

        // oneMKL on a fresh C, same inputs.
        for (size_t i = 0; i < sc; i++) C[i] = 0.0f;
        q.wait();
        for (int r = 0; r < 3; r++) {
            double t0 = now_s();
            oneapi::mkl::blas::row_major::gemm(
                q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
                M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
            q.wait();
            double t1 = now_s();
            if (t1 - t0 < best_mkl) best_mkl = t1 - t0;
        }

        // Agreement: the custom kernel against oneMKL, not against itself.
        float* C2 = sycl::malloc_shared<float>(sc, q);
        for (size_t i = 0; i < sc; i++) { C[i] = 0.0f; C2[i] = 0.0f; }
        q.wait();
        tiled_gemm(q, A, B, C, M, N, K);
        oneapi::mkl::blas::row_major::gemm(
            q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            M, N, K, 1.0f, A, K, B, N, 0.0f, C2, N);
        q.wait();
        double worst = 0.0, scale = 1e-30;
        for (size_t i = 0; i < sc; i++) {
            double d = (double)C[i] - (double)C2[i];
            if (d < 0) d = -d;
            if (d > worst) worst = d;
            double a = (double)C2[i]; if (a < 0) a = -a;
            if (a > scale) scale = a;
        }
        sycl::free(C2, q);

        const double flop = 2.0 * M * N * K;
        char label[64];
        std::snprintf(label, sizeof(label), "%dx%dx%d", M, N, K);
        std::printf("%14s %8.1f GF/s %8.1f GF/s %9.2fx  relerr %.2e\n", label,
                    flop / best_custom / 1e9, flop / best_mkl / 1e9,
                    best_mkl / best_custom, worst / scale);

        sycl::free(A, q); sycl::free(B, q); sycl::free(C, q);
    }
    return 0;
}

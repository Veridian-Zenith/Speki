# oneAPI on this machine

The iGPU is a compute device through oneAPI. This page records what works,
because the setup is not the default one.

## Device

| | |
|---|---|
| GPU | Intel UHD Graphics, 64 EU, 1100 MHz |
| Driver | `xe` (`i915` is loaded but unused) |
| Stack | oneAPI 2026.0, Level Zero 1.18, OpenCL 3.0 NEO 26.44 |
| fp16 | yes |
| Peak | about 1.1 TFLOP/s fp32, 2.2 TFLOP/s fp16 |

## Environment

The variables live in two places, kept in sync:

- `~/.config/fish/config.fish` section 3, with `set -gx`.
- `~/.config/environment.d/90-gpu.conf`, for systemd user services and GUI apps.

`ONEAPI_DEVICE_SELECTOR` and `OCL_ICD_FILENAMES` matter. Without the ICD pin,
rusticl is also loaded and reports the GPU as 4 CUs at 400 MHz with no fp16.

oneAPI is only on `PATH` after `source /opt/intel/oneapi/setvars.sh`. The fish
function `oneapi` does the same thing for an interactive shell.

## Building a SYCL program

```sh
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 app.cpp \
  -L/opt/intel/oneapi/mkl/2026.0/lib -Wl,-rpath,/opt/intel/oneapi/mkl/2026.0/lib \
  -lmkl_sycl_blas -lmkl_intel_lp64 -lmkl_sequential -lmkl_core \
  -lsycl -lOpenCL -lpthread -lm -ldl
```

`-lmkl_sequential` is required. Without a threading layer the link fails with
undefined `mkl_pds_*` and `mkl_blas_lp64_*` symbols from `libmkl_core.so`.

## Measured

| | CPU | iGPU |
|---|---|---|
| fp32 GEMM 1024³ | 396 GFLOP/s (oneMKL, 8 threads) | 396 GFLOP/s (oneMKL) |
| fp32 GEMM 1024×2048×2048 | 854 GFLOP/s (oneMKL) | 854 GFLOP/s (oneMKL) |
| fp16 GEMM 1024×2048×2048 | 35 GFLOP/s (`gemm_f16_f32`) | 854 GFLOP/s (oneMKL fp32) |
| fp16 GEMV 4096² | 13.4 GB/s (`gemv_f16_f32`) | 24.3 GB/s (oneMKL) |
| Read bandwidth | 25.7 GB/s (8 threads) | 37.9 GB/s |

oneMKL is used here to measure the ceiling. The runtime uses its own kernels.
The two `gemm_f16_f32` / `gemv_f16_f32` rows are single-threaded and come from
`./build/speki_kernels_bench`; the earlier 7 GFLOP/s and 0.8 GB/s figures were
the same kernels before register tiling and the packed B panel.

## Custom SYCL GEMM vs oneMKL

`tools/gpu/sycl_gemm.cpp` is a tiled FP32 GEMM in SYCL: a 16×16 work-group
tile, both operands staged in local memory, 256 work-items per group.
`./tools/gpu/build.sh` builds it; it compares itself to oneMKL on the same
queue and checks the result against oneMKL at the same time.

| shape | custom | oneMKL | ratio | rel. error |
|---|---|---|---|---|
| 128×576×576 | 29 GFLOP/s | 93 GFLOP/s | 0.31× | 0 |
| 128×1536×576 | 34 | 338 | 0.10× | 0 |
| 512×1536×1536 | 97 | 696 | 0.14× | 1.3e-6 |
| 1024×2048×2048 | 88 | 816 | 0.11× | 2.2e-6 |

The relative error is against oneMKL, so those two numbers differ only by
accumulation order — the kernel is right, not approximately right.

At 16×16 the tile does 16 flops per work-item per k step. That is nowhere near
oneMKL, and a 64×64 tile with a 4×4 micro-tile per item measured 5× SLOWER
(19 GFLOP/s), so the simple fix does not work on this part: the local-memory
layout and the per-item register block need work before the GPU path earns its
place. A second finding is that at 128×576×576 the CPU kernel (46 GFLOP/s) is
still faster than the iGPU kernel (29), so the crossover to the GPU only
happens on the larger shapes.

## Caveat

`xe` on Alder Lake is experimental. Level Zero has no device-loss detection:
if the kernel driver resets the engine, a SYCL wait can hang forever. Keep the
GPU off the critical path.

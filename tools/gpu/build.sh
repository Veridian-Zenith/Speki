#!/bin/sh
# SPDX-License-Identifier: OSL-3.0
# build.sh — build the hosted iGPU tools.
#
# Kept out of the CMake build on purpose: this needs icpx with SYCL and the
# oneMKL shared libraries, while the main target is a freestanding C binary
# that must not link either. Mixing them into one build graph would make
# `cmake --build` fail on any machine without oneAPI.
#
#   ./tools/gpu/build.sh
#
# Output lands in build/ next to the freestanding binary.

set -e
cd "$(dirname "$0")/../.."

if ! command -v icpx >/dev/null 2>&1; then
  echo "icpx not found. Run: source /opt/intel/oneapi/setvars.sh" >&2
  exit 1
fi

mkdir -p build

MKL_LIB=${MKL_LIB:-/opt/intel/oneapi/mkl/2026.0/lib}

icpx -fsycl -O3 -std=c++17 \
  tools/gpu/sycl_gemm.cpp \
  -o build/sycl_gemm \
  -L"$MKL_LIB" -Wl,-rpath,"$MKL_LIB" \
  -lmkl_sycl_blas -lmkl_intel_lp64 -lmkl_sequential -lmkl_core \
  -lsycl -lOpenCL -lpthread -lm -ldl

echo "built build/sycl_gemm"

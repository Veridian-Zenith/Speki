# Changelog

Notable changes to speki. Format loosely follows Keep a Changelog; the project
is pre-1.0 and milestones are used loosely, so dates and headings are the
useful part.

## Unreleased

### Added

- `gemv_f16_f32`: FP16 weights, FP32 vector, four rows per register block.
  0.8 → 22-27 GB/s at 576² to 4096² (the chip reads 25.7 GB/s with eight
  threads). This is the decode path, where time per token is time to read the
  weights.
- `tools/bench/kernels_bench.c` and the `speki_kernels_bench` target: GB/s for
  gemv, GFLOP/s for gemm, at the SmolLM2 shapes and at 4096²/8192².
- `tools/gpu/sycl_gemm.cpp` and `tools/gpu/build.sh`: a tiled FP32 SYCL GEMM
  built against oneMKL and checked against it. Separated from the CMake build
  because the main target is freestanding and must not link SYCL.
- `docs/oneapi.md`: device, environment, working oneMKL link line and the
  measured CPU vs iGPU numbers.
- Tests for `gemv_f16_f32` (4×8 exact, 5×13 ragged) and for `gemm_f16_f32`
  with K longer than the K block (8×32×300) and ragged on all three axes
  (5×17×300).
- `rope_fill_f32` and `rope_f32`: rotary position embedding with the Llama
  pairing `(x[i], x[i + head_dim/2])`, which is what SmolLM2 uses. The table
  is built once per sequence; positions come from a rotation recurrence in
  fp64 instead of one cos/sin per pair per position. Against the fp128
  reference the table is within 6.8e-8 and a rotated pair within 1.3e-7, one
  fp32 ulp.
- `speki_lnd` in `mathf.h`: fp64 ln by mantissa folding plus an atanh series,
  accurate to one fp64 ulp over the whole range including subnormals. rope
  needs it to derive its frequency sequence; without ln there is no way to
  get the (head_dim/2)-th root of theta except a hard-coded table.
- The bench covers rope (table build and per-position apply separately, since
  only the apply scales with prefill length).
- `mul_f32`: `y[i] *= x[i]`, the SwiGLU combine that follows `silu_f32` in
  place on the gate buffer.
- `weights.h`: the flat weight file the forward pass will read. A 24-byte
  header, 96-byte entries (name, dims, dtype, offset) and a 32-byte-aligned
  payload, all little-endian. `weights_open` mmaps the file read-only, so the
  model is never copied; `parse_weights` checks every entry against the file
  size before anything reads it. `tests/host/weights_test.c` proves the reader
  accepts a good file and rejects thirteen kinds of broken one.
- `tools/convert/safetensors_to_speki.py`: rewrites safetensors (F32, F16 or
  BF16) into that file. `--self-test` builds a synthetic safetensors file,
  converts it and checks the result byte for byte, so the converter is tested
  without a download.
- The weight file carries the model config: layers, hidden, heads, KV heads,
  head dimension, intermediate size, vocab, rope theta, RMS epsilon, max
  positions, and whether the embeddings are tied to `lm_head`. The runtime has
  no per-model constants, which is what the custom model needs.
- `tools/inspect/weights_dump.c` and the `speki_weights_dump` target: prints
  the config and every tensor of a `.spekiw` file through the runtime's own
  header.
- First real conversion: SmolLM2-135M, 272 tensors, 134.5M params, 257 MiB in
  1.6 s. The reader accepts it, the config comes out as 30 layers, hidden 576,
  9 heads x 64, 3 KV heads, vocab 49152, rope theta 100000, tied embeddings,
  and all 272 tensors match the source after the BF16 to FP16 conversion.
  Note the theta: the model card's 100000 is not the 10000 every example
  uses, which is why it is read from the config instead of assumed.

### Changed

- The converter is C now (`tools/convert/safetensors_to_speki.c`) and the Python
  script is gone. It links the runtime's own `weights.h` and `f16c.h`, so the
  writer and the reader share one definition of every field and one rounding
  mode. It carries the smallest JSON reader that a safetensors header and a
  config.json need, about 120 lines, instead of a language runtime and numpy.
  Both model files convert byte for byte identically to the Python output, so
  the change is verified rather than assumed. It also fixes a BF16 element
  size: 2 bytes, not 4.
- **The target is an encoder, not a chat model.** One pass over a fixed-length
  input, then a pooled vector: no KV cache, no sampling, no tokenizer in the
  runtime. `docs/model.md` is rewritten around that. The decoder design
  (24 layers, ALiBi, ReLU²) is no longer the target; its kernels stay because
  they are tested.
- `layernorm_f32`: mean, variance, gamma and beta, eps inside the square root
  as BERT defines it. The encoder path needs it; RMSNorm was the decoder's.
- `pos_kind` gains 3 = learned absolute positions, and a flags bit for
  bidirectional attention. Between them, a BERT-family file or a causal
  decoder file both parse and both describe how to run themselves.
- The converter maps BERT configs: `layer_norm_eps` fills the norm epsilon,
  `position_embedding_type: absolute` becomes learned positions, and
  `model_type: bert` sets the bidirectional flag. Integer tensors in a
  checkpoint (BERT stores `embeddings.position_ids` as int64) are skipped and
  named, not silently dropped.
- Second real conversion: all-MiniLM-L6-v2, 103 tensors, 22.7M params, 43.3 MiB
  in FP16. The reader reports 6 layers, hidden 384, 12 heads x 32, learned
  positions, bidirectional attention, eps 1e-12.
- The target architecture is decided and written down in `docs/model.md`:
  24 layers, hidden 768, 12 heads of 64, plain multi-head attention, squared
  ReLU MLP, ALiBi, 8192-token vocab, tied embeddings, 138M parameters. The
  runtime already runs a rope file and an ALiBi file through the same code, so
  SmolLM2-135M remains usable as a test bed while the custom model is built.
- `gemm_f16_f32` rewritten from one row × 8 columns in place to a 4×16
  register tile with a packed B panel and a 256-element K block. B is
  row-major, so the old loop read 32 bytes per 2 KB row: a new page every k
  step, and no prefetch could follow it. 7 → 46 GFLOP/s at 128×576×576, 35 at
  1024×2048×2048, single thread.
- `mathf.h` sin/cos use the correct π/2 octant fold; `tensor_offset` uses
  `stride_b`; `tensor_munmap` only unmaps tensors that were mapped.
- GPU environment variables are global (`environment.d` and `set -gx`), not
  only in one fish session.
- `alibi_slopes_f32` and `alibi_bias_f32`: the whole position signal as one
  add per attention score, `score += slope[h] * (key - query)`, with the
  standard 2^(-8(h+1)/H) slopes stored negative. No table, no per-element
  multiply, no rope rotation.
- `relu_sq_f32`: `max(x,0)^2`, the MLP activation. Two weight matrices per MLP
  instead of SwiGLU's three, and no `exp` in the hot loop.
- The weight config gains `pos_kind` (0 rope, 1 ALiBi, 2 none) in the field
  that was reserved, so the format version did not change and old files still
  parse. A rope file with `rope_theta <= 0` is rejected; ALiBi ignores the
  field.
- The build has no warnings left: the unused dot products in `kernels.h` are
  `static inline`, and the host suite no longer sizes static arrays from a
  `const int`, which is a static VLA and a GNU extension.

### Known limitations (added)

- The custom SYCL GEMM is 0.10-0.31× oneMKL (88 GFLOP/s against 816 at
  1024×2048×2048) and correct to 2.2e-6 against it. At 128×576×576 the CPU
  kernel is faster than the iGPU kernel, so the GPU path does not pay off on
  the smallest prefill shape yet.

## 2026-10-02

### Added

- `mathf.h`: libm-free `exp`, scalar and 8-wide AVX2. Range reduction and
  polynomial run in fp64 with a single rounding to fp32, giving ~1 ulp of fp32
  with no coefficient tables and no lookup tables. Measured exact
  (`max_rel_err = 0.000e+00`) against an independent `__float128` reference.
- `tests/host/ref.h`: an independent reference for the accuracy suite. A Taylor
  series in `__float128` with its own `ln(2)`, sharing neither libc nor
  `mathf.h`'s method. The suite links no C library.
- `tests/host/kernels_accuracy.c`: 15 numerical checks against that reference.
- CMake build with presets (`dev`, `release`, `portable`, `native`, `asan`).
  Every toolchain knob is a cache variable readable from the environment.
- `cmake/SpekiFlags.cmake`: flag policy with the reasoning for each flag.
- `.clang-tidy` and a CI `tidy` gate.
- CI: build + freestanding verification, host accuracy, clang-tidy,
  release-size. `.github/dependabot.yml` for actions and submodules.
- `.github/actions/setup-llvm`: installs a current clang from apt.llvm.org with
  a pinned key fingerprint, because the runner image ships only clang 16-18.
- `README.md`, `docs/architecture.md`, `CMakePresets.md`, `CONTRIBUTING.md`,
  `SECURITY.md`, `CODE_OF_CONDUCT.md`.
- `README.md` roadmap, stating the bottom-up order and that the model comes
  last.

### Fixed

- `crt0.c` exited 0 unconditionally, so no kernel test had ever failed a
  build. Now exits 1, and `kernels_test_main` returns its failure count.
- `softmax_f32` called `hsum8` where it needed `hmax8`, computing the row sum
  as the maximum (27.6 where the true max was 4.5). Every output saturated and
  the row went uniform.
- `silu_f32` and `softmax_f32` evaluated their polynomial as `y^k*poly + c_k`
  instead of Horner's `poly*y + c_k`, a different expression which returned
  negative values where the result is positive (at `x = 3.5`: -5.4259 against a
  true 3.3974).
- `f16_to_f32` cast the bit pattern to `__fp16` before `_cvtsh_ss`, which is a
  value conversion rather than a bit reinterpretation. Every fp16 to fp32
  promotion was wrong, silently corrupting `gemm_f16_f32` inputs.
- `raw_syscalls.h` defined `struct timespec` unconditionally, colliding with
  glibc in hosted builds.
- Test bugs that hid the above: an `unsigned` underflow in the silu input
  range, a reference `exp` using fp64's exponent layout for fp128, a
  `f16c_roundtrip_pi` tolerance tighter than correct round-to-nearest, and
  `(fp32)(i - 8)` where `(i32)i - 8` was meant.

### Changed

- Kernels now use `mathf.h` rather than per-kernel polynomial approximations.
- The freestanding suite checks structural properties instead of comparing
  against a Taylor series, which diverged past `|x| ~ 2` and could not have
  validated the kernels it was meant to check.
- The C dialect is detected, not hardcoded: the build requires C26 (`-std=c2y`)
  and fails with an actionable message rather than silently downgrading.
  `0o` literals need clang 21+; the open() flags are hex for that reason.
- `SPEKI_ARCH` defaults to `native` for local work. CI and `release` set it
  explicitly to `haswell`, because `native` on a build machine means whatever
  CPU the runner happens to be. Validated at configure time by
  `speki_validate_arch()`.
- Removed `justfile`; cmake and ctest cover the same ground.

### Known limitations

- **AVX2 is required and there is no SSE fallback.** Every kernel is
  hand-written AVX2/FMA/F16C, so an older `-march` fails to compile rather
  than running slower. `haswell` is the floor today.
- `layernorm_f32`, `gelu_f32`, `rope_f32`, `attention_f16_f32` and
  `raw_blas.h` are referenced in comments but do not exist.
- No tokenizer, weight loading, forward pass or generation loop.
- `tools/quantize/` and `corpus/` are empty, so kernels are validated on
  synthetic inputs rather than real activation distributions.
- x86-64 only. Nothing in the design is x86-specific except the ISA choices,
  but nothing has been ported.
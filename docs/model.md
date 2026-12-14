# The model

This is the architecture the runtime is being built for. It is not a copy of a
current model family, and each choice below has a measured reason. SmolLM2-135M
stays in the tree as a test bed for rope and for the weight path, not as the
target.

The goal is the best model this chip can run fast. On a bandwidth-bound
decoder those pull against each other, so the rule is: every operation that is
removed buys parameters at the same speed.

## What the machine allows

Measured on the i3-1215U, single thread:

| quantity | value |
|---|---|
| weight read (gemv) | 22–27 GB/s |
| matmul (gemm, 128x576x576) | 46 GFLOP/s |
| L3 | 10 MB |
| RAM | 16 GB |

Decode time = weight bytes / bandwidth. Prefill time = 2 × params × tokens /
that FLOP rate. Both numbers are estimates on the current machine; treat them
as the right order of magnitude, not gospel. Their ratio is what matters.

| params | fp16 bytes | decode | prefill, 128 tokens |
|---|---|---|---|
| 18M | 36 MB | 1.5 ms, ~650 tok/s | 100 ms |
| 60M | 120 MB | 5 ms, ~200 tok/s | 330 ms |
| 138M | 277 MB | 11 ms, ~90 tok/s | 770 ms |
| 138M int8 | 138 MB | 5.5 ms, ~180 tok/s | 770 ms |

## The shape

138M parameters, twelve attention heads of width 64:

| field | value |
|---|---|
| layers | 24 |
| hidden | 768 |
| heads | 12 × 64, plain multi-head (no GQA) |
| MLP | 2048, `relu_sq` |
| vocab | 8192, embeddings tied to `lm_head` |
| position | ALiBi, per-head slope, no table |
| norm | RMSNorm, gamma folded into the next matmul |

Per layer: 4×768² = 2.36M in attention plus 2×768×2048 = 3.15M in the MLP, so
5.51M. Twenty-four layers is 132.1M, plus a 6.29M embedding. Total 138.4M.

## Why each choice

**ALiBi instead of rope.** The whole position signal becomes one add per
attention score: `score += slope[h] * (key - query)`, with a negative slope per
head so distant keys lose score. Rope rotates every Q and K element in every
layer and needs a sin/cos table per sequence. ALiBi also extrapolates to longer
contexts better, which matters when the training data is short.

**Squared ReLU instead of SwiGLU.** SwiGLU is three matrices and an `exp` per
element. `max(x,0)^2` is two matrices and one `max`. That is a third fewer MLP
weights, spent on more layers, and no transcendental in the hot loop.

**Plain multi-head attention instead of GQA.** GQA exists to shrink the KV
cache. At 12 heads × 64 × 24 layers the cache is 2 × 12 × 64 × 24 × 4 bytes per
token, about 150 KB at 2048 positions, so there is nothing to save and one less
index calculation to get wrong.

**8192-token vocab instead of 49152.** SmolLM2 spends 28M parameters, 21% of
the model, on its embedding, and the output projection reads it on every token.
An 8k vocab costs 6.3M. The tokenizer gets more work per token, which is the
trade.

**Tied embeddings.** One matrix, read once, used twice.

**Fold constant scaling into the weights.** `1/sqrt(head_dim)` belongs in the Q
weights, and each RMSNorm gamma belongs in the matmul that follows it. The
converter does that once; the runtime never multiplies by either.

**KV cache in FP16.** Half the bytes of FP32, and attention is a dot product
where FP16 inputs are already what the kernels consume.

## Budget at these numbers

- Decode: 277 MB / 25 GB/s = 11 ms per token, about 90 tokens per second.
- With int8 weights: 138 MB, about 180 tokens per second. That is where the
  next factor of two comes from, and it is worth more than any kernel tweak.
- Prefill of 128 tokens: 35.4 GFLOP at 46 GFLOP/s, about 0.8 s. This is the
  slow part, and the iGPU becomes interesting here rather than for decode.

## Training

A custom architecture means training it. The practical route:

1. Train a small version (12–18M) to prove the code, the data pipeline and the
   tokenizer.
2. Distill from a strong teacher. SmolLM2-135M is already in the tree and can
   be the first teacher; its logits are what the forward pass is checked
   against anyway.
3. Scale to 138M only once the small one works end to end.

Training compute, not architecture, is what decides quality. The architecture
choices above buy maybe 5–10% at a fixed size. Data and tokens buy the rest.

## What the runtime still needs

- `attention_f32`: QK^T, ALiBi bias, causal mask, softmax, weighted sum, with an
  FP16 KV cache.
- The forward pass: embedding lookup, RMSNorm, QKV, attention, MLP, residual,
  final norm, logits.
- The KV cache and the token loop.
- int8 weights with per-channel scales, in the kernels and the format.

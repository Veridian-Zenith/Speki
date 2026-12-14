# The model

The runtime runs an **encoder**: one pass over a fixed-length input, then a
pooled vector out. Not a chat model. There is no KV cache, no sampling loop and
no generation, so the whole binary can be shaped to one workload.

## Why an encoder

- One pass, one shape. The kernels can be tuned for a known token count
  instead of a range.
- No cache growth, so memory per input is fixed.
- No tokenizer in the runtime: token IDs come in, a vector comes out.
- The output is small, so nothing is read back per token.

## What runs now: all-MiniLM-L6-v2

A pretrained encoder first, so the runtime has something real to match before
any training happens. It is 22.7M parameters:

| field | value |
|---|---|
| layers | 6 |
| hidden | 384 |
| heads | 12 × 32, plain multi-head |
| MLP | 1536, GELU |
| vocab | 30522 |
| position | learned absolute table (512 entries) |
| norm | LayerNorm, gamma + beta, eps 1e-12 |
| attention | bidirectional, no causal mask |
| output | mean pool over tokens, 384-d vector |

The file in the tree is `build/models/minilm-l6/model.spekiw`, 103 tensors,
43.3 MiB in FP16. Its config is read from the file, so nothing here is compiled
into the runtime.

## Cost on this machine

Measured single-thread: 46 GFLOP/s in gemm, 22–27 GB/s reading weights.

Per token the model does 2 × 10.6M = 21.2 MFLOP, because the 11.7M-parameter
embedding is only read at the rows the token IDs select. Pretrained estimates:

| input tokens | GFLOP | time, 1 thread | time, 4 threads |
|---|---|---|---|
| 16 | 0.34 | 7 ms | ~2 ms |
| 32 | 0.68 | 15 ms | ~4 ms |
| 128 | 2.7 | 59 ms | ~15 ms |

The weights are 21 MB once the embedding is excluded, so one pass has a floor
of about 0.85 ms just to read them. At 32 tokens the work is compute-bound,
which is where more threads pay.

## What the runtime still needs

- Embedding lookup: word + position + token type, summed. The token type table
  is 2 rows and is all zeros for a single sentence.
- `gelu_f32`. BERT uses the exact GELU (erf), not the tanh approximation, so
  the kernel needs an erf. That is the next math piece.
- Bidirectional attention: QK^T, scale, padding mask, softmax, weighted sum.
  No causal mask, no rope, no ALiBi.
- Mean pooling over the token axis, then optional L2 normalize.
- The forward pass and a reference to compare against.

## The custom model, later

Same shape, trained on your own data, with the pieces that make it cheaper:

- `relu_sq` instead of GELU: two MLP matrices instead of three, and no `exp`.
- 8k vocab instead of 30k, which cuts the embedding from 11.7M to 3.1M
  parameters. The tokenizer gets more work per token, in exchange.
- ALiBi or learned positions; both are already supported by the config.

The decoder design that was drafted earlier (24 layers, ALiBi, ReLU², 138M) is
no longer the target. The ALiBi and rope kernels stay because they are tested
and a decoder is still possible later.

## What is measured, and what is estimated

The 46 GFLOP/s and 22–27 GB/s figures are measured. Every time in the table
above is estimated from them, not measured on a running model: there is no
forward pass yet.

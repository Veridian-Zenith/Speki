// SPDX-License-Identifier: OSL-3.0
// weights_test.c — the flat weight format: parse it, look tensors up, and
// reject every broken file the parser claims to reject.
//
// The reject cases are the point. A parser that accepts a truncated file is
// worse than no parser: the forward pass then reads past the mapping and the
// fault looks like a kernel bug, hundreds of lines away from this header.

#include "runtime/runtime/weights.h"
#include "runtime/runtime/f16c.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int checks, failures;

static void check(const char* name, int ok, const char* detail) {
    printf("  %s  %-32s %s\n", ok ? "PASS" : "FAIL", name,
           detail ? detail : "");
    checks++;
    if (!ok) failures++;
}

// ─── fixture ───────────────────────────────────────────────────────────────
//
// Three tensors, one of each kind the runtime reads:
//   [0] "model.norm.weight"                     1D 4 x F32
//   [1] "model.layers.0.self_attn.q_proj.weight" 2D 2x3 x F16
//   [2] "tiny"                                  2D 2x2 x F32
//
// Data offsets are 0, 16 and 32 from data_off, so the second tensor is not
// 32-byte aligned on purpose: the kernels use unaligned loads and the parser
// must not assume otherwise.

enum { NT = 3 };
#define FIX_DATA_OFF 312u                     // 24 + 3*96
#define FIX_BYTES    (FIX_DATA_OFF + 48u)     // last tensor ends at 48

static void put_u32(u8* p, u32 v) {
    p[0] = (u8)(v & 0xFF);
    p[1] = (u8)((v >> 8) & 0xFF);
    p[2] = (u8)((v >> 16) & 0xFF);
    p[3] = (u8)((v >> 24) & 0xFF);
}

static void put_u64(u8* p, u64 v) {
    put_u32(p, (u32)(v & 0xFFFFFFFFu));
    put_u32(p + 4, (u32)(v >> 32));
}

static void put_tensor(u8* e, u64 off, u32 n_elems, u32 ndim,
                       const u32* dims, u8 dtype, const char* name) {
    put_u64(e, off);
    put_u32(e + 8, n_elems);
    for (u32 d = 0; d < 4; d++) put_u32(e + 12 + 4 * d, d < ndim ? dims[d] : 0);
    e[28] = (u8)ndim;
    e[29] = dtype;
    e[30] = 0;
    e[31] = 0;
    memset(e + 32, 0, SPEKI_W_NAME_BYTES);
    strncpy((char*)e + 32, name, SPEKI_W_NAME_BYTES - 1);
}

static u64 build(u8* b) {
    memset(b, 0, FIX_BYTES);
    memcpy(b, "SPEKIW01", 8);
    put_u32(b + 8, 1);                       // version
    put_u32(b + 12, NT);
    put_u64(b + 16, FIX_DATA_OFF);

    const u32 d0[1] = {4};
    const u32 d1[2] = {2, 3};
    const u32 d2[2] = {2, 2};
    put_tensor(b + 24 + 0 * 96,  0, 4, 1, d0, DT_F32, "model.norm.weight");
    put_tensor(b + 24 + 1 * 96, 16, 6, 2, d1, DT_F16,
               "model.layers.0.self_attn.q_proj.weight");
    put_tensor(b + 24 + 2 * 96, 32, 4, 2, d2, DT_F32, "tiny");

    fp32* f = (fp32*)(b + FIX_DATA_OFF);
    f[0] = 1.0f; f[1] = -2.5f; f[2] = 3.25f; f[3] = 0.5f;

    fp16* h = (fp16*)(b + FIX_DATA_OFF + 16);
    for (int i = 0; i < 6; i++) h[i] = f32_to_f16((fp32)i * 0.5f - 1.0f);

    fp32* g = (fp32*)(b + FIX_DATA_OFF + 32);
    for (int i = 0; i < 4; i++) g[i] = (fp32)(i + 1) * 0.125f;

    return FIX_BYTES;
}

int main(void) {
    printf("speki weight format (24-byte header, 96-byte entries)\n\n");

    _Alignas(32) static u8 buf[512];
    _Alignas(32) static u8 bad[512];
    const u64 n = build(buf);

    WeightSet ws;
    int rc = parse_weights(buf, n, &ws);
    char d[128];

    printf("accept:\n");
    check("parse_ok", rc == SPEKI_W_OK, weights_strerror(rc));
    check("n_tensors", ws.n_tensors == NT, "3");
    check("data_off", ws.data_off == FIX_DATA_OFF, "312");
    check("find_first", weights_find(&ws, "model.norm.weight") == 0, "");
    check("find_middle",
          weights_find(&ws, "model.layers.0.self_attn.q_proj.weight") == 1, "");
    check("find_missing", weights_find(&ws, "model.nope") == -1, "");
    // A longer name that starts with "tiny" must not match "tiny".
    check("find_prefix_is_not_match", weights_find(&ws, "tiny.two") == -1, "");

    Weight w;
    check("get_f16", weights_get(&ws, 1, &w) == SPEKI_W_OK, "");
    snprintf(d, sizeof d, "ndim=%u dims=%ux%u n=%u", w.ndim, w.dim[0], w.dim[1],
             w.n_elems);
    check("shape_2x3", w.ndim == 2 && w.dim[0] == 2 && w.dim[1] == 3 &&
                       w.dim[2] == 0 && w.n_elems == 6, d);
    check("dtype_f16", w.dtype == DT_F16, "F16");

    const fp16* h = weights_f16(&w);
    const fp32* h32 = weights_f32(&w);
    // f32 values are (i*0.5 - 1) for i in 0..5: -1.0 .. 1.5, exact in f16.
    check("f16_values", h && f16_to_f32(h[0]) == -1.0f &&
                        f16_to_f32(h[5]) == 1.5f, "-1.0 .. 1.5");
    // The typed accessors must refuse the wrong dtype instead of handing back
    // a pointer and letting the caller read FP32 pairs as two FP16 values.
    check("f32_view_rejects_f16", h32 == (const fp32*)0, "NULL");

    // "tiny" holds (i + 1) * 0.125 for i in 0..3, so [3] is 4 * 0.125.
    check("get_f32", weights_get(&ws, 2, &w) == SPEKI_W_OK &&
                     weights_f32(&w)[3] == 0.5f, "");

    printf("\nreject:\n");
    memset(bad, 0, sizeof bad);

#define FRESH() do { memcpy(bad, buf, (size_t)n); } while (0)
    WeightSet s2;

    FRESH();
    check("short_header", parse_weights(bad, 12, &s2) == SPEKI_W_ESIZE,
          "12 bytes");

    FRESH(); bad[3] = 'X';
    check("bad_magic", parse_weights(bad, n, &s2) == SPEKI_W_EMAGIC, "");

    FRESH(); put_u32(bad + 8, 2);
    check("bad_version", parse_weights(bad, n, &s2) == SPEKI_W_EVERSION, "2");

    FRESH(); put_u32(bad + 12, 0);
    check("zero_tensors", parse_weights(bad, n, &s2) == SPEKI_W_ECOUNT, "0");

    FRESH(); put_u32(bad + 12, 100000u);
    check("table_does_not_fit", parse_weights(bad, n, &s2) == SPEKI_W_ECOUNT,
          "100000 entries");

    FRESH(); put_u64(bad + 16, 8);
    check("data_off_inside_table", parse_weights(bad, n, &s2) == SPEKI_W_EDATAOFF,
          "8 < 312");

    FRESH(); put_u64(bad + 16, n + 1);
    check("data_off_past_end", parse_weights(bad, n, &s2) == SPEKI_W_EDATAOFF, "");

    FRESH(); put_u64(bad + 24, n);
    check("tensor_past_end", parse_weights(bad, n, &s2) == SPEKI_W_EOFF, "");

    FRESH(); bad[24 + 29] = 9;
    check("bad_dtype", parse_weights(bad, n, &s2) == SPEKI_W_EDTYPE, "9");

    FRESH(); bad[24 + 28] = 0;
    check("rank_zero", parse_weights(bad, n, &s2) == SPEKI_W_ESHAPE, "");

    FRESH(); put_u32(bad + 24 + 8, 5);       // 5 elements, dims say 4
    check("n_elems_mismatch", parse_weights(bad, n, &s2) == SPEKI_W_ESHAPE,
          "5 vs 4");

    FRESH(); memset(bad + 24 + 32, 'A', SPEKI_W_NAME_BYTES);
    check("name_without_nul", parse_weights(bad, n, &s2) == SPEKI_W_ENAME,
          "64 x 'A'");

    FRESH(); bad[24 + 32] = 0;
    check("empty_name", parse_weights(bad, n, &s2) == SPEKI_W_ENAME, "");

    printf("\nfile:\n");
    char path[] = "/tmp/speki_weights_XXXXXX";
    int fd = mkstemp(path);
    check("mkstemp", fd >= 0, path);

    if (fd >= 0) {
        ssize_t wr = write(fd, buf, (size_t)n);
        close(fd);
        check("write_fixture", wr == (ssize_t)n, "360 bytes");

        WeightSet fs;
        int orc = weights_open(path, &fs);
        check("open_ok", orc == SPEKI_W_OK, weights_strerror(orc));
        check("open_count", fs.n_tensors == NT, "");
        check("open_map_len", fs.map_len == 4096, "one page");

        Weight ow;
        check("open_find",
              weights_find_weight(&fs, "tiny", &ow) == SPEKI_W_OK &&
              weights_f32(&ow)[0] == 0.125f, "");

        weights_close(&fs);
        check("close_zeroes", fs.base == 0 && fs.map_len == 0 && fs.n_tensors == 0,
              "");

        unlink(path);
    }

    WeightSet ms;
    check("missing_file", weights_open("/nonexistent/speki.spekiw", &ms) ==
                          SPEKI_W_EIO, "");

    printf("\n%d checks, %d failures\n", checks, failures);
    return failures;
}

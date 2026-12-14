// SPDX-License-Identifier: OSL-3.0
// weights.h — the flat FP16 weight file, and the reader for it.
//
// WHY A CUSTOM FORMAT
// -------------------
// The runtime is freestanding: no libc, no JSON parser, no zlib, and no
// allocator that wants a second 270 MB copy of the model in RAM. safetensors
// is a good interchange format and a bad runtime format, because its header is
// JSON and its tensor offsets are absolute in the file. tools/convert rewrites
// it once on the host; the runtime mmaps the result and scans the entry table.
//
// LAYOUT (all integers little-endian)
// -----------------------------------
//   header, 24 bytes
//     0   u8   magic[8]    "SPEKIW01"
//     8   u32  version     1
//     12  u32  n_tensors
//     16  u64  data_off    absolute file offset of the tensor data
//
//   model config, 48 bytes. The file describes its own shape, so the runtime
//   has no SmolLM2 constants in it: point it at another model and it runs.
//     24  u32  n_layers
//     28  u32  hidden
//     32  u32  n_heads
//     36  u32  n_kv_heads   equal to n_heads without grouped-query attention
//     40  u32  head_dim
//     44  u32  intermediate
//     48  u32  vocab
//     52  u32  flags        bit 0: tied embeddings, bit 1: bidirectional
//     56  f32  rope_theta
//     60  f32  rms_eps
//     64  u32  n_pos_max
//     68  u32  pos_kind     0 rope, 1 ALiBi, 2 none, 3 learned absolute
//
//   n_tensors entries, 96 bytes each
//     0   u64  off         offset of this tensor from data_off
//     8   u32  n_elems     product of dims
//     12  u32  dim[4]      dims, most significant first; entries past ndim = 0
//     28  u8   ndim        1..4
//     29  u8   dtype       DType from tensor.h (0 = F32, 1 = F16)
//     30  u8   pad[2]      zero
//     32  char name[64]    NUL-terminated ASCII
//
//   data at data_off, one block per tensor, each 32-byte aligned by the
//   converter. The kernels use unaligned loads, so alignment is a convention
//   rather than a requirement; it keeps an aligned path open later.
//
// Entries are read field by field, never through a struct cast. A 96-byte
// struct that starts with a u64 needs 8-byte alignment: mmap gives that, a
// test buffer inside a byte array does not, and the compiler's padding rules
// would silently become part of the ABI.

#ifndef SPEKI_WEIGHTS_H
#define SPEKI_WEIGHTS_H

#include "../crt/raw_syscalls.h"
#include "../crt/raw_io.h"
#include "types.h"
#include "tensor.h"

#define SPEKI_W_MAGIC        "SPEKIW01"
#define SPEKI_W_VERSION      1
#define SPEKI_W_HEADER_BYTES 24
#define SPEKI_W_CONFIG_BYTES 48
#define SPEKI_W_TABLE_OFF    (SPEKI_W_HEADER_BYTES + SPEKI_W_CONFIG_BYTES)
#define SPEKI_W_ENTRY_BYTES  96
#define SPEKI_W_FLAG_TIED    0x1u   // embedding matrix doubles as lm_head
#define SPEKI_W_FLAG_BI      0x2u   // encoder: attention sees every key, no causal mask

// How the model encodes position. rope is here because SmolLM2 uses it; the
// custom model uses ALiBi, which needs no table and no per-element multiply.
#define SPEKI_W_POS_ROPE     0u
#define SPEKI_W_POS_ALIBI    1u
#define SPEKI_W_POS_NOPE     2u
// Learned absolute positions: a position_embeddings tensor added to the token
// embeddings, which is what BERT and every model derived from it do. It is a
// weight, not a formula, so the runtime only has to look it up.
#define SPEKI_W_POS_LEARNED  3u
#define SPEKI_W_NAME_BYTES   64
#define SPEKI_W_MAX_DIMS     4
#define SPEKI_W_ALIGN        32

// parse / open results. 0 is success; the rest are distinct so a failure says
// which field was wrong instead of "bad file".
#define SPEKI_W_OK          0
#define SPEKI_W_ESIZE      -1   // shorter than the header
#define SPEKI_W_EMAGIC     -2
#define SPEKI_W_EVERSION   -3
#define SPEKI_W_ECOUNT     -4   // zero tensors, or the table does not fit
#define SPEKI_W_EDATAOFF   -5   // data_off past the end of the file
#define SPEKI_W_EOFF       -6   // a tensor runs past the end of the file
#define SPEKI_W_EDTYPE     -7
#define SPEKI_W_ESHAPE     -8   // ndim outside 1..4, or n_elems != product
#define SPEKI_W_ENAME      -9   // empty, or no NUL inside name[64]
#define SPEKI_W_EIO        -10  // open / lseek / mmap failed
#define SPEKI_W_ECONFIG    -11  // missing or impossible model config

// Model hyperparameters, read from the file rather than compiled in. Any
// Llama-style model fits this: the runtime derives its buffer sizes and loop
// counts from these numbers, so a new architecture variant is a new file, not
// a new binary.
typedef struct ModelConfig {
    u32  n_layers;
    u32  hidden;
    u32  n_heads;
    u32  n_kv_heads;
    u32  head_dim;
    u32  intermediate;
    u32  vocab;
    u32  flags;
    fp32 rope_theta;
    fp32 rms_eps;
    u32  n_pos_max;
    u32  pos_kind;     // SPEKI_W_POS_*
} ModelConfig;

// A parsed weight file. `base` points at the whole mapping (or at a buffer, in
// a test) and every accessor is read-only: weights are never written after
// conversion, so the kernel can take plain const pointers.
typedef struct WeightSet {
    const u8*   base;
    u64         nbytes;    // file size
    u64         map_len;   // bytes mapped, page-rounded; 0 when not mmap'd
    u64         data_off;
    u32         n_tensors;
    ModelConfig cfg;
} WeightSet;

// One tensor, as the forward pass wants it: a typed pointer plus its shape.
typedef struct Weight {
    const void* data;
    u32         n_elems;
    u32         dim[SPEKI_W_MAX_DIMS];
    u8          ndim;
    DType       dtype;
} Weight;

// ─── little-endian field readers ───────────────────────────────────────────

static inline u32 w_le32(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

static inline u64 w_le64(const u8* p) {
    return (u64)w_le32(p) | ((u64)w_le32(p + 4) << 32);
}

// w_lef — a float from its little-endian bit pattern. The memcpy keeps this
// free of aliasing assumptions, so the build does not have to rely on
// -fno-strict-aliasing to stay correct.
static inline fp32 w_lef(const u8* p) {
    u32 u = w_le32(p);
    fp32 f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline const u8* w_entry(const WeightSet* ws, u32 i) {
    return ws->base + SPEKI_W_TABLE_OFF + (u64)i * SPEKI_W_ENTRY_BYTES;
}

static inline const char* weights_strerror(int rc) {
    switch (rc) {
        case SPEKI_W_OK:        return "ok";
        case SPEKI_W_ESIZE:     return "file shorter than the 24-byte header";
        case SPEKI_W_EMAGIC:    return "bad magic (not SPEKIW01)";
        case SPEKI_W_EVERSION:  return "unsupported version";
        case SPEKI_W_ECOUNT:    return "tensor table does not fit in the file";
        case SPEKI_W_EDATAOFF:  return "data_off past the end of the file";
        case SPEKI_W_EOFF:      return "a tensor runs past the end of the file";
        case SPEKI_W_EDTYPE:    return "unknown dtype";
        case SPEKI_W_ESHAPE:    return "bad shape (ndim 1..4, n_elems = product)";
        case SPEKI_W_ENAME:     return "name empty or not NUL-terminated";
        case SPEKI_W_EIO:       return "open, lseek or mmap failed";
        case SPEKI_W_ECONFIG:   return "model config missing or impossible";
        default:                return "unknown error";
    }
}

// ─── parsing ───────────────────────────────────────────────────────────────
//
// parse_weights checks the whole file before returning success: no entry may
// point outside it, and n_elems must equal the product of the dims. A truncated
// download or a converter that wrote the table but not the data is otherwise
// indistinguishable from a good file until a kernel reads past the mapping.

static inline int parse_weights(const void* buf, u64 nbytes, WeightSet* ws) {
    if (!buf || !ws) return SPEKI_W_ESIZE;
    if (nbytes < SPEKI_W_HEADER_BYTES) return SPEKI_W_ESIZE;

    const u8* b = (const u8*)buf;

    for (u32 i = 0; i < 8; i++) {
        if (b[i] != (u8)SPEKI_W_MAGIC[i]) return SPEKI_W_EMAGIC;
    }

    u32 version = w_le32(b + 8);
    if (version != SPEKI_W_VERSION) return SPEKI_W_EVERSION;

    u32 n = w_le32(b + 12);

    // 72 + 96*n must fit, in u64: 96*n overflows u32 for n above 44 million,
    // which a corrupt count can easily be.
    u64 table = SPEKI_W_TABLE_OFF + (u64)n * SPEKI_W_ENTRY_BYTES;
    if (n == 0 || table > nbytes) return SPEKI_W_ECOUNT;

    u64 data_off = w_le64(b + 16);
    if (data_off < table || data_off > nbytes) return SPEKI_W_EDATAOFF;

    // The model config. A zero here is not a default: it is a file that would
    // make the forward pass allocate nothing and loop zero times, which looks
    // like a silent zero output rather than a bad file.
    ModelConfig cfg;
    cfg.n_layers     = w_le32(b + 24);
    cfg.hidden       = w_le32(b + 28);
    cfg.n_heads      = w_le32(b + 32);
    cfg.n_kv_heads   = w_le32(b + 36);
    cfg.head_dim     = w_le32(b + 40);
    cfg.intermediate = w_le32(b + 44);
    cfg.vocab        = w_le32(b + 48);
    cfg.flags        = w_le32(b + 52);
    cfg.rope_theta   = w_lef(b + 56);
    cfg.rms_eps      = w_lef(b + 60);
    cfg.n_pos_max    = w_le32(b + 64);
    cfg.pos_kind     = w_le32(b + 68);

    if (cfg.n_layers == 0 || cfg.hidden == 0 || cfg.n_heads == 0 ||
        cfg.head_dim == 0 || cfg.intermediate == 0 || cfg.vocab == 0 ||
        cfg.n_pos_max == 0) return SPEKI_W_ECONFIG;
    if (cfg.n_kv_heads == 0 || cfg.n_kv_heads > cfg.n_heads)
        return SPEKI_W_ECONFIG;
    // rope rotates (i, i + head_dim/2) pairs, so the head width must be even
    // or the top half of every head is silently left unrotated.
    if (cfg.head_dim & 1u) return SPEKI_W_ECONFIG;
    if (cfg.n_heads * cfg.head_dim != cfg.hidden) return SPEKI_W_ECONFIG;
    if (cfg.pos_kind > SPEKI_W_POS_LEARNED) return SPEKI_W_ECONFIG;
    // A rope model with no usable base silently rotates every position by
    // theta^0 = 1. ALiBi and none do not read the field at all.
    if (cfg.pos_kind == SPEKI_W_POS_ROPE && !(cfg.rope_theta > 0.0f))
        return SPEKI_W_ECONFIG;

    // Validate the whole table before writing anything into `ws`, so a caller
    // never ends up with a half-populated set from a rejected file.
    for (u32 i = 0; i < n; i++) {
        const u8* e = b + SPEKI_W_TABLE_OFF + (u64)i * SPEKI_W_ENTRY_BYTES;

        u64 off     = w_le64(e);
        u32 n_elems = w_le32(e + 8);
        u8  ndim    = e[28];
        u8  dtype   = e[29];

        if (ndim < 1 || ndim > SPEKI_W_MAX_DIMS) return SPEKI_W_ESHAPE;

        u64 prod = 1;
        for (u32 d = 0; d < ndim; d++) prod *= (u64)w_le32(e + 12 + 4 * d);
        if (prod != (u64)n_elems) return SPEKI_W_ESHAPE;

        u32 esize;
        switch (dtype) {
            case DT_F32: esize = 4; break;
            case DT_F16: esize = 2; break;
            default:     return SPEKI_W_EDTYPE;
        }

        // data_off + off + n*esize <= nbytes, without the addition overflowing.
        u64 span = (u64)n_elems * esize;
        if (off > nbytes - data_off) return SPEKI_W_EOFF;
        if (span > nbytes - data_off - off) return SPEKI_W_EOFF;

        // The name must terminate inside its 64 bytes: every lookup would
        // otherwise read into the next entry and "find" a tensor by prefix.
        u32 k = 0;
        while (k < SPEKI_W_NAME_BYTES && e[32 + k] != 0) k++;
        if (k == 0 || k == SPEKI_W_NAME_BYTES) return SPEKI_W_ENAME;
    }

    ws->base      = b;
    ws->nbytes    = nbytes;
    ws->map_len   = 0;      // no mapping yet; weights_open records the real one
    ws->data_off  = data_off;
    ws->n_tensors = n;
    ws->cfg       = cfg;
    return SPEKI_W_OK;
}

// ─── accessors ─────────────────────────────────────────────────────────────

static inline const char* weights_name(const WeightSet* ws, u32 i) {
    return (const char*)(w_entry(ws, i) + 32);
}

static inline int weights_get(const WeightSet* ws, u32 i, Weight* out) {
    if (!ws || !out || i >= ws->n_tensors) return SPEKI_W_ECOUNT;

    const u8* e = w_entry(ws, i);
    out->data    = ws->base + ws->data_off + w_le64(e);
    out->n_elems = w_le32(e + 8);
    for (u32 d = 0; d < SPEKI_W_MAX_DIMS; d++)
        out->dim[d] = w_le32(e + 12 + 4 * d);
    out->ndim  = e[28];
    out->dtype = (DType)e[29];
    return SPEKI_W_OK;
}

// weights_find — index of an exact name match, or -1.
//
// Linear on purpose: a 135M model has about 290 tensors, this runs once while
// building the model, and an index would be a second structure to keep in sync
// with the file.
static inline i32 weights_find(const WeightSet* ws, const char* name) {
    for (u32 i = 0; i < ws->n_tensors; i++) {
        const char* a = weights_name(ws, i);
        const char* b = name;
        while (*a && *a == *b) { a++; b++; }
        if (*a == 0 && *b == 0) return (i32)i;
    }
    return -1;
}

// weights_find_weight — lookup and fill in one step. 0 on success.
static inline int weights_find_weight(const WeightSet* ws, const char* name,
                                      Weight* out) {
    i32 i = weights_find(ws, name);
    if (i < 0) return SPEKI_W_ECOUNT;
    return weights_get(ws, (u32)i, out);
}

// weights_f16 — typed view of an F16 tensor. NULL if the dtype is different,
// so a converter that wrote FP32 where the kernel expects FP16 fails here
// rather than reading the second half of every FP32 as another tensor.
static inline const fp16* weights_f16(const Weight* w) {
    return (w && w->dtype == DT_F16) ? (const fp16*)w->data : (const fp16*)0;
}

static inline const fp32* weights_f32(const Weight* w) {
    return (w && w->dtype == DT_F32) ? (const fp32*)w->data : (const fp32*)0;
}

// ─── file I/O ──────────────────────────────────────────────────────────────

// weights_open — mmap a weight file read-only and parse it.
//
// The file is never copied: 270 MB of weights stay in the page cache and the
// kernel faults them in as the forward pass touches them. Failure unmaps and
// leaves the set zeroed, so weights_close is safe to call either way.
static inline int weights_open(const char* path, WeightSet* ws) {
    if (!ws) return SPEKI_W_ESIZE;
    *ws = (WeightSet){0};

    i32 fd = raw_openat(AT_FDCWD_RAW, path, O_RDONLY_RAW | O_CLOEXEC_RAW, 0);
    if (fd < 0) return SPEKI_W_EIO;

    slong end = raw_lseek(fd, 0, 2);          // SEEK_END
    if (end <= 0) { raw_close(fd); return SPEKI_W_EIO; }

    u64 nbytes   = (u64)end;
    u64 page     = 4096;
    u64 map_len  = (nbytes + page - 1) & ~(page - 1);

    void* p = raw_mmap((void*)0, (usize)map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    raw_close(fd);                            // the mapping keeps the file alive
    if (p == (void*)(usize)-1) return SPEKI_W_EIO;

    int rc = parse_weights(p, nbytes, ws);
    if (rc != SPEKI_W_OK) {
        (void)raw_munmap(p, (usize)map_len);
        *ws = (WeightSet){0};
        return rc;
    }

    // parse_weights leaves map_len at 0 because a caller's buffer is not its
    // mapping. Record the real one so close can unmap it.
    ws->map_len = map_len;
    return SPEKI_W_OK;
}

static inline void weights_close(WeightSet* ws) {
    if (!ws) return;
    if (ws->base && ws->map_len) {
        (void)raw_munmap((void*)ws->base, (usize)ws->map_len);
    }
    *ws = (WeightSet){0};
}

#endif // SPEKI_WEIGHTS_H

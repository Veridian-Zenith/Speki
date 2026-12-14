// SPDX-License-Identifier: OSL-3.0
// safetensors_to_speki.c — rewrite a safetensors checkpoint as speki's flat
// FP16 weight file.
//
// This replaced a Python script: it needs no interpreter, no numpy, and no
// dependency the machine does not already have for the build. It also links
// the runtime's own weights.h for the format constants and for --self-test, so
// the writer and the reader cannot disagree about a field offset.
//
// The safetensors header is JSON. Rather than link a JSON library, this file
// carries the smallest reader that does the job: find a key in an object, skip
// a value, read a number, a string or a bare integer array. That is all a
// safetensors header and a Hugging Face config.json contain.
//
//   cmake --build build/cmake --target speki_convert
//   ./build/speki_convert model.safetensors model.spekiw [--config c.json] [--f32]
//   ./build/speki_convert --self-test

#include "runtime/runtime/weights.h"
#include "runtime/runtime/f16c.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// ─── small JSON reader ─────────────────────────────────────────────────────
//
// Spans are half-open [b, e). Nothing here allocates, and nothing validates
// the whole document: each lookup walks the top-level object until it finds
// the key it wants. A safetensors header has one object level with a few
// thousand keys, so that is a single pass per tensor, and the config has forty.

typedef struct { const char* b, *e; } Jspan;

static const char* jws(const char* p, const char* e) {
    while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char* jskip(const char* p, const char* e) {
    p = jws(p, e);
    if (p >= e) return e;

    if (*p == '"') {
        p++;
        while (p < e) {
            if (*p == '\\') { p += 2; continue; }
            if (*p == '"') return p + 1;
            p++;
        }
        return e;
    }

    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (p < e) {
            if (*p == '"') { p = jskip(p, e); continue; }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') {
                depth--;
                if (depth == 0) return p + 1;
            }
            p++;
        }
        return e;
    }

    // Number, true, false or null: runs to the next delimiter.
    while (p < e) {
        char c = *p;
        if (c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' ||
            c == '\n' || c == '\r') break;
        p++;
    }
    return p;
}

// jstring — read a JSON string into out, with no escape handling beyond \" and
// \\ (no config or tensor name in the wild needs more, and a wrong answer here
// would be a name mismatch the reader reports immediately).
static int jstring(const char** pp, const char* e, char* out, size_t cap) {
    const char* p = jws(*pp, e);
    if (p >= e || *p != '"') return -1;
    p++;
    size_t o = 0;
    while (p < e) {
        if (*p == '"') { *pp = p + 1; out[o] = 0; return 0; }
        if (*p == '\\' && p + 1 < e) p++;
        if (o + 1 < cap) out[o++] = *p;
        p++;
    }
    return -1;
}

// jfind — look up one key in the object span. Value span excludes the commas.
static int jfind(Jspan obj, const char* key, Jspan* val) {
    const char* p = jws(obj.b, obj.e);
    if (p >= obj.e || *p != '{') return 0;
    p++;

    for (;;) {
        p = jws(p, obj.e);
        if (p >= obj.e || *p == '}') return 0;

        char k[128];
        if (jstring(&p, obj.e, k, sizeof k) != 0) return 0;

        p = jws(p, obj.e);
        if (p >= obj.e || *p != ':') return 0;
        p++;

        const char* vb = jws(p, obj.e);
        const char* ve = jskip(vb, obj.e);
        if (strcmp(k, key) == 0) { val->b = vb; val->e = ve; return 1; }

        p = jws(ve, obj.e);
        if (p < obj.e && *p == ',') { p++; continue; }
        return 0;
    }
}

static int jnum(Jspan v, double* out) {
    const char* p = jws(v.b, v.e);
    if (p >= v.e) return -1;
    char buf[64];
    size_t n = (size_t)(v.e - p);
    if (n >= sizeof buf) return -1;
    memcpy(buf, p, n);
    buf[n] = 0;
    char* end = 0;
    double d = strtod(buf, &end);
    if (end == buf) return -1;
    *out = d;
    return 0;
}

static int jbool(Jspan v, int* out) {
    const char* p = jws(v.b, v.e);
    if (v.e - p >= 4 && strncmp(p, "true", 4) == 0)  { *out = 1; return 0; }
    if (v.e - p >= 5 && strncmp(p, "false", 5) == 0) { *out = 0; return 0; }
    return -1;
}

// jints — read a JSON array of integers into out. Returns the count, or -1.
static int jints(Jspan v, long long* out, int cap) {
    const char* p = jws(v.b, v.e);
    if (p >= v.e || *p != '[') return -1;
    p++;
    int n = 0;
    for (;;) {
        p = jws(p, v.e);
        if (p >= v.e) return -1;
        if (*p == ']') return n;
        char* end = 0;
        long long x = strtoll(p, &end, 10);
        if (end == p) return -1;
        if (n < cap) out[n] = x;
        n++;
        p = jws(end, v.e);
        if (p < v.e && *p == ',') { p++; continue; }
        if (p < v.e && *p == ']') return n;
        return -1;
    }
}

// jspan_of_object_after_key — not needed: jfind already returns the value.

// ─── file helpers ──────────────────────────────────────────────────────────

// read_whole — the converter is a batch tool, so one read is simpler than a
// streaming parser, and the largest checkpoint here is 269 MB against 16 GB.
static u8* read_whole(const char* path, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "%s: cannot open\n", path); return 0; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long n = ftell(f);
    if (n <= 0) { fclose(f); fprintf(stderr, "%s: empty or unseekable\n", path); return 0; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return 0; }

    u8* buf = (u8*)malloc((size_t)n);
    if (!buf) { fclose(f); fprintf(stderr, "%s: out of memory (%ld bytes)\n", path, n); return 0; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "%s: short read\n", path);
        free(buf); fclose(f); return 0;
    }
    fclose(f);
    *out_n = (size_t)n;
    return buf;
}

static u64 rd_le64(const u8* p) {
    u64 v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

static void wr_le32(u8* p, u32 v) {
    p[0] = (u8)(v & 0xFF);
    p[1] = (u8)((v >> 8) & 0xFF);
    p[2] = (u8)((v >> 16) & 0xFF);
    p[3] = (u8)((v >> 24) & 0xFF);
}

static void wr_le64(u8* p, u64 v) {
    wr_le32(p, (u32)(v & 0xFFFFFFFFu));
    wr_le32(p + 4, (u32)(v >> 32));
}

static void wr_f32(u8* p, fp32 f) {
    u32 u;
    memcpy(&u, &f, 4);
    wr_le32(p, u);
}

// ─── config ────────────────────────────────────────────────────────────────

static int is_encoder_family(const char* model_type) {
    static const char* enc[] = { "bert", "distilbert", "roberta", "electra",
                                 "deberta" };
    for (size_t i = 0; i < sizeof enc / sizeof enc[0]; i++)
        if (strcmp(model_type, enc[i]) == 0) return 1;
    return 0;
}

static int get_num(Jspan root, const char* k1, const char* k2, double def,
                   double* out) {
    Jspan v;
    if (k1 && jfind(root, k1, &v) && jnum(v, out) == 0) return 0;
    if (k2 && jfind(root, k2, &v) && jnum(v, out) == 0) return 0;
    *out = def;
    return -1;
}

static int load_config(const char* path, ModelConfig* c) {
    size_t n = 0;
    u8* buf = read_whole(path, &n);
    if (!buf) return -1;

    Jspan root = { (const char*)buf, (const char*)buf + n };
    if (root.b >= root.e || *jws(root.b, root.e) != '{') {
        fprintf(stderr, "%s: not a JSON object\n", path);
        free(buf);
        return -1;
    }

    double hidden = 0, heads = 0, kv = 0, head_dim = 0, layers = 0;
    double inter = 0, vocab = 0, theta = 10000.0, eps = 0, npos = 2048;
    double d;

    get_num(root, "hidden_size", "n_embd", 0, &hidden);
    get_num(root, "num_attention_heads", "n_head", 0, &heads);
    get_num(root, "num_hidden_layers", "n_layer", 0, &layers);
    get_num(root, "intermediate_size", "n_inner", 0, &inter);
    get_num(root, "vocab_size", 0, 0, &vocab);
    get_num(root, "num_key_value_heads", 0, 0, &kv);
    if (get_num(root, "head_dim", 0, 0, &head_dim) != 0) {
        if (heads > 0) head_dim = (double)(long long)(hidden / heads);
        else head_dim = 0;
    }
    if (kv <= 0) kv = heads;
    get_num(root, "max_position_embeddings", 0, 2048, &npos);
    if (get_num(root, "rope_theta", 0, 10000.0, &theta) != 0) theta = 10000.0;
    // BERT says layer_norm_eps, the Llama family says rms_norm_eps. Same slot.
    if (get_num(root, "rms_norm_eps", 0, 0, &eps) != 0 &&
        get_num(root, "layer_norm_eps", 0, 0, &eps) != 0) eps = 1e-5;

    if (hidden <= 0 || heads <= 0 || layers <= 0 || inter <= 0 || vocab <= 0) {
        fprintf(stderr, "%s: missing hidden/heads/layers/intermediate/vocab\n",
                path);
        free(buf);
        return -1;
    }
    if ((double)(long long)(heads * head_dim) != hidden) {
        fprintf(stderr, "%s: n_heads * head_dim = %lld but hidden is %lld\n",
                path, (long long)(heads * head_dim), (long long)hidden);
        free(buf);
        return -1;
    }

    char model_type[64] = "";
    Jspan v;
    if (jfind(root, "model_type", &v)) jstring(&v.b, v.e, model_type, sizeof model_type);
    int encoder = is_encoder_family(model_type);

    c->n_layers     = (u32)layers;
    c->hidden       = (u32)hidden;
    c->n_heads      = (u32)heads;
    c->n_kv_heads   = (u32)kv;
    c->head_dim     = (u32)head_dim;
    c->intermediate = (u32)inter;
    c->vocab        = (u32)vocab;
    c->n_pos_max    = (u32)npos;
    c->rope_theta   = (fp32)theta;
    c->rms_eps      = (fp32)eps;
    c->flags        = 0;

    int b;
    if (jfind(root, "tie_word_embeddings", &v) && jbool(v, &b) == 0 && b)
        c->flags |= SPEKI_W_FLAG_TIED;
    if (encoder) c->flags |= SPEKI_W_FLAG_BI;

    // Position scheme: an explicit "position" key wins, otherwise BERT-family
    // configs say position_embedding_type: absolute, which is a learned table
    // in the weights rather than a formula.
    char pos[64] = "";
    if (jfind(root, "position", &v)) jstring(&v.b, v.e, pos, sizeof pos);

    if (pos[0] == 0) {
        char pet[64] = "";
        if (jfind(root, "position_embedding_type", &v))
            jstring(&v.b, v.e, pet, sizeof pet);
        if (strcmp(pet, "relative_key") == 0 || strcmp(pet, "relative_key_query") == 0) {
            fprintf(stderr, "%s: relative position embeddings are not supported\n",
                    path);
            free(buf);
            return -1;
        }
        if (strcmp(pet, "absolute") == 0 || encoder) strcpy(pos, "learned");
        else strcpy(pos, "rope");
    }

    if      (strcmp(pos, "rope") == 0)    c->pos_kind = SPEKI_W_POS_ROPE;
    else if (strcmp(pos, "alibi") == 0)   c->pos_kind = SPEKI_W_POS_ALIBI;
    else if (strcmp(pos, "nope") == 0)    c->pos_kind = SPEKI_W_POS_NOPE;
    else if (strcmp(pos, "learned") == 0 ||
             strcmp(pos, "absolute") == 0) c->pos_kind = SPEKI_W_POS_LEARNED;
    else {
        fprintf(stderr, "%s: unknown position scheme '%s'\n", path, pos);
        free(buf);
        return -1;
    }

    if (c->pos_kind == SPEKI_W_POS_ROPE && !(c->rope_theta > 0.0f)) {
        fprintf(stderr, "%s: rope needs a positive rope_theta\n", path);
        free(buf);
        return -1;
    }

    (void)d;
    free(buf);
    return 0;
}

// ─── safetensors header ────────────────────────────────────────────────────

typedef struct {
    char      name[SPEKI_W_NAME_BYTES];
    int       sdtype;          // 0 F32, 1 F16, 2 BF16
    u32       ndim;
    u32       dim[SPEKI_W_MAX_DIMS];
    u64       n_elems;
    u64       src_off;         // absolute offset in the source file
    u64       dst_off;         // offset from data_off in the output
} Item;

typedef struct {
    Item* items;
    u32   n;
    u32   cap;
    int   skipped;             // integer tensors, reported but not written
} ItemList;

static int item_push(ItemList* L, const Item* it) {
    if (L->n == L->cap) {
        u32 cap = L->cap ? L->cap * 2 : 256;
        Item* p = (Item*)realloc(L->items, (size_t)cap * sizeof(Item));
        if (!p) return -1;
        L->items = p;
        L->cap = cap;
    }
    L->items[L->n++] = *it;
    return 0;
}

// parse_one_tensor — fill it from one header entry value.
static int parse_one_tensor(const char* name, Jspan val, u64 data_start,
                            Item* it) {
    if (strlen(name) >= SPEKI_W_NAME_BYTES) {
        fprintf(stderr, "tensor name too long for %d bytes: %s\n",
                SPEKI_W_NAME_BYTES, name);
        return -1;
    }

    Jspan v;
    char dtype[16];
    if (!jfind(val, "dtype", &v) || jstring(&v.b, v.e, dtype, sizeof dtype) != 0) {
        fprintf(stderr, "%s: no dtype\n", name);
        return -1;
    }

    if (strcmp(dtype, "F32") == 0)       it->sdtype = 0;
    else if (strcmp(dtype, "F16") == 0)  it->sdtype = 1;
    else if (strcmp(dtype, "BF16") == 0) it->sdtype = 2;
    else if (strcmp(dtype, "I64") == 0 || strcmp(dtype, "I32") == 0 ||
             strcmp(dtype, "I16") == 0 || strcmp(dtype, "I8") == 0 ||
             strcmp(dtype, "U8") == 0 || strcmp(dtype, "BOOL") == 0) {
        it->sdtype = -1;                 // buffer, not a weight
        return 0;
    } else {
        fprintf(stderr, "%s: unsupported dtype %s\n", name, dtype);
        return -1;
    }

    long long dims[SPEKI_W_MAX_DIMS + 4];
    if (!jfind(val, "shape", &v)) { fprintf(stderr, "%s: no shape\n", name); return -1; }
    int ndim = jints(v, dims, (int)(sizeof dims / sizeof dims[0]));
    if (ndim < 1 || ndim > (int)SPEKI_W_MAX_DIMS) {
        fprintf(stderr, "%s: rank %d outside 1..%d\n", name, ndim,
                SPEKI_W_MAX_DIMS);
        return -1;
    }

    long long offs[2];
    if (!jfind(val, "data_offsets", &v) || jints(v, offs, 2) != 2) {
        fprintf(stderr, "%s: no data_offsets\n", name);
        return -1;
    }

    u64 n_elems = 1;
    for (int d = 0; d < ndim; d++) {
        if (dims[d] <= 0) { fprintf(stderr, "%s: zero dimension\n", name); return -1; }
        n_elems *= (u64)dims[d];
    }

    // F32 is 4 bytes; F16 and BF16 are both 2. Getting this wrong on BF16 is
    // how the first version of this file rejected SmolLM2 with "data is
    // 56623104 bytes, shape needs 113246208" -- it counted every BF16 as 4.
    u64 esize = it->sdtype == 0 ? 4u : 2u;
    if ((u64)(offs[1] - offs[0]) != n_elems * esize) {
        fprintf(stderr, "%s: data is %lld bytes, shape needs %llu\n", name,
                offs[1] - offs[0], (unsigned long long)(n_elems * esize));
        return -1;
    }

    strcpy(it->name, name);
    it->ndim = (u32)ndim;
    for (int d = 0; d < (int)SPEKI_W_MAX_DIMS; d++)
        it->dim[d] = d < ndim ? (u32)dims[d] : 0;
    it->n_elems = n_elems;
    it->src_off = data_start + (u64)offs[0];
    it->dst_off = 0;
    return 0;
}

// walk_header — iterate the top-level object of the safetensors header.
static int walk_header(Jspan hdr, u64 data_start, ItemList* L) {
    const char* p = jws(hdr.b, hdr.e);
    if (p >= hdr.e || *p != '{') {
        fprintf(stderr, "safetensors header is not an object\n");
        return -1;
    }
    p++;

    for (;;) {
        p = jws(p, hdr.e);
        if (p >= hdr.e) return -1;
        if (*p == '}') return 0;

        char key[SPEKI_W_NAME_BYTES];
        if (jstring(&p, hdr.e, key, sizeof key) != 0) return -1;
        p = jws(p, hdr.e);
        if (p >= hdr.e || *p != ':') return -1;
        p++;

        const char* vb = jws(p, hdr.e);
        const char* ve = jskip(vb, hdr.e);
        Jspan val = { vb, ve };

        if (strcmp(key, "__metadata__") == 0) {
            // free-form strings, nothing to convert
        } else {
            Item it;
            memset(&it, 0, sizeof it);
            if (parse_one_tensor(key, val, data_start, &it) != 0) return -1;
            if (it.sdtype < 0) {
                printf("skipped %s (integer buffer, not a weight)\n", key);
                L->skipped++;
            } else if (item_push(L, &it) != 0) {
                fprintf(stderr, "out of memory reading the header\n");
                return -1;
            }
        }

        p = jws(ve, hdr.e);
        if (p < hdr.e && *p == ',') { p++; continue; }
        if (p < hdr.e && *p == '}') return 0;
        return -1;
    }
}

// ─── conversion ────────────────────────────────────────────────────────────

// conv_to_f16 — dst gets n fp16 values from a source tensor of the given type.
// F32 and BF16 run 8 at a time; BF16 is the top half of an fp32, so it costs
// one shift and the same convert.
static void conv_to_f16(const u8* src, fp16* dst, u64 n, int sdtype) {
    if (sdtype == 1) { memcpy(dst, src, (size_t)n * 2); return; }

    if (sdtype == 0) {
        const fp32* f = (const fp32*)src;
        u64 i = 0;
        for (; i + 8 <= n; i += 8) f32x8_to_f16x8(f + i, dst + i);
        for (; i < n; i++) dst[i] = f32_to_f16(f[i]);
        return;
    }

    const u16* b = (const u16*)src;
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i raw = _mm_loadu_si128((const __m128i*)(b + i));
        __m256i w   = _mm256_cvtepu16_epi32(raw);
        __m256  f   = _mm256_castsi256_ps(_mm256_slli_epi32(w, 16));
        _mm_storeu_si128((__m128i*)(dst + i),
                         _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; i++) {
        u32 bits = (u32)b[i] << 16;
        fp32 f;
        memcpy(&f, &bits, 4);
        dst[i] = f32_to_f16(f);
    }
}

static int convert_file(const char* src, const char* dst, const char* cfg_path,
                        int force_f32) {
    size_t src_n = 0;
    u8* src_buf = read_whole(src, &src_n);
    if (!src_buf) return 1;

    if (src_n < 9) {
        fprintf(stderr, "%s: too short for a safetensors header\n", src);
        free(src_buf);
        return 1;
    }

    u64 hdr_len = rd_le64(src_buf);
    if (hdr_len > src_n - 8) {
        fprintf(stderr, "%s: header length %llu past end of file\n", src,
                (unsigned long long)hdr_len);
        free(src_buf);
        return 1;
    }

    Jspan hdr = { (const char*)src_buf + 8, (const char*)src_buf + 8 + hdr_len };
    u64 data_start = 8 + hdr_len;

    ItemList L;
    memset(&L, 0, sizeof L);
    if (walk_header(hdr, data_start, &L) != 0 || L.n == 0) {
        fprintf(stderr, "%s: could not read the tensor table\n", src);
        free(L.items);
        free(src_buf);
        return 1;
    }

    ModelConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    if (cfg_path) {
        if (load_config(cfg_path, &cfg) != 0) { free(L.items); free(src_buf); return 1; }
    } else {
        fprintf(stderr, "no config: pass --config <config.json>\n");
        free(L.items);
        free(src_buf);
        return 1;
    }

    // Lay the payload out, 32-byte aligned per tensor.
    u64 off = 0;
    u64 params = 0;
    for (u32 i = 0; i < L.n; i++) {
        L.items[i].dst_off = off;
        u64 esize = force_f32 ? 4u : 2u;
        u64 bytes = L.items[i].n_elems * esize;
        off += (bytes + SPEKI_W_ALIGN - 1) / SPEKI_W_ALIGN * SPEKI_W_ALIGN;
        params += L.items[i].n_elems;
    }

    u64 data_off = SPEKI_W_TABLE_OFF + (u64)L.n * SPEKI_W_ENTRY_BYTES;
    data_off = (data_off + SPEKI_W_ALIGN - 1) / SPEKI_W_ALIGN * SPEKI_W_ALIGN;

    FILE* f = fopen(dst, "wb");
    if (!f) { fprintf(stderr, "%s: cannot write\n", dst); free(L.items); free(src_buf); return 1; }

    u8 head[SPEKI_W_TABLE_OFF];
    memset(head, 0, sizeof head);
    memcpy(head, SPEKI_W_MAGIC, 8);
    wr_le32(head + 8, SPEKI_W_VERSION);
    wr_le32(head + 12, L.n);
    wr_le64(head + 16, data_off);
    wr_le32(head + 24, cfg.n_layers);
    wr_le32(head + 28, cfg.hidden);
    wr_le32(head + 32, cfg.n_heads);
    wr_le32(head + 36, cfg.n_kv_heads);
    wr_le32(head + 40, cfg.head_dim);
    wr_le32(head + 44, cfg.intermediate);
    wr_le32(head + 48, cfg.vocab);
    wr_le32(head + 52, cfg.flags);
    wr_f32 (head + 56, cfg.rope_theta);
    wr_f32 (head + 60, cfg.rms_eps);
    wr_le32(head + 64, cfg.n_pos_max);
    wr_le32(head + 68, cfg.pos_kind);
    fwrite(head, 1, sizeof head, f);

    for (u32 i = 0; i < L.n; i++) {
        const Item* it = &L.items[i];
        u8 e[SPEKI_W_ENTRY_BYTES];
        memset(e, 0, sizeof e);
        wr_le64(e + 0, it->dst_off);
        wr_le32(e + 8, (u32)it->n_elems);
        for (u32 d = 0; d < SPEKI_W_MAX_DIMS; d++)
            wr_le32(e + 12 + 4 * d, it->dim[d]);
        e[28] = (u8)it->ndim;
        e[29] = (u8)(force_f32 ? DT_F32 : DT_F16);
        memcpy(e + 32, it->name, strlen(it->name));
        fwrite(e, 1, sizeof e, f);
    }

    for (u64 at = SPEKI_W_TABLE_OFF + (u64)L.n * SPEKI_W_ENTRY_BYTES;
         at < data_off; at++) fputc(0, f);

    // Payload, one tensor at a time through a fixed buffer so a 270 MB
    // checkpoint never needs a second 270 MB copy.
    enum { CHUNK = 1 << 20 };
    fp16* buf = (fp16*)malloc(CHUNK);
    if (!buf) { fprintf(stderr, "out of memory\n"); fclose(f); free(L.items); free(src_buf); return 1; }

    u64 written = data_off;
    int rc = 0;
    for (u32 i = 0; i < L.n && rc == 0; i++) {
        const Item* it = &L.items[i];
        u64 esize = it->sdtype == 0 ? 4u : 2u;
        u64 left = it->n_elems;
        u64 src_at = it->src_off;

        while (left > 0) {
            u64 n = left < CHUNK / 2 ? left : CHUNK / 2;
            if (force_f32) {
                if (it->sdtype == 0) {
                    fwrite(src_buf + src_at, 4, (size_t)n, f);
                } else {
                    // f16 or bf16 to f32 is the rarer path; it exists so the
                    // --f32 flag is not a lie.
                    fp32* tmp = (fp32*)buf;
                    u64 k = 0;
                    if (it->sdtype == 1) {
                        for (; k < n; k++) tmp[k] = f16_to_f32(((const fp16*)src_buf)[(src_at / 2) + k]);
                    } else {
                        for (; k < n; k++) {
                            u32 bits = (u32)((const u16*)src_buf)[(src_at / 2) + k] << 16;
                            memcpy(&tmp[k], &bits, 4);
                        }
                    }
                    // Converting into buf then writing it is fine: buf is fp16-
                    // typed but untyped memory.
                    fwrite(tmp, 4, (size_t)n, f);
                }
            } else {
                conv_to_f16(src_buf + src_at, buf, n, it->sdtype);
                fwrite(buf, 2, (size_t)n, f);
            }
            written += n * (force_f32 ? 4u : 2u);
            src_at += n * esize;
            left -= n;
        }

        u64 bytes = it->n_elems * (force_f32 ? 4u : 2u);
        u64 pad = (bytes + SPEKI_W_ALIGN - 1) / SPEKI_W_ALIGN * SPEKI_W_ALIGN - bytes;
        for (u64 k = 0; k < pad; k++) fputc(0, f);
        written += pad;
    }

    free(buf);
    fclose(f);

    if (rc == 0) {
        printf("%s: %u tensors, %.2fM params, %.1f MiB, %s\n", dst, L.n,
               (double)params / 1e6, (double)written / (1024.0 * 1024.0),
               force_f32 ? "fp32" : "fp16");
    }

    free(L.items);
    free(src_buf);
    return rc;
}

// ─── self-test ─────────────────────────────────────────────────────────────

static void put_u64le(u8* p, u64 v) { wr_le64(p, v); }

static int write_fixture(const char* dir, char* st_path, size_t st_cap,
                         char* cfg_path, size_t cfg_cap) {
    snprintf(st_path, st_cap, "%s/tiny.safetensors", dir);
    snprintf(cfg_path, cfg_cap, "%s/config.json", dir);

    // Two float tensors: a 1D norm and a 2D projection, both F32.
    static const char* hdr =
        "{\"__metadata__\":{\"format\":\"pt\"},"
        "\"norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],"
        "\"data_offsets\":[0,16]},"
        "\"proj.weight\":{\"dtype\":\"F32\",\"shape\":[3,4],"
        "\"data_offsets\":[16,64]}}";
    size_t hdr_n = strlen(hdr);
    size_t padded = (hdr_n + 7) & ~(size_t)7;

    FILE* f = fopen(st_path, "wb");
    if (!f) return -1;
    u8 len8[8];
    put_u64le(len8, padded);
    fwrite(len8, 1, 8, f);
    fwrite(hdr, 1, hdr_n, f);
    for (size_t i = hdr_n; i < padded; i++) fputc(' ', f);

    fp32 vals[16];
    for (int i = 0; i < 16; i++) vals[i] = (fp32)(i + 1) * 0.25f - 0.5f;
    fwrite(vals, 4, 16, f);
    fclose(f);

    f = fopen(cfg_path, "wb");
    if (!f) return -1;
    fprintf(f,
            "{\"model_type\":\"bert\",\"hidden_size\":64,"
            "\"num_attention_heads\":4,\"num_hidden_layers\":2,"
            "\"intermediate_size\":128,\"vocab_size\":100,"
            "\"max_position_embeddings\":512,\"layer_norm_eps\":1e-12,"
            "\"position_embedding_type\":\"absolute\"}\n");
    fclose(f);
    return 0;
}

static int self_test(void) {
    char dir[] = "/tmp/speki_conv_XXXXXX";
    if (!mkdtemp(dir)) { fprintf(stderr, "mkdtemp failed\n"); return 1; }

    char st[512], cfg[512], out[512];
    int fails = 0;

    if (write_fixture(dir, st, sizeof st, cfg, sizeof cfg) != 0) {
        fprintf(stderr, "could not write the fixture\n");
        return 1;
    }
    snprintf(out, sizeof out, "%s/tiny.spekiw", dir);

    if (convert_file(st, out, cfg, 0) != 0) {
        fprintf(stderr, "conversion failed\n");
        return 1;
    }

    WeightSet ws;
    int rc = weights_open(out, &ws);
    printf("  %s  weights_open           %s\n", rc == SPEKI_W_OK ? "PASS" : "FAIL",
           weights_strerror(rc));
    if (rc != SPEKI_W_OK) { unlink(st); unlink(cfg); unlink(out); rmdir(dir); return 1; }
    fails += rc != SPEKI_W_OK;

    // The config the runtime sees, from a BERT config.json: absolute positions
    // become a learned table, model_type bert becomes bidirectional, and
    // layer_norm_eps fills the norm epsilon.
    printf("  %s  config parsed\n", ws.cfg.n_layers == 2 && ws.cfg.hidden == 64 &&
           ws.cfg.pos_kind == SPEKI_W_POS_LEARNED &&
           (ws.cfg.flags & SPEKI_W_FLAG_BI) &&
           ws.cfg.rms_eps == 1e-12f ? "PASS" : "FAIL");
    fails += !(ws.cfg.n_layers == 2 && ws.cfg.hidden == 64 &&
               ws.cfg.pos_kind == SPEKI_W_POS_LEARNED &&
               (ws.cfg.flags & SPEKI_W_FLAG_BI));

    printf("  %s  tensor count %u\n", ws.n_tensors == 2 ? "PASS" : "FAIL",
           ws.n_tensors);
    fails += ws.n_tensors != 2;

    Weight w;
    int ok = weights_find_weight(&ws, "proj.weight", &w) == SPEKI_W_OK &&
             w.ndim == 2 && w.dim[0] == 3 && w.dim[1] == 4 && w.dtype == DT_F16;
    printf("  %s  proj.weight is 3x4 f16\n", ok ? "PASS" : "FAIL");
    fails += !ok;

    // Values: (i+1)*0.25 - 0.5 for i in 0..15, exact in f16. "proj.weight" is
    // the second tensor, so it starts at source element 4: h[0] is 0.75 and
    // h[11] is 3.5. A wrong data offset shows up here as a shifted sequence.
    const fp16* h = weights_f16(&w);
    ok = h && f16_to_f32(h[0]) == 0.75f && f16_to_f32(h[11]) == 3.5f;
    printf("  %s  proj.weight values\n", ok ? "PASS" : "FAIL");
    fails += !ok;

    weights_close(&ws);
    unlink(st); unlink(cfg); unlink(out); rmdir(dir);

    printf("\nself-test: %d failure(s)\n", fails);
    return fails != 0;
}

// ─── main ──────────────────────────────────────────────────────────────────

static void usage(void) {
    fprintf(stderr,
        "usage: speki_convert self-test\n"
        "       speki_convert <in.safetensors> <out.spekiw> [options]\n"
        "options:\n"
        "  --config <config.json>  model config (default: next to the input)\n"
        "  --f32                   keep FP32 instead of converting to FP16\n");
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) return self_test();
    if (argc < 3) { usage(); return 2; }

    const char* src = 0;
    const char* dst = 0;
    const char* cfg = 0;
    int force_f32 = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--f32") == 0) { force_f32 = 1; continue; }
        if (strcmp(argv[i], "--config") == 0) {
            if (i + 1 >= argc) { usage(); return 2; }
            cfg = argv[++i];
            continue;
        }
        if (!src) src = argv[i];
        else if (!dst) dst = argv[i];
        else { usage(); return 2; }
    }
    if (!src || !dst) { usage(); return 2; }

    // Default: config.json next to the checkpoint, which is how Hugging Face
    // checkpoints are laid out.
    char cfg_buf[1024];
    if (!cfg) {
        char* slash = strrchr(src, '/');
        if (slash) {
            size_t dirlen = (size_t)(slash - src);
            if (dirlen + 12 < sizeof cfg_buf) {
                memcpy(cfg_buf, src, dirlen);
                strcpy(cfg_buf + dirlen, "/config.json");
                cfg = cfg_buf;
            }
        } else {
            strcpy(cfg_buf, "config.json");
            cfg = cfg_buf;
        }
        if (!cfg) { fprintf(stderr, "no config found; pass --config\n"); return 2; }
    }

    return convert_file(src, dst, cfg, force_f32) == 0 ? 0 : 1;
}

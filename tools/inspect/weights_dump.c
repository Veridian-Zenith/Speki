// SPDX-License-Identifier: OSL-3.0
// weights_dump.c — what is inside a .spekiw file.
//
// The first thing to run after a conversion. It reads the file through the
// same header the runtime uses, so a file this tool cannot open is a file the
// forward pass cannot open either, and it prints the config the runtime will
// run with plus every tensor name and shape.
//
//   cmake --build build/cmake --target speki_weights_dump
//   ./build/speki_weights_dump build/models/smollm2-135m/model.spekiw

#include "runtime/runtime/weights.h"

#include <stdio.h>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s file.spekiw\n", argv[0]);
        return 2;
    }

    WeightSet ws;
    int rc = weights_open(argv[1], &ws);
    if (rc != SPEKI_W_OK) {
        fprintf(stderr, "%s: %s\n", argv[1], weights_strerror(rc));
        return 1;
    }

    const ModelConfig* c = &ws.cfg;
    printf("file          %s\n", argv[1]);
    printf("size          %.1f MiB, %u tensors\n",
           (double)ws.nbytes / (1024.0 * 1024.0), ws.n_tensors);
    printf("layers        %u\n", c->n_layers);
    printf("hidden        %u  (%u heads x %u, %u KV heads)\n",
           c->hidden, c->n_heads, c->head_dim, c->n_kv_heads);
    printf("intermediate  %u\n", c->intermediate);
    printf("vocab         %u\n", c->vocab);
    printf("max positions %u\n", c->n_pos_max);
    printf("norm eps      %.3g\n", (double)c->rms_eps);

    switch (c->pos_kind) {
        case SPEKI_W_POS_ROPE:
            printf("positions     rope, theta %.1f\n", (double)c->rope_theta);
            break;
        case SPEKI_W_POS_ALIBI:
            printf("positions     ALiBi (distance bias, no table)\n");
            break;
        case SPEKI_W_POS_LEARNED:
            printf("positions     learned absolute table\n");
            break;
        default:
            printf("positions     none (causal mask only)\n");
            break;
    }

    printf("attention     %s\n",
           (c->flags & SPEKI_W_FLAG_BI) ? "bidirectional (encoder)" : "causal");
    // An encoder has no output projection, so the tied flag says nothing about
    // it. Printing "separate lm_head" there would suggest a matrix that does
    // not exist.
    if (c->flags & SPEKI_W_FLAG_BI)
        printf("embeddings    no output projection (encoder)\n");
    else
        printf("embeddings    %s\n", (c->flags & SPEKI_W_FLAG_TIED)
                                      ? "tied to lm_head"
                                      : "separate lm_head");

    printf("\n%-50s %-4s %10s  shape\n", "name", "type", "elements");
    unsigned long long total = 0, payload = 0;
    for (u32 i = 0; i < ws.n_tensors; i++) {
        Weight w;
        if (weights_get(&ws, i, &w) != SPEKI_W_OK) continue;

        char shape[64];
        int off = 0;
        shape[0] = 0;
        for (u32 d = 0; d < w.ndim && off < (int)sizeof shape - 12; d++)
            off += snprintf(shape + off, sizeof shape - (size_t)off,
                            d ? "x%u" : "%u", w.dim[d]);

        total += w.n_elems;
        payload += (unsigned long long)w.n_elems * (w.dtype == DT_F16 ? 2u : 4u);
        printf("%-50s %-4s %10u  %s\n", weights_name(&ws, i),
               w.dtype == DT_F16 ? "f16" : "f32", w.n_elems, shape);
    }

    printf("\nparams        %.2fM\n", (double)total / 1e6);
    printf("payload       %.1f MiB\n", (double)payload / (1024.0 * 1024.0));

    weights_close(&ws);
    return 0;
}

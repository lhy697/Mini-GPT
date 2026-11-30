#ifndef MINI_LLAMA_H
#define MINI_LLAMA_H

#include <stdint.h>
#include <stdio.h>

typedef struct LayerWeights LayerWeights;

typedef struct {
    size_t vocab, capacity, width, layer_count, heads, kv_heads, ffn_width;
    float eps, rope_base;
    float *embedding, *gamma, *lm_head;
    LayerWeights *layers;
} MiniLlama;

// A NULL values pointer marks the start of a layer, with its index in count.
typedef void (*ForwardTrace)(const char *name, const float *values, size_t count);

MiniLlama load_model(const char *path);
void free_model(MiniLlama *model);
uint32_t forward_greedy(const MiniLlama *model, const uint32_t *tokens, size_t count, ForwardTrace trace);

void fail(const char *message);
void check_magic(FILE *file, const char *expected);
uint32_t read_u32(FILE *file);
float read_f32(FILE *file);

#endif

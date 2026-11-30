#include "mini_llama.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct LayerWeights {
    float *attn_norm, *wq, *wk, *wv, *wo;
    float *ffn_norm, *wg, *wu, *wd;
};

void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static size_t multiply(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) fail("tensor size overflow");
    return a * b;
}

static float *allocate(size_t count) {
    float *values = malloc(multiply(count, sizeof(float)));
    if (!values) fail("allocation failed");
    return values;
}

static void read_exact(FILE *file, void *data, size_t count) {
    if (fread(data, 1, count, file) != count) fail("truncated input");
}

uint32_t read_u32(FILE *file) {
    unsigned char b[4];
    read_exact(file, b, 4);
    return (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
}

float read_f32(FILE *file) {
    uint32_t bits = read_u32(file);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float *read_weights(FILE *file, size_t count) {
    long start = ftell(file);
    if (start < 0 || fseek(file, 0, SEEK_END) != 0) fail("cannot seek weight data");
    long end = ftell(file);
    if (end < start || count > (size_t)(end - start) / 4 || fseek(file, start, SEEK_SET) != 0)
        fail("weight tensor exceeds file size");
    float *values = allocate(count);
    for (size_t index = 0; index < count; ++index) values[index] = read_f32(file);
    return values;
}

void check_magic(FILE *file, const char *expected) {
    char actual[8];
    read_exact(file, actual, 8);
    if (memcmp(actual, expected, 8)) fail("unknown file format");
}

static void rms(const float *input, const float *gamma, float *output, size_t t, size_t c, float eps) {
    for (size_t row = 0; row < t; ++row) {
        float square_sum = 0.0f;
        for (size_t i = 0; i < c; ++i) square_sum += input[row*c+i] * input[row*c+i];
        float scale = 1.0f / sqrtf(square_sum / (float)c + eps);
        for (size_t i = 0; i < c; ++i) output[row*c+i] = input[row*c+i] * scale * gamma[i];
    }
}

static void linear(const float *input, const float *weights, float *output, size_t t, size_t in, size_t out) {
    for (size_t row = 0; row < t; ++row) {
        for (size_t j = 0; j < out; ++j) {
            float sum = 0.0f;
            for (size_t i = 0; i < in; ++i) sum += input[row*in+i] * weights[j*in+i];
            output[row*out+j] = sum;
        }
    }
}

static void project_heads(const float *x, const float *weights, float *heads,
                          float *scratch, size_t t, size_t c, size_t h, size_t d) {
    linear(x, weights, scratch, t, c, h*d);
    for (size_t head = 0; head < h; ++head)
        for (size_t row = 0; row < t; ++row)
            memcpy(heads + (head*t+row)*d, scratch + (row*h+head)*d, d*sizeof(float));
}

static void rope(float *heads, size_t h, size_t t, size_t d, float base) {
    for (size_t head = 0; head < h; ++head) {
        for (size_t pos = 0; pos < t; ++pos) {
            float *vec = heads + (head*t+pos)*d;
            for (size_t i = 0; i < d; i += 2) {
                float angle = (float)pos * powf(base, -(float)i / (float)d);
                float cosine = cosf(angle), sine = sinf(angle);
                float a = vec[i], b = vec[i + 1];
                vec[i] = a*cosine - b*sine;
                vec[i + 1] = a*sine + b*cosine;
            }
        }
    }
}

static void attention(const float *q, const float *k, const float *v, float *weights,
                      float *merged, size_t h, size_t kv, size_t t, size_t d) {
    for (size_t head = 0; head < h; ++head) {
        size_t kv_head = head / (h / kv);
        for (size_t i = 0; i < t; ++i) {
            float *row = weights + (head*t+i)*t;
            float max_score = -INFINITY;
            for (size_t j = 0; j <= i; ++j) {
                float score = 0.0f;
                for (size_t n = 0; n < d; ++n) score += q[(head*t+i)*d+n] * k[(kv_head*t+j)*d+n];
                row[j] = score / sqrtf((float)d);
                max_score = fmaxf(max_score, row[j]);
            }
            float sum = 0.0f;
            for (size_t j = 0; j <= i; ++j) {
                row[j] = expf(row[j] - max_score);
                sum += row[j];
            }
            for (size_t j = 0; j < t; ++j) row[j] = j <= i ? row[j] / sum : 0.0f;
            for (size_t n = 0; n < d; ++n) {
                float value = 0.0f;
                for (size_t j = 0; j <= i; ++j) value += row[j] * v[(kv_head*t+j)*d+n];
                merged[(i*h+head)*d+n] = value;
            }
        }
    }
}

MiniLlama load_model(const char *path) {
    if (sizeof(float) != 4 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128)
        fail("IEEE binary32 float required");
    FILE *weights = fopen(path, "rb");
    if (!weights) fail("cannot open weight file");

    check_magic(weights, "MILLAW01");
    uint32_t version = read_u32(weights), header_size = read_u32(weights);
    size_t vocab = read_u32(weights), capacity = read_u32(weights), c = read_u32(weights);
    size_t layers = read_u32(weights), h = read_u32(weights), kv = read_u32(weights), f = read_u32(weights);
    uint32_t flags = read_u32(weights);
    float eps = read_f32(weights), base = read_f32(weights);
    if (version != 1 || header_size != 56 || flags || !vocab || !capacity || !c || !layers ||
        !h || !kv || !f || c % h || h % kv || (c/h) % 2 || !(eps > 0.0f) || !(base > 0.0f) ||
        !isfinite(eps) || !isfinite(base))
        fail("invalid weight header");

    long start = ftell(weights);
    if (start < 0 || fseek(weights, 0, SEEK_END) != 0) fail("cannot seek weight data");
    long end = ftell(weights);
    // Each layer contains nine nonempty FP32 tensors.
    if (end < start || layers > (size_t)(end - start) / 36 || fseek(weights, start, SEEK_SET) != 0)
        fail("invalid weight payload size");

    MiniLlama model = {
        .vocab = vocab, .capacity = capacity, .width = c, .layer_count = layers,
        .heads = h, .kv_heads = kv, .ffn_width = f, .eps = eps, .rope_base = base,
    };
    model.embedding = read_weights(weights, multiply(vocab, c));
    model.layers = malloc(multiply(layers, sizeof(*model.layers)));
    if (!model.layers) fail("allocation failed");
    size_t kv_width = kv * (c/h);
    for (size_t i = 0; i < layers; ++i) {
        LayerWeights *layer = &model.layers[i];
        layer->attn_norm = read_weights(weights, c);
        layer->wq = read_weights(weights, multiply(c,c));
        layer->wk = read_weights(weights, multiply(kv_width,c));
        layer->wv = read_weights(weights, multiply(kv_width,c));
        layer->wo = read_weights(weights, multiply(c,c));
        layer->ffn_norm = read_weights(weights, c);
        layer->wg = read_weights(weights, multiply(f,c));
        layer->wu = read_weights(weights, multiply(f,c));
        layer->wd = read_weights(weights, multiply(c,f));
    }
    model.gamma = read_weights(weights, c);
    model.lm_head = read_weights(weights, multiply(vocab,c));
    if (fgetc(weights) != EOF) fail("unexpected excess weight payload");
    if (ferror(weights)) fail("cannot read weight file");
    fclose(weights);
    return model;
}

void free_model(MiniLlama *model) {
    for (size_t i = 0; i < model->layer_count; ++i) {
        LayerWeights *layer = &model->layers[i];
        free(layer->attn_norm); free(layer->wq); free(layer->wk); free(layer->wv); free(layer->wo);
        free(layer->ffn_norm); free(layer->wg); free(layer->wu); free(layer->wd);
    }
    free(model->layers);
    free(model->embedding);
    free(model->gamma);
    free(model->lm_head);
}

static void trace_tensor(ForwardTrace trace, const char *name, const float *data, size_t count) {
    if (trace) trace(name, data, count);
}

uint32_t forward_greedy(const MiniLlama *model, const uint32_t *tokens, size_t t, ForwardTrace trace) {
    if (!t || t > model->capacity) fail("invalid context length");
    size_t vocab = model->vocab, c = model->width, h = model->heads;
    size_t kv = model->kv_heads, f = model->ffn_width;
    float eps = model->eps, base = model->rope_base;
    size_t d = c/h, tc = multiply(t, c), tk = multiply(t, kv*d), tf = multiply(t, f);
    float *x = allocate(tc), *norm = allocate(tc), *scratch = allocate(tc), *projected = allocate(tc);
    float *q = allocate(tc), *k = allocate(tk), *v = allocate(tk);
    float *probabilities = allocate(multiply(multiply(h, t), t));
    float *gate = allocate(tf), *up = allocate(tf);
    for (size_t i = 0; i < t; ++i) {
        size_t id = tokens[i];
        if (id >= vocab) fail("token ID outside vocabulary");
        memcpy(x+i*c, model->embedding+id*c, c*sizeof(float));
    }
    trace_tensor(trace, "token_embedding", x, tc);

    for (size_t layer_index = 0; layer_index < model->layer_count; ++layer_index) {
        const LayerWeights *layer = &model->layers[layer_index];
        trace_tensor(trace, "layer", NULL, layer_index);
        rms(x, layer->attn_norm, norm, t, c, eps);
        trace_tensor(trace, "attention_norm", norm, tc);
        project_heads(norm, layer->wq, q, scratch, t, c, h, d);
        project_heads(norm, layer->wk, k, scratch, t, c, kv, d);
        project_heads(norm, layer->wv, v, scratch, t, c, kv, d);
        trace_tensor(trace, "q", q, tc);
        trace_tensor(trace, "k", k, tk);
        trace_tensor(trace, "v", v, tk);
        rope(q, h, t, d, base);
        rope(k, kv, t, d, base);
        trace_tensor(trace, "q_rope", q, tc);
        trace_tensor(trace, "k_rope", k, tk);
        attention(q, k, v, probabilities, scratch, h, kv, t, d);
        trace_tensor(trace, "attention_weights", probabilities, h*t*t);
        linear(scratch, layer->wo, projected, t, c, c);
        trace_tensor(trace, "attention_output", projected, tc);
        for (size_t i = 0; i < tc; ++i) x[i] += projected[i];
        trace_tensor(trace, "after_attention", x, tc);

        rms(x, layer->ffn_norm, norm, t, c, eps);
        trace_tensor(trace, "ffn_norm", norm, tc);
        linear(norm, layer->wg, gate, t, c, f);
        linear(norm, layer->wu, up, t, c, f);
        trace_tensor(trace, "gate", gate, tf);
        trace_tensor(trace, "up", up, tf);
        for (size_t i = 0; i < tf; ++i) gate[i] *= 1.0f / (1.0f + expf(-gate[i]));
        trace_tensor(trace, "silu_gate", gate, tf);
        for (size_t i = 0; i < tf; ++i) gate[i] *= up[i];
        trace_tensor(trace, "gated_features", gate, tf);
        linear(gate, layer->wd, projected, t, f, c);
        trace_tensor(trace, "ffn_output", projected, tc);
        for (size_t i = 0; i < tc; ++i) x[i] += projected[i];
        trace_tensor(trace, "block_output", x, tc);
    }

    float *logits = allocate(multiply(t,vocab));
    rms(x, model->gamma, norm, t, c, eps);
    trace_tensor(trace, "final_norm", norm, tc);
    linear(norm, model->lm_head, logits, t, c, vocab);
    trace_tensor(trace, "logits", logits, t*vocab);
    const float *last = logits + (t-1)*vocab;
    size_t greedy = 0;
    for (size_t i = 1; i < vocab; ++i) if (last[i] > last[greedy]) greedy = i;

    free(x); free(norm); free(scratch); free(projected); free(q); free(k); free(v);
    free(probabilities); free(gate); free(up); free(logits);
    return (uint32_t)greedy;
}

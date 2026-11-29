#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float worst_absolute, worst_relative;
static size_t checked;

static void fail(const char *message) {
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

static uint32_t read_u32(FILE *file) {
    unsigned char b[4];
    read_exact(file, b, 4);
    return (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
}

static float read_f32(FILE *file) {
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

static void check_magic(FILE *file, const char *expected) {
    char actual[8];
    read_exact(file, actual, 8);
    if (memcmp(actual, expected, 8)) fail("unknown file format");
}

static void verify(FILE *reference, const char *name, const float *actual, size_t count) {
    float max_abs = 0.0f, max_rel = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        float expected = read_f32(reference);
        float error = fabsf(actual[i] - expected);
        if (!isfinite(error) || error > 2e-5f + 1e-4f * fabsf(expected)) {
            fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", name, i, actual[i], expected);
            fail("numerical mismatch");
        }
        max_abs = fmaxf(max_abs, error);
        max_rel = fmaxf(max_rel, error / fmaxf(fabsf(expected), 1e-6f));
    }
    worst_absolute = fmaxf(worst_absolute, max_abs);
    worst_relative = fmaxf(worst_relative, max_rel);
    ++checked;
    printf("%-20s max_abs=%.3g max_rel=%.3g\n", name, max_abs, max_rel);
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

int main(int argc, char **argv) {
    if (argc != 3) fail("usage: verify_reference weights.bin golden_reference.bin");
    if (sizeof(float) != 4 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128)
        fail("IEEE binary32 float required");
    FILE *weights = fopen(argv[1], "rb"), *reference = fopen(argv[2], "rb");
    if (!weights || !reference) fail("cannot open weight or reference file");

    check_magic(weights, "MILLAW01");
    uint32_t version = read_u32(weights), header_size = read_u32(weights);
    size_t vocab = read_u32(weights), capacity = read_u32(weights), c = read_u32(weights);
    size_t layers = read_u32(weights), h = read_u32(weights), kv = read_u32(weights), f = read_u32(weights);
    uint32_t flags = read_u32(weights);
    float eps = read_f32(weights), base = read_f32(weights);
    if (version != 1 || header_size != 56 || flags || !vocab || !capacity || !c || !layers ||
        !h || !kv || !f || c % h || h % kv || (c/h) % 2 || !(eps > 0.0f) || !(base > 0.0f))
        fail("invalid weight header");
    check_magic(reference, "MILLREF1");
    if (read_u32(reference) != 1) fail("unsupported reference version");
    size_t t = read_u32(reference);
    if (read_u32(reference) != layers || !t || t > capacity) fail("invalid reference shape");

    size_t d = c/h, tc = multiply(t, c), tk = multiply(t, kv*d), tf = multiply(t, f);
    float *embedding = read_weights(weights, multiply(vocab, c));
    float *x = allocate(tc), *norm = allocate(tc), *scratch = allocate(tc), *projected = allocate(tc);
    float *q = allocate(tc), *k = allocate(tk), *v = allocate(tk);
    float *probabilities = allocate(multiply(multiply(h, t), t));
    float *gate = allocate(tf), *up = allocate(tf);
    for (size_t i = 0; i < t; ++i) {
        size_t id = read_u32(reference);
        if (id >= vocab) fail("token ID outside vocabulary");
        memcpy(x+i*c, embedding+id*c, c*sizeof(float));
    }
    free(embedding);
    verify(reference, "token_embedding", x, tc);

    for (size_t layer = 0; layer < layers; ++layer) {
        printf("Layer %zu\n", layer);
        float *attn_norm = read_weights(weights, c);
        float *wq = read_weights(weights, multiply(c,c));
        float *wk = read_weights(weights, multiply(kv*d,c));
        float *wv = read_weights(weights, multiply(kv*d,c));
        float *wo = read_weights(weights, multiply(c,c));
        float *ffn_norm = read_weights(weights, c);
        float *wg = read_weights(weights, multiply(f,c));
        float *wu = read_weights(weights, multiply(f,c));
        float *wd = read_weights(weights, multiply(c,f));

        rms(x, attn_norm, norm, t, c, eps);
        verify(reference, "attention_norm", norm, tc);
        project_heads(norm, wq, q, scratch, t, c, h, d);
        project_heads(norm, wk, k, scratch, t, c, kv, d);
        project_heads(norm, wv, v, scratch, t, c, kv, d);
        verify(reference, "q", q, tc);
        verify(reference, "k", k, tk);
        verify(reference, "v", v, tk);
        rope(q, h, t, d, base);
        rope(k, kv, t, d, base);
        verify(reference, "q_rope", q, tc);
        verify(reference, "k_rope", k, tk);
        attention(q, k, v, probabilities, scratch, h, kv, t, d);
        verify(reference, "attention_weights", probabilities, h*t*t);
        linear(scratch, wo, projected, t, c, c);
        verify(reference, "attention_output", projected, tc);
        for (size_t i = 0; i < tc; ++i) x[i] += projected[i];
        verify(reference, "after_attention", x, tc);

        rms(x, ffn_norm, norm, t, c, eps);
        verify(reference, "ffn_norm", norm, tc);
        linear(norm, wg, gate, t, c, f);
        linear(norm, wu, up, t, c, f);
        verify(reference, "gate", gate, tf);
        verify(reference, "up", up, tf);
        for (size_t i = 0; i < tf; ++i) gate[i] *= 1.0f / (1.0f + expf(-gate[i]));
        verify(reference, "silu_gate", gate, tf);
        for (size_t i = 0; i < tf; ++i) gate[i] *= up[i];
        verify(reference, "gated_features", gate, tf);
        linear(gate, wd, projected, t, f, c);
        verify(reference, "ffn_output", projected, tc);
        for (size_t i = 0; i < tc; ++i) x[i] += projected[i];
        verify(reference, "block_output", x, tc);
        free(attn_norm); free(wq); free(wk); free(wv); free(wo);
        free(ffn_norm); free(wg); free(wu); free(wd);
    }

    float *gamma = read_weights(weights, c);
    float *lm_head = read_weights(weights, multiply(vocab,c));
    float *logits = allocate(multiply(t,vocab));
    rms(x, gamma, norm, t, c, eps);
    verify(reference, "final_norm", norm, tc);
    linear(norm, lm_head, logits, t, c, vocab);
    verify(reference, "logits", logits, t*vocab);
    const float *last = logits + (t-1)*vocab;
    size_t greedy = 0;
    for (size_t i = 1; i < vocab; ++i) if (last[i] > last[greedy]) greedy = i;
    if (greedy != read_u32(reference)) fail("greedy token mismatch");
    if (fgetc(weights) != EOF || fgetc(reference) != EOF) fail("unexpected excess file payload");
    printf("PASS: %zu float tensors, max_abs=%.3g max_rel=%.3g, greedy ID=%zu\n",
           checked, worst_absolute, worst_relative, greedy);

    free(x); free(norm); free(scratch); free(projected); free(q); free(k); free(v);
    free(probabilities); free(gate); free(up); free(gamma); free(lm_head); free(logits);
    fclose(weights);
    fclose(reference);
    return EXIT_SUCCESS;
}

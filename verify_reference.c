#include "mini_llama.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>

static FILE *reference;
static float worst_absolute, worst_relative;
static size_t checked;

static void verify(const char *name, const float *actual, size_t count) {
    if (!actual) {
        printf("Layer %zu\n", count);
        return;
    }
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

int main(int argc, char **argv) {
    if (argc != 3) fail("usage: verify_reference weights.bin golden_reference.bin");
    MiniLlama model = load_model(argv[1]);
    reference = fopen(argv[2], "rb");
    if (!reference) fail("cannot open reference file");

    check_magic(reference, "MILLREF1");
    if (read_u32(reference) != 1) fail("unsupported reference version");
    size_t t = read_u32(reference);
    if (read_u32(reference) != model.layer_count || !t || t > model.capacity)
        fail("invalid reference shape");

    uint32_t *tokens = calloc(t, sizeof(*tokens));
    if (!tokens) fail("allocation failed");
    for (size_t i = 0; i < t; ++i) tokens[i] = read_u32(reference);
    uint32_t greedy = forward_greedy(&model, tokens, t, verify);
    if (greedy != read_u32(reference)) fail("greedy token mismatch");
    if (fgetc(reference) != EOF) fail("unexpected excess file payload");
    if (ferror(reference)) fail("cannot read reference file");
    printf("PASS: %zu float tensors, max_abs=%.3g max_rel=%.3g, greedy ID=%" PRIu32 "\n",
           checked, worst_absolute, worst_relative, greedy);

    free(tokens);
    free_model(&model);
    fclose(reference);
    return EXIT_SUCCESS;
}

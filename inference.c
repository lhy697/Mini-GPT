#include "mini_llama.h"

#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4) fail("usage: inference weights.bin 'UTF-8 prompt' max_new_tokens");
    const unsigned char *prompt = (const unsigned char *)argv[2];
    size_t prompt_length = strlen(argv[2]);
    if (!prompt_length) fail("prompt must be nonempty");

    const char *count = argv[3];
    if (!*count || count[strspn(count, "0123456789")])
        fail("max_new_tokens must be a nonnegative integer");
    errno = 0;
    uintmax_t requested = strtoumax(count, NULL, 10);
    if (errno == ERANGE || requested > SIZE_MAX) fail("max_new_tokens is too large");

    MiniLlama model = load_model(argv[1]);
    size_t length = prompt_length < model.capacity ? prompt_length : model.capacity;
    size_t extra = model.capacity - length;
    size_t slots = length + (requested < extra ? (size_t)requested : extra);
    uint32_t *tokens = calloc(slots, sizeof(*tokens));
    if (!tokens) fail("allocation failed");
    for (size_t i = 0; i < length; ++i) tokens[i] = prompt[prompt_length - length + i];

    for (size_t i = 0; i < requested; ++i) {
        // shortcut: recompute the rolling window each step, add a KV cache if decode cost matters.
        uint32_t next = forward_greedy(&model, tokens, length, NULL);
        if (printf("%s%" PRIu32, i ? " " : "", next) < 0) fail("cannot write output");
        if (length == model.capacity) {
            memmove(tokens, tokens + 1, (length - 1) * sizeof(*tokens));
            --length;
        }
        tokens[length++] = next;
    }
    if (putchar('\n') == EOF || fflush(stdout) == EOF) fail("cannot write output");
    free(tokens);
    free_model(&model);
    return EXIT_SUCCESS;
}

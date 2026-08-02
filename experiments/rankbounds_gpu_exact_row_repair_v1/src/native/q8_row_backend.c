/*
 * Thin batch wrapper around the pinned llama.cpp Q8_0 x Q8_0 AVX2/FMA
 * primitives.  It intentionally performs only expert row dots.  Routing and
 * residual addition are audited separately in their captured f32 order.
 */

#include "ggml-quants.h"
#include "ggml-cpu.h"
#include "ggml-cpu/quants.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

#define INPUT_WIDTH 512
#define BLOCKS_PER_ROW (INPUT_WIDTH / QK8_0)

static int read_exact(FILE * stream, void * destination, size_t bytes) {
    return fread(destination, 1, bytes, stream) == bytes;
}

static int write_exact(FILE * stream, const void * source, size_t bytes) {
    return fwrite(source, 1, bytes, stream) == bytes;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s ROWS RAW_Q8_ROWS F32_ACTIVATION F32_OUTPUT\n", argv[0]);
        return 2;
    }

    char * end = NULL;
    errno = 0;
    const long parsed_rows = strtol(argv[1], &end, 10);
    if (errno != 0 || end == argv[1] || *end != '\0' || parsed_rows <= 0) {
        fprintf(stderr, "invalid row count: %s\n", argv[1]);
        return 2;
    }
    const size_t rows = (size_t) parsed_rows;

    FILE * weights = fopen(argv[2], "rb");
    FILE * activation_file = fopen(argv[3], "rb");
    FILE * output = fopen(argv[4], "wb");
    if (weights == NULL || activation_file == NULL || output == NULL) {
        fprintf(stderr, "cannot open one or more input/output files\n");
        if (weights != NULL) fclose(weights);
        if (activation_file != NULL) fclose(activation_file);
        if (output != NULL) fclose(output);
        return 3;
    }

    float activation[INPUT_WIDTH];
    block_q8_0 activation_q8[BLOCKS_PER_ROW];
    block_q8_0 row_q8[BLOCKS_PER_ROW];
    if (!read_exact(activation_file, activation, sizeof(activation))) {
        fprintf(stderr, "activation file is short\n");
        fclose(weights);
        fclose(activation_file);
        fclose(output);
        return 4;
    }
    if (fgetc(activation_file) != EOF) {
        fprintf(stderr, "activation file has trailing bytes\n");
        fclose(weights);
        fclose(activation_file);
        fclose(output);
        return 4;
    }

    /* Initializes the pinned fp16->fp32 lookup table used by the AVX2 dot. */
    ggml_cpu_init();
    quantize_row_q8_0(activation, activation_q8, INPUT_WIDTH);

    for (size_t row = 0; row < rows; ++row) {
        float value = 0.0f;
        if (!read_exact(weights, row_q8, sizeof(row_q8))) {
            fprintf(stderr, "weight file is short at row %zu\n", row);
            fclose(weights);
            fclose(activation_file);
            fclose(output);
            return 5;
        }
        ggml_vec_dot_q8_0_q8_0(
            INPUT_WIDTH,
            &value,
            0,
            row_q8,
            0,
            activation_q8,
            0,
            1
        );
        if (!write_exact(output, &value, sizeof(value))) {
            fprintf(stderr, "output write failed at row %zu\n", row);
            fclose(weights);
            fclose(activation_file);
            fclose(output);
            return 6;
        }
    }
    if (fgetc(weights) != EOF) {
        fprintf(stderr, "weight file has trailing bytes\n");
        fclose(weights);
        fclose(activation_file);
        fclose(output);
        return 5;
    }

    if (fclose(weights) != 0 || fclose(activation_file) != 0 || fclose(output) != 0) {
        fprintf(stderr, "close/flush failed\n");
        return 7;
    }
    return 0;
}

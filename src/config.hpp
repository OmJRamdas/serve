#pragma once
#include <cstddef>
#include <cstdint>

using std::size_t;

/*
 * The 28-byte header of a llama2.c checkpoint, read straight into this struct.
 * The field types must match the file (seven 4-byte ints) exactly.
 */
struct Config {
    std::int32_t dim;
    std::int32_t hidden_dim;
    std::int32_t n_layers;
    std::int32_t n_heads;
    std::int32_t n_kv_heads;
    std::int32_t vocab_size;     // negative in the file means a separate classifier
    std::int32_t seq_len;
};

static_assert(sizeof(Config) == 7 * 4, "Config must match the 28-byte checkpoint header");

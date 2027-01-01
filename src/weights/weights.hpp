#pragma once
#include "../config.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#
using std::size_t;
/*
 * All model weights, loaded from a llama2.c checkpoint (.bin).
 *
 * `data` owns the memory: it holds every float from the file. The `const T*`
 * fields below are not copies. Each one points to where that tensor starts
 * inside `data`, so they stay valid only while `data` is alive and is not
 * resized or reassigned. Pass a Weights by reference, never by value.
 *
 * Tensor order below is the order in the file (see memory_map_weights in
 * llama2.c's run.c). The file has no per-tensor headers, so the loader finds
 * each tensor by adding up sizes from Config:
 *   head_dim = dim / n_heads
 * "[n_layers, ...]" means one slice per layer, stored one after another.
 */
template <typename T>
struct Weights {
    // Owner of all the floats in the file. Filled once by the loader.
    void* mapping; 
    size_t mapping_size;

    // Embedding table, one row of `dim` values per token id. [vocab_size, dim]
    const T* token_embedding;

    // RMSNorm weights applied before attention, one vector per layer. [n_layers, dim]
    const T* rms_att;

    // Attention projections, stored as [out, in] per layer.
    const T* wq;   // queries: [n_layers, n_heads * head_dim, dim]
    const T* wk;   // keys:    [n_layers, n_kv_heads * head_dim, dim]
    const T* wv;   // values:  [n_layers, n_kv_heads * head_dim, dim]
    const T* wo;   // output projection after attention: [n_layers, dim, n_heads * head_dim]

    // RMSNorm weights applied before the MLP, one vector per layer. [n_layers, dim]
    const T* rms_ffn;

    // MLP (SwiGLU) projections: out = w2( silu(w1 x) * w3 x ), stored [out, in] per layer.
    const T* w1;   // gate projection: [n_layers, hidden_dim, dim]
    const T* w2;   // down projection: [n_layers, dim, hidden_dim]
    const T* w3;   // up projection:   [n_layers, hidden_dim, dim]

    // Final RMSNorm weights, applied once after the last layer. [dim]
    const T* rms_final;

    // Classifier: turns the final hidden vector into one logit per token. [vocab_size, dim]
    // When the config's vocab_size is positive, this is the SAME pointer as
    // token_embedding (shared weights), not a separate tensor in the file.
    const T* wcls;
};

template <typename T>
bool weight_loader(const char* path, Config& config, Weights<T>& weight) {

    FILE* fd;
    fd = fopen(path, "rb");

    if (fd == nullptr) { 
        std::fprintf(stderr, "Couldn't open file %s\n", path); 
        return false;
    }

    if (std::fread(&config, sizeof(Config), 1, fd) != 1) {
        std::fprintf(stderr, "Couldn't read file %s\n", path);
        return false;
    }

    bool shared_weights = config.vocab_size > 0 ? true : false; 
    config.vocab_size = std::abs(config.vocab_size);
    
    fseek(fd, 0, SEEK_END);
    size_t file_size = std::ftell(fd); 

    fclose(fd);
    
    int fdw = open(path, O_RDONLY); 
    if (fdw == -1) { 
        std::fprintf(stderr, "Couldn't open file %s\n", path);
        return false;
    }

    weight.mapping_size = static_cast<size_t>(file_size);

    weight.mapping = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fdw, 0);
    if (weight.mapping == MAP_FAILED) {
        std::fprintf(stderr, "mmap failed\n");
        close(fdw);
        return false; 
    }
    close(fdw);

    if (!memory_map_weights(weight, config, shared_weights)) {
        munmap(weight.mapping, weight.mapping_size);
        return false;
    }

    return true;
}

template <typename T>
void free_weight_mapping(Weights<T>& weight) {
    munmap(weight.mapping, weight.mapping_size);
}

// Points every tensor in `weight` at its place inside the mapping, in file order.
// Returns false if the sizes computed from `config` don't end exactly at the end of the file.
template <typename T>
bool memory_map_weights(Weights<T>& weight, const Config& config, bool shared_weights) {
    size_t dim      = config.dim;
    size_t hidden   = config.hidden_dim;
    size_t L        = config.n_layers;
    size_t vocab    = config.vocab_size;
    size_t head_dim = config.dim / config.n_heads;

    const char* base = static_cast<const char*>(weight.mapping);
    const T* p = reinterpret_cast<const T*>(base + sizeof(Config));   // skip the header

    weight.token_embedding = p;  p += vocab * dim;
    weight.rms_att         = p;  p += L * dim;
    weight.wq              = p;  p += L * dim * (config.n_heads * head_dim);
    weight.wk              = p;  p += L * dim * (config.n_kv_heads * head_dim);
    weight.wv              = p;  p += L * dim * (config.n_kv_heads * head_dim);
    weight.wo              = p;  p += L * (config.n_heads * head_dim) * dim;
    weight.rms_ffn         = p;  p += L * dim;
    weight.w1              = p;  p += L * dim * hidden;
    weight.w2              = p;  p += L * hidden * dim;
    weight.w3              = p;  p += L * dim * hidden;
    weight.rms_final       = p;  p += dim;

    p += config.seq_len * head_dim / 2;   // skip RoPE table (cos)
    p += config.seq_len * head_dim / 2;   // skip RoPE table (sin)

    weight.wcls = shared_weights ? weight.token_embedding : p;
    if (!shared_weights) p += vocab * dim;

    // must land exactly at the end of the file
    if (reinterpret_cast<const char*>(p) != base + weight.mapping_size) {
        std::fprintf(stderr, "weights size mismatch\n");
        return false;
    }
    return true;
}






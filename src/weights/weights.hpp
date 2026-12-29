#pragma once
#include "../config.hpp"
#include <cstddef>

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


// Opens `path`, reads the 28-byte header into `config`, then loads the tensors
// into `weights`. Returns false (after printing to stderr) on any failure.
template <typename T>
bool weight_loader(const char* path, Config& config, Weights<T>& weight);

template<typename T>
void free_weight_mapping(Weights<T>& weight);

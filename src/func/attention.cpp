#pragma once
#include "../kv_cache.hpp"
#include "math.cpp"
#include "softmax.cpp"
#include <cmath>

/*
 * Attention Implementation
 * */
template <typename T>
void attention(size_t layer, size_t pos, size_t n_heads, size_t n_kv_heads, size_t head_dim, const T* q, const kv_cache& cache, T* score, T* out) {

    size_t kv_mul = n_heads / n_kv_heads; 
    for (size_t h = 0; h < n_heads; h++) {
        size_t kv_head = h / kv_mul;
        const T* query = q + h * head_dim;
        T* out_h = out + h * head_dim;
        for (size_t p = 0; p <= pos; p++) {
            const T* key = cache.k(layer, p) + kv_head * head_dim;
            score[p] = dot(head_dim, key, query) / std::sqrt(T(head_dim));  
        }

        softmax(1, pos+1, score, score);
    
        for (size_t i = 0; i < head_dim; i++) {
            out_h[i] = 0;
        }

        for (size_t p = 0; p <= pos; p++) {
            const T* value = cache.v(layer, p) + kv_head * head_dim;
            for (size_t i = 0; i < head_dim; i++) {
                out_h[i] += score[p] * value[i];
            }
        }
    }
}

// TODO: Implement Flash Attention

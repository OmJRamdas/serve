#pragma once
#include <cstddef>
#include <cmath>

using std::size_t;


// Transpose A
// TODO: Optimize the memory accesses
template <typename T>
void transpose(size_t M, size_t P, const T* A, T* O) {
    for (size_t m = 0; m < M; m++) {
        for (size_t p = 0; p < P; p++) {
            O[p + m * P] = A[m + p * M];
        }
    }
}

/*
 * RoPE (rotary position embedding), applied in place at position `pos`.
 * q [n_heads * head_dim] and k [n_kv_heads * head_dim] for ONE token.
 *
 * Adjacent pairs (x[i], x[i+1]) are treated as a point in a plane and rotated
 * by angle = pos * freq (llama2.c convention):
 *   freq   = 1 / 10000^((i % head_dim) / head_dim)
 *   x[i]   = x0 * cos(angle) - x1 * sin(angle)
 *   x[i+1] = x0 * sin(angle) + x1 * cos(angle)
 * The angle comes straight from `pos`; no state is carried between tokens.
 * i % head_dim restarts the frequency at every head, so each head spans fast
 * to slow rotation.
 *
 * q and k are rotated by the same angle, so their dot product depends only on
 * the position difference. k has fewer heads than q, so only its first
 * n_kv_heads * head_dim values are rotated. v is not rotated.
 * k is cached after rotation and never rotated again.
 */
template <typename T>
void RoPE(size_t pos, size_t head_dim, size_t n_heads, size_t n_kv_heads, T* q, T* k) {
    const size_t q_dim = n_heads * head_dim;
    const size_t kv_dim = n_kv_heads * head_dim;

    for (size_t i = 0; i < q_dim; i+= 2) {
        const T freq = T(1) / std::pow(T(10000), T(i % head_dim) / T(head_dim));
        const T angle = T(pos) * freq; 
        const T c = std::cos(angle);
        const T s = std::sin(angle);

        const T q0 = q[i], q1  = q[i + 1];
        q[i] = q0 * c - q1 * s;
        q[i+1] = q0 * s + q1 * c;

        if (i < kv_dim) {
            const T k0 = k[i], k1 = k[i + 1]; 
            k[i] = k0 * c - k1 * s;
            k[i+1] = k0 * s + k1 * c;
        }
    }
}

/* dot prodcut function */
template <typename T>
T dot(size_t N, const T* A, const T* B) {
    T output = 0;
    for (size_t n = 0; n < N; n++) {
        output += A[n] * B[n];
    }

    return output;
}

/* Resdiual add */
template <typename T> 
void residual_add(const size_t N, T* X, const T* delta) {
    for (size_t i = 0; i < N; i++) {
        X[i] += delta[i];
    }
}

/* Elementwise mul */
template <typename T>
void elementwise_mul(const size_t N, const T* A, const T* B, T* Out) {
    for (size_t i = 0; i < N; i++) {
        Out[i] = A[i] * B[i]; 
    }
}




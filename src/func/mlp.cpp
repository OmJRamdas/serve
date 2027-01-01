#pragma once
#include "matmul.cpp"
#include "activation.cpp"
#include "math.cpp"
#include "norm.cpp"

/* MLP */
template <typename T> 
void swiglu_mlp(size_t dim, size_t hidden_dim, const T* rms_ffn,
                const T* w1, const T* w2, const T* w3, T* x, T* xb, T* h1, T* h3) {
    rmsnorm(1, dim, x, rms_ffn, xb);
    matmul(hidden_dim, dim, 1, w1, xb, h1);
    matmul(hidden_dim, dim, 1, w3, xb, h3);
    silu(hidden_dim, h1);
    elementwise_mul(hidden_dim, h1, h3, h1);
    matmul(dim, hidden_dim, 1, w2, h1, xb);
    residual_add(dim, x, xb);
}

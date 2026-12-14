#include <cstddef>
#include <cmath>

using std::size_t; 

/*
 * Relu
 */
template <typename T> 
T relu(const T in) {
    return (in < T(0) ? T(0) : in);
}

template <typename T>
void relu(size_t N, const T* in, T* out) {
    for (size_t n = 0; n < N; n++) {
        out[n] = relu<T>(in[n]);
    }
}

template <typename T>
void relu(size_t N, T* data) {
    for (size_t n = 0; n < N; n++) {
        data[n] = relu<T>(data[n]);
    }
}

/*
 * Sigmoid
 */
template <typename T>
T sigmoid(const T in) {
    return T(1) / (T(1) + std::exp(-in));
}

template <typename T>
void sigmoid(size_t N, const T* in, T* out) {
    for (size_t n = 0; n < N; n++) {
        out[n] = sigmoid<T>(in[n]);
    }
}

template <typename T>
void sigmoid(size_t N, T* data) {
    for (size_t n = 0; n < N; n++) {
        data[n] = sigmoid<T>(data[n]);
    }
}

/*
 * Silu
 */
template <typename T>
T silu(const T in) {
    return in * sigmoid(in);
}

template <typename T>
void silu(size_t N, const T* in, T* out) {
    for (size_t n = 0; n < N; n++) {
        out[n] = silu<T>(in[n]);
    }
}

template <typename T>
void silu(size_t N, T* data) {
    for (size_t n = 0; n < N; n++) {
        data[n] = silu<T>(data[n]);
    }
}

#include <cstddef>

using std::size_t;

/*
 * This function does a matmul of A * B stored in C
 * C = A * B
 * A [N,P] and B [P, M], C is [N, M]
 * C is allocated by the caller 
 */
template <typename T>
void matmul(size_t N, size_t P, size_t M, 
            const T* A, const T* B, T* C) {
   for(size_t n = 0; n < N; n++) {
       for (size_t m = 0; m < M; m++) {
           T value = 0;
           for (size_t p = 0; p < P; p++) {
               size_t index_A = n * P + p;
               size_t index_B = p * M + m;
               value += A[index_A] * B[index_B];
            }
           size_t index_C = n*M + m;
           C[index_C] = value;
       }
   }
}

template <typename T>
void matvec(size_t out_dim, size_t in_dim, const T* W, const T* x, T* y) {
    for (size_t out = 0; out < out_dim; out++) {
        T value = 0;
        for (size_t in = 0; in < in_dim; in++) { 
            size_t index = out * in_dim + in; 
            value += W[index] * x[in];
        }
        y[out] = value;
    }
}


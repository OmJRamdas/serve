#include <cstddef>

using std::size_t;

/*
 * Add bias b [M] to a matrix C [N,M] 
 */
template <typename T>
void bias_add(size_t N, size_t M, const T* b,
              T* C) {
    for (size_t n = 0; n < N; n++) {
        for (size_t m = 0; m < M; m++) {
             C[n * M + m] += b[m];
        }
    }
}

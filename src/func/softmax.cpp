#include <cstddef>
#include <cmath>
#include <algorithm>

using std::size_t; 

/*
 * Softmax of each row of X, written to out.
 *   out[n][d] = exp(X[n][d] - max(X[n])) / sum_j exp(X[n][j] - max(X[n]))
 * X [N, D], out [N, D]; all row-major. out is allocated by the caller and
 * may be the same pointer as X.
 *
 * What it is: turns a row of arbitrary scores (logits) into probabilities
 * that are positive and sum to 1. Larger scores get larger probabilities.
 * Used for attention weights and for next-token probabilities.
 *
 * Why subtract the max: softmax only depends on differences between scores,
 * so subtracting the row max does not change the result. It does keep every
 * exp() argument <= 0, so exp() cannot overflow (float overflows near x = 89).
 *
 * Steps per row: 1) find the max, 2) exp(x - max) and their sum,
 * 3) multiply by 1/sum (one division per row instead of D).
 */
template <typename T>
void softmax(size_t N, size_t D, T* X, T* out) {
    for (size_t n = 0; n < N; n++) {
        T* row = X + n * D;
        T* o = out + n * D;

        // find max m
        T m = row[0];
        for (size_t d = 1; d < D; d++) {
            m = std::max(m, row[d]); 
        }
        
        T sum = T(0);
        for (size_t d = 0; d < D; d++) {
            o[d] = std::exp(row[d] - m);
            sum += o[d];
        }

        T inv = 1 / sum;

        for (size_t d = 0; d < D; d++) {
            o[d] *= inv;
        }
    }
}

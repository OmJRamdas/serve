#include <cstddef>
#include <cmath>

using std::size_t;

/*
 * RMSNorm of each row of X, scaled by weights g, written to out.
 *   out[n][d] = X[n][d] / sqrt(mean(X[n]^2) + eps) * g[d]
 * X [N, D], g [D], out [N, D]; all row-major.
 * out is allocated by the caller and may be the same pointer as X.
 * eps is a small positive constant that avoids dividing by zero.
 */
template <typename T>
void rmsnorm(size_t N, size_t D, const T* X, const T* g,
             T* out, T eps = T(1e-5)) {
    
    for (size_t n = 0; n < N; n++)  {
        const T* row = X + n * D;
        T* out_row = out + n * D;
        T sum = 0;

        for (size_t d = 0; d < D; d++) {
            sum += row[d] * row[d];
        }

        T scale = T(1) / std::sqrt(sum / T(D) + eps);

        for (size_t d = 0; d < D; d++) {
            out_row[d] = row[d] * scale * g[d];
        }
    }
}

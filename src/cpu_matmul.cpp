#include "cpu_matmul.hpp"

#include <algorithm>

namespace matrix {

void cpuMatMul(const float* A, const float* B, float* C, int N) {
    std::fill(C, C + N * N, 0.0f);
    for (int row = 0; row < N; ++row) {
        for (int k = 0; k < N; ++k) {
            float aVal = A[row * N + k];
            for (int col = 0; col < N; ++col) {
                C[row * N + col] += aVal * B[k * N + col];
            }
        }
    }
}

}  // namespace matrix

#include <cstdlib>
#include <iostream>
#include <vector>

#include "cpu_matmul.hpp"
#include "gpu_matmul_naive.cuh"
#include "gpu_matmul_optimized.cuh"
#include "utils.hpp"

int main() {
    const int N = 64;
    const std::size_t elements = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
    auto A = matrix::allocateMatrix(elements);
    auto B = matrix::allocateMatrix(elements);
    auto C_cpu = matrix::allocateMatrix(elements);
    auto C_gpu_naive = matrix::allocateMatrix(elements);
    auto C_gpu_opt = matrix::allocateMatrix(elements);

    matrix::fillRandom(A, -1.0f, 1.0f, 42);
    matrix::fillRandom(B, -1.0f, 1.0f, 84);

    matrix::cpuMatMul(A.data(), B.data(), C_cpu.data(), N);
    matrix::gpuMatMulNaive(A.data(), B.data(), C_gpu_naive.data(), N);
    matrix::gpuMatMulOptimized(A.data(), B.data(), C_gpu_opt.data(), N, 16);

    float diffNaive = 0.0f;
    float diffOpt = 0.0f;
    bool okNaive = matrix::almostEqual(C_cpu, C_gpu_naive, 1e-3f, &diffNaive);
    bool okOpt = matrix::almostEqual(C_cpu, C_gpu_opt, 1e-3f, &diffOpt);

    if (!okNaive || !okOpt) {
        std::cerr << "Test failed. diffs: naive=" << diffNaive << ", optimized=" << diffOpt << "\n";
        return EXIT_FAILURE;
    }

    std::cout << "All GPU matmul variants match CPU reference within tolerance." << std::endl;
    return EXIT_SUCCESS;
}

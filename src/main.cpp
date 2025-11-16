#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "cpu_matmul.hpp"
#include "gpu_matmul_naive.cuh"
#include "gpu_matmul_optimized.cuh"
#include "utils.hpp"

namespace {
struct BenchmarkResult {
    int size;
    double cpuUs;
    double gpuNaiveUs;
    double gpuOptimizedUs;
    float diffNaive;
    float diffOptimized;
};
}  // namespace

int main() {
    const std::vector<int> sizes = {512, 1024, 2048};
    std::vector<BenchmarkResult> results;
    results.reserve(sizes.size());

    std::cout << "Running cuda-matrix-optimizer on GPU: " << matrix::deviceName() << "\n";
    std::cout << "Benchmarking matrix multiplication for sizes 512, 1024, 2048" << "\n\n";

    for (int N : sizes) {
        const std::size_t elements = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
        auto A = matrix::allocateMatrix(elements);
        auto B = matrix::allocateMatrix(elements);
        auto C_cpu = matrix::allocateMatrix(elements);
        auto C_gpu = matrix::allocateMatrix(elements);
        auto C_gpu_opt = matrix::allocateMatrix(elements);

        matrix::fillRandom(A, -1.0f, 1.0f, /*seed=*/N);
        matrix::fillRandom(B, -1.0f, 1.0f, /*seed=*/N * 2);

        matrix::CpuTimer timer;
        timer.tic();
        matrix::cpuMatMul(A.data(), B.data(), C_cpu.data(), N);
        double cpuUs = timer.tocMicroseconds();

        float naiveMs = matrix::gpuMatMulNaive(A.data(), B.data(), C_gpu.data(), N);
        float optimizedMs = matrix::gpuMatMulOptimized(A.data(), B.data(), C_gpu_opt.data(), N, 32);

        float diffNaive = 0.0f;
        float diffOpt = 0.0f;
        bool validNaive = matrix::almostEqual(C_cpu, C_gpu, 1e-2f, &diffNaive);
        bool validOpt = matrix::almostEqual(C_cpu, C_gpu_opt, 1e-2f, &diffOpt);

        if (!validNaive || !validOpt) {
            std::cerr << "Validation failed for size " << N << " (diffs: naive=" << diffNaive
                      << ", optimized=" << diffOpt << ")\n";
            return EXIT_FAILURE;
        }

        results.push_back({N, cpuUs, naiveMs * 1000.0, optimizedMs * 1000.0, diffNaive, diffOpt});
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << std::left << std::setw(8) << "N" << std::setw(15) << "CPU (us)" << std::setw(18) << "GPU Naive (us)"
              << std::setw(20) << "GPU Optimized (us)" << std::setw(15) << "Speedup Naive"
              << std::setw(18) << "Speedup Optimized" << "\n";

    for (const auto& r : results) {
        double speedupNaive = r.cpuUs / r.gpuNaiveUs;
        double speedupOpt = r.cpuUs / r.gpuOptimizedUs;
        std::cout << std::left << std::setw(8) << r.size << std::setw(15) << r.cpuUs << std::setw(18) << r.gpuNaiveUs
                  << std::setw(20) << r.gpuOptimizedUs << std::setw(15) << speedupNaive << std::setw(18) << speedupOpt
                  << "\n";
    }

    std::cout << "\nAll implementations validated against CPU reference." << std::endl;

    return EXIT_SUCCESS;
}

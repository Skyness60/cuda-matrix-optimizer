#pragma once

#include <chrono>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace matrix {

namespace detail {
void checkCuda(cudaError_t err, const char* file, int line);
}

#define CUDA_CHECK(err) ::matrix::detail::checkCuda((err), __FILE__, __LINE__)

std::vector<float> allocateMatrix(std::size_t elements);
void fillRandom(std::vector<float>& data, float min = -1.0f, float max = 1.0f, unsigned seed = 0);
bool almostEqual(const std::vector<float>& a, const std::vector<float>& b, float epsilon = 1e-3f, float* maxDiff = nullptr);

struct CpuTimer {
    using clock = std::chrono::high_resolution_clock;
    clock::time_point start;
    void tic();
    double tocMicroseconds() const;
};

std::string deviceName();

}  // namespace matrix

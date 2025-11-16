#include "utils.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace matrix {
namespace detail {
void checkCuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error at " << file << ":" << line << ": " << cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}
}  // namespace detail

std::vector<float> allocateMatrix(std::size_t elements) {
    return std::vector<float>(elements, 0.0f);
}

void fillRandom(std::vector<float>& data, float min, float max, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(min, max);
    for (auto& v : data) {
        v = dist(gen);
    }
}

bool almostEqual(const std::vector<float>& a, const std::vector<float>& b, float epsilon, float* maxDiff) {
    if (a.size() != b.size()) {
        return false;
    }
    float localMax = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        if (diff > localMax) {
            localMax = diff;
        }
        if (diff > epsilon) {
            if (maxDiff) {
                *maxDiff = localMax;
            }
            return false;
        }
    }
    if (maxDiff) {
        *maxDiff = localMax;
    }
    return true;
}

void CpuTimer::tic() {
    start = clock::now();
}

double CpuTimer::tocMicroseconds() const {
    auto end = clock::now();
    return std::chrono::duration<double, std::micro>(end - start).count();
}

std::string deviceName() {
    cudaDeviceProp prop{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    return std::string(prop.name);
}

}  // namespace matrix

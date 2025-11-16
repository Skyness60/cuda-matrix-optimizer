#pragma once

#include <cuda_runtime.h>

namespace matrix {

float gpuMatMulOptimized(const float* h_A, const float* h_B, float* h_C, int N, int tileSize = 32);

}  // namespace matrix

#pragma once

#include <cuda_runtime.h>

namespace matrix {

float gpuMatMulNaive(const float* h_A, const float* h_B, float* h_C, int N, dim3 block = dim3(16, 16));

}  // namespace matrix

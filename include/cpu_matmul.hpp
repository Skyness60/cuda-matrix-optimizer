#pragma once

#include <cstddef>

namespace matrix {

void cpuMatMul(const float* A, const float* B, float* C, int N);

}  // namespace matrix

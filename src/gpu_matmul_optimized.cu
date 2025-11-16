#include "gpu_matmul_optimized.cuh"

#include <cuda_runtime.h>

#include <stdexcept>

#include "utils.hpp"

namespace matrix {
namespace {
__global__ void matMulTiledKernel(const float* A, const float* B, float* C, int N, int tileSize, int sharedStride) {
    extern __shared__ float shared[];
    float* tileA = shared;
    float* tileB = shared + tileSize * sharedStride;

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    float value = 0.0f;
    const int tiles = (N + tileSize - 1) / tileSize;

    for (int t = 0; t < tiles; ++t) {
        const int tiledCol = t * tileSize + threadIdx.x;
        const int tiledRow = t * tileSize + threadIdx.y;

        const int indexA = threadIdx.y * sharedStride + threadIdx.x;
        const int indexB = threadIdx.y * sharedStride + threadIdx.x;

        tileA[indexA] = (row < N && tiledCol < N) ? A[row * N + tiledCol] : 0.0f;
        tileB[indexB] = (col < N && tiledRow < N) ? B[tiledRow * N + col] : 0.0f;

        __syncthreads();

        for (int k = 0; k < tileSize; ++k) {
            value += tileA[threadIdx.y * sharedStride + k] * tileB[k * sharedStride + threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = value;
    }
}
}  // namespace

float gpuMatMulOptimized(const float* h_A, const float* h_B, float* h_C, int N, int tileSize) {
    if (tileSize * tileSize > 1024) {
        throw std::runtime_error("tileSize results in too many threads per block");
    }

    const std::size_t bytes = static_cast<std::size_t>(N) * static_cast<std::size_t>(N) * sizeof(float);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    dim3 block(tileSize, tileSize);
    dim3 grid((N + tileSize - 1) / tileSize, (N + tileSize - 1) / tileSize);
    const int sharedStride = tileSize + 1;  // padding avoids bank conflicts
    const std::size_t sharedBytes = 2 * tileSize * sharedStride * sizeof(float);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    matMulTiledKernel<<<grid, block, sharedBytes>>>(d_A, d_B, d_C, N, tileSize, sharedStride);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return milliseconds;
}

}  // namespace matrix

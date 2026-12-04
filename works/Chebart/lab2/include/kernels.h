#pragma once

#include <cuda_runtime.h>

struct MatrixShape {
  int m;
  int k;
  int n;
};

__global__ void NaiveMatmul(const float* d_a, const float* d_b, float* d_c,
                            MatrixShape shape, unsigned int tile_columns);

__global__ void TiledMatmul(const float* d_a, const float* d_b, float* d_c,
                            MatrixShape shape, unsigned int tile_columns);

// Параметры отдельного эксперимента с банками shared memory.
inline constexpr int BANK_THREADS = 256;
inline constexpr int BANK_WIDTH = 32;
inline constexpr int BANK_READS = 256;

__global__ void ReadSharedColumns(float* d_sums, int padding);

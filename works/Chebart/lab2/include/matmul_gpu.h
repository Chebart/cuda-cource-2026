#pragma once

#include <cstddef>

#include "utils.h"

inline constexpr int DEFAULT_TILE = 16;

struct DeviceMatrices {
  float* d_a = nullptr;
  float* d_b = nullptr;
  float* d_c = nullptr;
};

struct LaunchConfig {
  unsigned int num_blocks;
  unsigned int tile_columns;
  dim3 block;
  std::size_t shared_bytes;
  const char* mode;
};

struct TimingEvents {
  cudaEvent_t start = nullptr;
  cudaEvent_t h2d_done = nullptr;
  cudaEvent_t compute_done = nullptr;
  cudaEvent_t d2h_done = nullptr;
};

// Подготовка GPU и освобождение ресурсов.
void PrepareGpu(const InputMatrices& input, DeviceMatrices& device,
                TimingEvents& events, cublasHandle_t& handle,
                std::size_t result_size, const Options& options);

int ReleaseGpuResources(const DeviceMatrices& device,
                        const TimingEvents& events, cublasHandle_t handle);

// Настройка запуска и вычисление.
LaunchConfig MakeLaunch(MatrixShape shape, int tile, const char* mode);

void ComputeMatmul(const LaunchConfig& launch, MatrixShape shape,
                   const DeviceMatrices& device, cublasHandle_t handle);

RunTimes RunOnce(const InputMatrices& input, const DeviceMatrices& device,
                 std::vector<float>& h_c, const LaunchConfig& launch,
                 const TimingEvents& events, cublasHandle_t handle);

// Проверка результатов после копирования на CPU.
void CheckResult(const std::vector<float>& h_c);

double MaxDifference(const std::vector<float>& h_c,
                     const std::vector<float>& h_reference);

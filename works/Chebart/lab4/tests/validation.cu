#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kernels.h"
#include "loss.h"
#include "model.h"
#include "utils.h"

namespace {

constexpr std::array<int, 4> GRADIENT_INDICES{W1_OFFSET + 3, B1_OFFSET + 4,
                                              W2_OFFSET + 5, B2_OFFSET};
constexpr int STEP_BLOCK_SIZE = 64;

struct StepReference {
  int batch_size;
  std::array<float, 5> predictions;
  float mse;
  std::array<float, 4> gradients;
  std::array<float, 4> updated;
};

// Эталон PyTorch 2.9.1 CPU, torch.float32. Для p[i]=(i%7-3)/16:
// pred = tanh(x[:, None] * p[:16] + p[16:32]) @ p[32:48] + p[48].
// loss = mean((pred - y)**2); loss.backward(); updated = p - 0.05*p.grad.
constexpr StepReference FULL{
    5,
    {0.297408998f, 0.197052896f, 0.112481102f, 0.0282428861f, -0.0708916187f},
    0.476989359f,
    {0.231960416f, 0.0101862233f, -0.130049914f, -0.11428228f},
    {-0.0115980208f, 0.186990693f, -0.0559975058f, 0.193214118f}};
constexpr StepReference TAIL{
    1,
    {0.297408998f},
    1.20430648f,
    {0.506455839f, -0.2710962f, -0.72609216f, 2.19481802f},
    {-0.0253227931f, 0.201054811f, -0.026195392f, 0.0777590945f}};

void CheckClose(float actual, float expected, float atol, float rtol,
                const char* name) {
  if (!std::isfinite(actual) ||
      std::abs(actual - expected) > atol + rtol * std::abs(expected)) {
    throw std::runtime_error(std::string(name) + ": got " +
                             std::to_string(actual) + ", expected " +
                             std::to_string(expected));
  }
}

void CheckReduce() {
  const std::array<int, 6> sizes{1, 37, 256, 257, 513, 2049};
  const std::array<int, 2> blocks{64, 256};
  std::mt19937 random(17);
  std::uniform_real_distribution<float> distribution(0.0f, 2.0f);
  thrust::device_vector<float> d_values(sizes.back());
  thrust::device_vector<float> d_mse(1);
  float max_error = 0.0f;
  for (const int count : sizes) {
    std::vector<float> h_values(count);
    for (int idx = 0; idx < count; ++idx) {
      h_values[idx] =
          count == sizes.back() ? distribution(random) : (idx % 13 + 1) / 8.0f;
    }
    thrust::copy(h_values.begin(), h_values.end(), d_values.begin());
    const float expected =
        thrust::reduce(d_values.begin(), d_values.begin() + count, 0.0f) /
        count;
    for (const int block_size : blocks) {
      d_mse[0] = 0.0f;
      const int num_blocks = NumBlocksForFloat4(count, block_size);
      ReduceMse<<<num_blocks, block_size, block_size * sizeof(float)>>>(
          thrust::raw_pointer_cast(d_values.data()),
          thrust::raw_pointer_cast(d_mse.data()), count);
      CheckCuda(cudaGetLastError(), "launch Reduce check");
      const float actual = d_mse[0];
      CheckClose(actual, expected, 1e-6f, 1e-5f, "Reduce");
      max_error = std::max(max_error, std::abs(actual - expected));
    }
  }
  std::cout << "Reduce: 12 cases, max_abs_error=" << max_error << '\n';
}

struct StepBatch {
  const float* d_inputs;
  const float* d_targets;
  MseLoss loss;
  float* d_mse;
};

float MeasureLoss(Mlp& model, const StepBatch& batch, int batch_size) {
  const float* d_predictions = model.Forward(batch.d_inputs, batch_size);
  batch.loss.Forward(d_predictions, batch.d_targets, batch.d_mse, batch_size,
                     STEP_BLOCK_SIZE, model.stream);
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for check loss");
  float mse = 0.0f;
  CheckCuda(
      cudaMemcpy(&mse, batch.d_mse, sizeof(float), cudaMemcpyDeviceToHost),
      "download check loss");
  return mse;
}

void CheckStepResults(Mlp& model, const StepBatch& batch,
                      const StepReference& reference, float actual_mse,
                      const std::array<float, PARAMETER_COUNT>& h_parameters,
                      std::array<float, PARAMETER_COUNT>& h_gradients) {
  constexpr float ATOL = 2e-6f;
  constexpr float RTOL = 1e-4f;
  const int batch_size = reference.batch_size;

  CheckClose(actual_mse, reference.mse, ATOL, RTOL, "MSE");
  std::vector<float> predictions(batch_size);
  CheckCuda(cudaMemcpy(predictions.data(), model.d_predictions,
                       batch_size * sizeof(float), cudaMemcpyDeviceToHost),
            "download check predictions");
  for (int idx = 0; idx < batch_size; ++idx) {
    CheckClose(predictions[idx], reference.predictions[idx], ATOL, RTOL,
               "forward");
  }

  const float* d_prediction_gradients =
      batch.loss.Backward(model.d_predictions, batch.d_targets, batch_size,
                          STEP_BLOCK_SIZE, model.stream);
  model.Backward(batch.d_inputs, d_prediction_gradients, batch_size);
  SgdStep(model, LEARNING_RATE, false);
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for backward and SGD");
  std::array<float, PARAMETER_COUNT> h_updated{};
  CheckCuda(cudaMemcpy(h_gradients.data(), model.d_gradients,
                       sizeof(h_gradients), cudaMemcpyDeviceToHost),
            "download check gradients");
  CheckCuda(cudaMemcpy(h_updated.data(), model.d_parameters, sizeof(h_updated),
                       cudaMemcpyDeviceToHost),
            "download check updated parameters");

  for (std::size_t idx = 0; idx < GRADIENT_INDICES.size(); ++idx) {
    const int parameter = GRADIENT_INDICES[idx];
    CheckClose(h_gradients[parameter], reference.gradients[idx], ATOL, RTOL,
               "backward");
    CheckClose(h_updated[parameter], reference.updated[idx], ATOL, RTOL, "SGD");
  }
  for (int idx = 0; idx < PARAMETER_COUNT; ++idx) {
    CheckClose(h_updated[idx],
               h_parameters[idx] - LEARNING_RATE * h_gradients[idx], ATOL, RTOL,
               "SGD update");
  }
}

float CheckFiniteDifferences(
    Mlp& model, const StepBatch& batch, int batch_size,
    const std::array<float, PARAMETER_COUNT>& h_parameters,
    const std::array<float, PARAMETER_COUNT>& h_gradients) {
  constexpr float EPSILON = 1e-3f;
  constexpr float DIFFERENCE_TOLERANCE = 5e-4f;

  CheckCuda(cudaMemcpyAsync(model.d_parameters, h_parameters.data(),
                            sizeof(h_parameters), cudaMemcpyHostToDevice,
                            model.stream),
            "restore check weights");
  float max_difference = 0.0f;
  for (const int idx : GRADIENT_INDICES) {
    const float positive = h_parameters[idx] + EPSILON;
    const float negative = h_parameters[idx] - EPSILON;
    CheckCuda(
        cudaMemcpyAsync(model.d_parameters + idx, &positive, sizeof(float),
                        cudaMemcpyHostToDevice, model.stream),
        "perturb weight upward");
    const float plus = MeasureLoss(model, batch, batch_size);
    CheckCuda(
        cudaMemcpyAsync(model.d_parameters + idx, &negative, sizeof(float),
                        cudaMemcpyHostToDevice, model.stream),
        "perturb weight downward");
    const float minus = MeasureLoss(model, batch, batch_size);
    CheckCuda(
        cudaMemcpyAsync(model.d_parameters + idx, &h_parameters[idx],
                        sizeof(float), cudaMemcpyHostToDevice, model.stream),
        "restore perturbed weight");
    const float difference = (plus - minus) / (2 * EPSILON);
    CheckClose(difference, h_gradients[idx], DIFFERENCE_TOLERANCE, 0.0f,
               "finite difference");
    max_difference =
        std::max(max_difference, std::abs(difference - h_gradients[idx]));
  }
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for restored weights");
  return max_difference;
}

void CheckStep(Mlp& model, const StepReference& reference, int target_offset) {
  constexpr std::array<float, 5> H_INPUTS{-1.25f, -0.5f, 0.125f, 0.75f, 1.5f};
  constexpr std::array<float, 5> H_TARGETS{-0.8f, 0.25f, 0.0f, 0.5f, 0.9f};

  std::array<float, PARAMETER_COUNT> h_parameters{};
  for (int idx = 0; idx < PARAMETER_COUNT; ++idx) {
    h_parameters[idx] = (idx % 7 - 3) / 16.0f;
  }
  thrust::device_vector<float> inputs(H_INPUTS.begin(), H_INPUTS.end());
  thrust::device_vector<float> targets(H_TARGETS.size() + target_offset);
  thrust::copy(H_TARGETS.begin(), H_TARGETS.end(),
               targets.begin() + target_offset);
  thrust::device_vector<float> errors(H_INPUTS.size());
  thrust::device_vector<float> prediction_gradients(H_INPUTS.size());
  thrust::device_vector<float> loss(1);
  const StepBatch batch{
      thrust::raw_pointer_cast(inputs.data()),
      thrust::raw_pointer_cast(targets.data()) + target_offset,
      {thrust::raw_pointer_cast(errors.data()),
       thrust::raw_pointer_cast(prediction_gradients.data())},
      thrust::raw_pointer_cast(loss.data()),
  };
  const int batch_size = reference.batch_size;

  CheckCuda(cudaMemcpyAsync(model.d_parameters, h_parameters.data(),
                            sizeof(h_parameters), cudaMemcpyHostToDevice,
                            model.stream),
            "upload check parameters");
  const float actual_mse = MeasureLoss(model, batch, batch_size);
  std::array<float, PARAMETER_COUNT> h_gradients{};
  CheckStepResults(model, batch, reference, actual_mse, h_parameters,
                   h_gradients);
  const float max_difference = CheckFiniteDifferences(
      model, batch, batch_size, h_parameters, h_gradients);
  std::cout << "Step: batch=" << batch_size << " mse=" << actual_mse
            << " target_offset=" << target_offset
            << " dw1[3]=" << h_gradients[W1_OFFSET + 3]
            << " max_finite_difference_error=" << max_difference << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  Mlp model;
  try {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (argc == 3 && mode == "--initial") {
      WriteCheckpoint(argv[2], InitializeParameters(SEED));
      return 0;
    }
    if (argc == 2 && mode == "--reduce") {
      CheckReduce();
      return 0;
    }
    if (argc != 2 || mode != "--step") {
      std::cerr << "Usage: check_mlp --reduce | --step | --initial FILE\n";
      return 2;
    }
    PrepareModel(model, DEFAULT_BATCH_SIZE, true);
    CheckStep(model, FULL, 0);
    CheckStep(model, FULL, 1);
    CheckStep(model, TAIL, 0);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    ReleaseModel(model);
    return 1;
  }
  ReleaseModel(model);
  return 0;
}

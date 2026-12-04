#pragma once

#include "utils.h"

struct ReferenceMatrices {
  std::vector<double> expected;
  std::vector<double> magnitude;
};

ReferenceMatrices ComputeReference(const InputMatrices& input,
                                   cublasHandle_t handle);

int RunUtility(int argc, char** argv);

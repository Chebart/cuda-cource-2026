#include <nppcore.h>
#include <nppi_filtering_functions.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "npp_reference.h"

namespace {

void CheckNpp(NppStatus status, const char* operation) {
  if (status != NPP_SUCCESS) {
    throw std::runtime_error(std::string(operation) +
                             " failed: " + std::to_string(status));
  }
}

void ComputeNppGradients(const Image& grayscale,
                         std::vector<Npp16s>& h_horizontal,
                         std::vector<Npp16s>& h_vertical) {
  const int width = static_cast<int>(grayscale.width);
  const NppiSize roi{width - 2, static_cast<int>(grayscale.height) - 2};
  const int gradient_step = roi.width * static_cast<int>(sizeof(Npp16s));
  const std::size_t gradient_bytes = h_horizontal.size() * sizeof(Npp16s);
  const std::size_t image_bytes = grayscale.h_pixels.size();

  Npp8u* d_grayscale = nullptr;
  Npp16s* d_horizontal = nullptr;
  Npp16s* d_vertical = nullptr;
  try {
    CheckCuda(cudaMalloc(&d_grayscale, image_bytes), "allocate NPP input");
    CheckCuda(cudaMalloc(&d_horizontal, gradient_bytes),
              "allocate NPP horizontal gradient");
    CheckCuda(cudaMalloc(&d_vertical, gradient_bytes),
              "allocate NPP vertical gradient");
    CheckCuda(cudaMemcpy(d_grayscale, grayscale.h_pixels.data(), image_bytes,
                         cudaMemcpyHostToDevice),
              "copy NPP input to GPU");

    // Указываем первый внутренний пиксель (1, 1). Для окна 3×3
    // вокруг каждого пикселя из ROI все соседи остаются внутри изображения.
    const Npp8u* d_roi = d_grayscale + width + 1;
    NppStreamContext stream_context{};
    CheckNpp(nppGetStreamContext(&stream_context), "get NPP stream context");
    CheckNpp(nppiFilterSobelHoriz_8u16s_C1R_Ctx(
                 d_roi, width, d_horizontal, gradient_step, roi,
                 NPP_MASK_SIZE_3_X_3, stream_context),
             "NPP horizontal Sobel");
    CheckNpp(nppiFilterSobelVert_8u16s_C1R_Ctx(
                 d_roi, width, d_vertical, gradient_step, roi,
                 NPP_MASK_SIZE_3_X_3, stream_context),
             "NPP vertical Sobel");

    CheckCuda(cudaMemcpy(h_horizontal.data(), d_horizontal, gradient_bytes,
                         cudaMemcpyDeviceToHost),
              "copy horizontal gradient to CPU");
    CheckCuda(cudaMemcpy(h_vertical.data(), d_vertical, gradient_bytes,
                         cudaMemcpyDeviceToHost),
              "copy vertical gradient to CPU");
  } catch (...) {
    cudaFree(d_vertical);
    cudaFree(d_horizontal);
    cudaFree(d_grayscale);
    throw;
  }

  const cudaError_t vertical_status = cudaFree(d_vertical);
  const cudaError_t horizontal_status = cudaFree(d_horizontal);
  const cudaError_t grayscale_status = cudaFree(d_grayscale);
  CheckCuda(vertical_status, "free NPP vertical gradient");
  CheckCuda(horizontal_status, "free NPP horizontal gradient");
  CheckCuda(grayscale_status, "free NPP input");
}

}  // namespace

Image ComputeNppReference(const Image& grayscale) {
  Image edges{grayscale.width, grayscale.height, 1,
              std::vector<unsigned char>(grayscale.h_pixels.size(), 0)};
  if (grayscale.width < 3 || grayscale.height < 3) {
    return edges;
  }

  const unsigned roi_width = grayscale.width - 2;
  const unsigned roi_height = grayscale.height - 2;
  if (roi_width > std::numeric_limits<int>::max() / sizeof(Npp16s) ||
      grayscale.height >
          static_cast<unsigned>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Image is too large for the NPP reference");
  }

  const std::size_t roi_size = static_cast<std::size_t>(roi_width) * roi_height;
  std::vector<Npp16s> h_horizontal(roi_size);
  std::vector<Npp16s> h_vertical(roi_size);
  ComputeNppGradients(grayscale, h_horizontal, h_vertical);

  // Градиенты хранятся плотно, а выход имеет рамку шириной в один пиксель.
  for (unsigned y = 0; y < roi_height; ++y) {
    for (unsigned x = 0; x < roi_width; ++x) {
      const std::size_t roi_idx = static_cast<std::size_t>(y) * roi_width + x;
      const std::size_t idx =
          static_cast<std::size_t>(y + 1) * grayscale.width + x + 1;
      const int horizontal = h_horizontal[roi_idx];
      const int vertical = h_vertical[roi_idx];
      const double magnitude =
          std::sqrt(horizontal * horizontal + vertical * vertical);
      const int rounded = static_cast<int>(std::floor(magnitude + 0.5));
      edges.h_pixels[idx] = static_cast<unsigned char>(std::min(rounded, 255));
    }
  }
  return edges;
}

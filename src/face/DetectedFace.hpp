#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace facerec::face {

struct ImageSize {
  int width = 0;
  int height = 0;
};

struct BoundingBox {
  double x = 0.0;
  double y = 0.0;
  double width = 0.0;
  double height = 0.0;

  [[nodiscard]] BoundingBox normalized(ImageSize size) const {
    if (size.width <= 0 || size.height <= 0) return {};
    return {x / size.width, y / size.height, width / size.width, height / size.height};
  }

  [[nodiscard]] BoundingBox clamped(ImageSize size) const {
    const double nx = std::clamp(x, 0.0, static_cast<double>(size.width));
    const double ny = std::clamp(y, 0.0, static_cast<double>(size.height));
    const double maxW = std::max(0.0, static_cast<double>(size.width) - nx);
    const double maxH = std::max(0.0, static_cast<double>(size.height) - ny);
    return {nx, ny, std::clamp(width, 0.0, maxW), std::clamp(height, 0.0, maxH)};
  }

  [[nodiscard]] BoundingBox padded(double fraction, ImageSize size) const {
    const double dx = width * fraction;
    const double dy = height * fraction;
    const BoundingBox expanded{x - dx, y - dy, width + 2.0 * dx, height + 2.0 * dy};
    return expanded.clamped(size);
  }
};

struct DetectedFace {
  BoundingBox boxPixels;
  double confidence = 0.0;
  std::vector<double> landmarks;
};

}  // namespace facerec::face

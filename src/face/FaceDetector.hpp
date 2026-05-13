#pragma once

#include "face/DetectedFace.hpp"

#include <filesystem>
#include <vector>

namespace facerec::face {

class FaceDetector {
 public:
  virtual ~FaceDetector() = default;
  virtual std::vector<DetectedFace> detect(const std::filesystem::path& imagePath,
                                           int minFaceSize) = 0;
  virtual ImageSize imageSize(const std::filesystem::path& imagePath) = 0;
  virtual std::string modelName() const = 0;
  virtual std::string modelHash() const = 0;
};

}  // namespace facerec::face

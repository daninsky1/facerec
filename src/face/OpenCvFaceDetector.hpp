#pragma once

#include "face/FaceDetector.hpp"

namespace facerec::face {

class OpenCvFaceDetector final : public FaceDetector {
 public:
  explicit OpenCvFaceDetector(std::filesystem::path modelPath);
  std::vector<DetectedFace> detect(const std::filesystem::path& imagePath, int minFaceSize) override;
  ImageSize imageSize(const std::filesystem::path& imagePath) override;
  std::string modelName() const override;
  std::string modelHash() const override;

 private:
  std::filesystem::path modelPath_;
};

}  // namespace facerec::face

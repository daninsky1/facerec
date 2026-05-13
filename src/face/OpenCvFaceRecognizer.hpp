#pragma once

#include "face/FaceRecognizer.hpp"

namespace facerec::face {

class OpenCvFaceRecognizer final : public FaceRecognizer {
 public:
  explicit OpenCvFaceRecognizer(std::filesystem::path modelPath);
  FaceEmbedding embedFace(const std::filesystem::path& imagePath,
                          const BoundingBox& faceBox,
                          bool alignFaces) override;
  FaceEmbedding embedDetectedFace(const std::filesystem::path& imagePath,
                                  const DetectedFace& face);
  std::string modelName() const override;
  std::string modelHash() const override;
  std::string preprocessingVersion() const override;

 private:
  std::filesystem::path modelPath_;
};

}  // namespace facerec::face

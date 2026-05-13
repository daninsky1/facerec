#pragma once

#include "face/DetectedFace.hpp"
#include "face/Embedding.hpp"

#include <filesystem>
#include <string>

namespace facerec::face {

class FaceRecognizer {
 public:
  virtual ~FaceRecognizer() = default;
  virtual FaceEmbedding embedFace(const std::filesystem::path& imagePath,
                                  const BoundingBox& faceBox,
                                  bool alignFaces) = 0;
  virtual std::string modelName() const = 0;
  virtual std::string modelHash() const = 0;
  virtual std::string preprocessingVersion() const = 0;
};

}  // namespace facerec::face

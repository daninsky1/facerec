#pragma once

#include "face/DetectedFace.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace facerec::storage {

struct ManifestEntry {
  std::filesystem::path sourceImagePath;
  std::filesystem::path outputCropPath;
  std::filesystem::path clusterDirectory;
  face::BoundingBox boxPixels;
  face::BoundingBox normalizedBox;
  double similarityToRepresentative = 1.0;
  std::string detectorModelName;
  std::string detectorModelHash;
  std::string recognizerModelName;
  std::string recognizerModelHash;
  std::string preprocessingVersion;
  std::string extractionTimestamp;
  bool aligned = false;
  double padding = 0.0;
};

class ManifestWriter {
 public:
  virtual ~ManifestWriter() = default;
  virtual void write(const std::filesystem::path& path,
                     const std::vector<ManifestEntry>& entries) = 0;
};

class JsonManifestWriter final : public ManifestWriter {
 public:
  void write(const std::filesystem::path& path,
             const std::vector<ManifestEntry>& entries) override;
};

std::string manifestJson(const std::vector<ManifestEntry>& entries);

}  // namespace facerec::storage

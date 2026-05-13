#pragma once

#include "face/DetectedFace.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace facerec::metadata {

struct FaceRegion {
  std::string name;
  face::BoundingBox normalizedRect;
};

struct MwgArea {
  double centerX = 0.0;
  double centerY = 0.0;
  double width = 0.0;
  double height = 0.0;
};

struct MwgApplyOptions {
  std::filesystem::path imagePath;
  std::filesystem::path outputPath;
  bool sidecar = false;
  bool backup = false;
  bool force = false;
};

class MwgXmpWriter {
 public:
  virtual ~MwgXmpWriter() = default;
  virtual void write(const MwgApplyOptions& options, const std::vector<FaceRegion>& regions) = 0;
};

std::string mwgAreaXml(const FaceRegion& region);
MwgArea toMwgArea(const face::BoundingBox& normalizedTopLeftRect);

}  // namespace facerec::metadata

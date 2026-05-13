#pragma once

#include "metadata/MwgXmpWriter.hpp"

namespace facerec::metadata {

class ExifToolMwgXmpWriter final : public MwgXmpWriter {
 public:
  void write(const MwgApplyOptions& options, const std::vector<FaceRegion>& regions) override;
};

}  // namespace facerec::metadata

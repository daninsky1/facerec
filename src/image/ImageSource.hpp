#pragma once

#include <filesystem>
#include <vector>

namespace facerec::image {

class ImageSource {
 public:
  ImageSource(std::filesystem::path root, bool recursive);
  [[nodiscard]] std::vector<std::filesystem::path> images() const;

 private:
  std::filesystem::path root_;
  bool recursive_ = false;
};

}  // namespace facerec::image

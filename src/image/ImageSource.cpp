#include "image/ImageSource.hpp"

#include "utils/FileUtils.hpp"

namespace facerec::image {

ImageSource::ImageSource(std::filesystem::path root, bool recursive)
    : root_(std::move(root)), recursive_(recursive) {}

std::vector<std::filesystem::path> ImageSource::images() const {
  return utils::listImages(root_, recursive_);
}

}  // namespace facerec::image

#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace facerec::utils {

bool isImagePath(const std::filesystem::path& path);
std::vector<std::filesystem::path> listImages(const std::filesystem::path& root, bool recursive);
void ensureDirectory(const std::filesystem::path& path);
std::string jsonEscape(std::string_view text);
std::string xmlEscape(std::string_view text);
std::string isoTimestampUtc();
std::filesystem::path uniquePath(const std::filesystem::path& desired, bool force);

}  // namespace facerec::utils

#pragma once

#include <filesystem>
#include <string>

namespace facerec::utils {

std::string fnv1aFileHash(const std::filesystem::path& path);

}

#include "utils/FileUtils.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace facerec::utils {

bool isImagePath(const std::filesystem::path& path) {
  auto ext = path.extension().string();
  std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  static const std::unordered_set<std::string> extensions = {
      ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"};
  return extensions.contains(ext);
}

std::vector<std::filesystem::path> listImages(const std::filesystem::path& root, bool recursive) {
  if (!std::filesystem::exists(root)) throw std::runtime_error("input path does not exist: " + root.string());
  std::vector<std::filesystem::path> out;
  if (std::filesystem::is_regular_file(root)) {
    if (isImagePath(root)) out.push_back(root);
  } else if (recursive) {
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
      if (entry.is_regular_file() && isImagePath(entry.path())) out.push_back(entry.path());
    }
  } else {
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
      if (entry.is_regular_file() && isImagePath(entry.path())) out.push_back(entry.path());
    }
  }
  std::ranges::sort(out);
  return out;
}

void ensureDirectory(const std::filesystem::path& path) {
  if (path.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(path, ec);
  if (ec) throw std::runtime_error("failed to create directory " + path.string() + ": " + ec.message());
}

std::string jsonEscape(std::string_view text) {
  std::ostringstream os;
  for (char c : text) {
    switch (c) {
      case '\\': os << "\\\\"; break;
      case '"': os << "\\\""; break;
      case '\n': os << "\\n"; break;
      case '\r': os << "\\r"; break;
      case '\t': os << "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          os << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
        } else {
          os << c;
        }
    }
  }
  return os.str();
}

std::string xmlEscape(std::string_view text) {
  std::ostringstream os;
  for (char c : text) {
    switch (c) {
      case '&': os << "&amp;"; break;
      case '<': os << "&lt;"; break;
      case '>': os << "&gt;"; break;
      case '"': os << "&quot;"; break;
      case '\'': os << "&apos;"; break;
      default: os << c; break;
    }
  }
  return os.str();
}

std::string isoTimestampUtc() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
#if defined(_WIN32)
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  std::ostringstream os;
  os << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
  return os.str();
}

std::filesystem::path uniquePath(const std::filesystem::path& desired, bool force) {
  if (force || !std::filesystem::exists(desired)) return desired;
  throw std::runtime_error("refusing to overwrite existing path without --force: " + desired.string());
}

}  // namespace facerec::utils

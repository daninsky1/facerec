#include "utils/Hash.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>

namespace facerec::utils {

std::string fnv1aFileHash(const std::filesystem::path& path) {
  if (path.empty() || !std::filesystem::exists(path)) return "unavailable";
  std::ifstream in(path, std::ios::binary);
  if (!in) return "unavailable";
  uint64_t hash = 14695981039346656037ull;
  char c = 0;
  while (in.get(c)) {
    hash ^= static_cast<unsigned char>(c);
    hash *= 1099511628211ull;
  }
  std::ostringstream os;
  os << std::hex << std::setw(16) << std::setfill('0') << hash;
  return os.str();
}

}  // namespace facerec::utils

#pragma once

#include "face/Embedding.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace facerec::storage {

struct KnownFace {
  std::string personName;
  std::filesystem::path imagePath;
  face::FaceEmbedding embedding;
};

class KnownFacesIndex {
 public:
  void add(KnownFace face);
  [[nodiscard]] const std::vector<KnownFace>& faces() const;
  [[nodiscard]] std::pair<std::string, double> bestMatch(const face::FaceEmbedding& embedding,
                                                         double threshold) const;

 private:
  std::vector<KnownFace> faces_;
};

}  // namespace facerec::storage

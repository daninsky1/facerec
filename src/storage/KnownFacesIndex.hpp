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

struct MatchResult {
  std::string matchedName = "Unknown";
  std::string bestCandidateName = "Unknown";
  double bestSimilarity = 0.0;
  bool matched = false;
};

class KnownFacesIndex {
 public:
  void add(KnownFace face);
  [[nodiscard]] const std::vector<KnownFace>& faces() const;
  [[nodiscard]] MatchResult bestMatch(const face::FaceEmbedding& embedding,
                                      double threshold) const;

 private:
  std::vector<KnownFace> faces_;
};

}  // namespace facerec::storage

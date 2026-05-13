#include "storage/KnownFacesIndex.hpp"

namespace facerec::storage {

void KnownFacesIndex::add(KnownFace face) {
  faces_.push_back(std::move(face));
}

const std::vector<KnownFace>& KnownFacesIndex::faces() const {
  return faces_;
}

std::pair<std::string, double> KnownFacesIndex::bestMatch(const face::FaceEmbedding& embedding,
                                                          double threshold) const {
  std::string bestName = "Unknown";
  double bestScore = threshold;
  for (const auto& known : faces_) {
    const double score = face::cosineSimilarity(embedding, known.embedding);
    if (score >= bestScore) {
      bestScore = score;
      bestName = known.personName;
    }
  }
  if (bestName == "Unknown") return {"Unknown", 0.0};
  return {bestName, bestScore};
}

}  // namespace facerec::storage

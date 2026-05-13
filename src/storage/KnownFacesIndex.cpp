#include "storage/KnownFacesIndex.hpp"

namespace facerec::storage {

void KnownFacesIndex::add(KnownFace face) {
  faces_.push_back(std::move(face));
}

const std::vector<KnownFace>& KnownFacesIndex::faces() const {
  return faces_;
}

MatchResult KnownFacesIndex::bestMatch(const face::FaceEmbedding& embedding,
                                       double threshold) const {
  MatchResult result;
  double bestScore = -1.0;
  for (const auto& known : faces_) {
    const double score = face::cosineSimilarity(embedding, known.embedding);
    if (score > bestScore) {
      bestScore = score;
      result.bestCandidateName = known.personName;
      result.bestSimilarity = score;
    }
  }
  if (bestScore >= threshold) {
    result.matched = true;
    result.matchedName = result.bestCandidateName;
  }
  return result;
}

}  // namespace facerec::storage

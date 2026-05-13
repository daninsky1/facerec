#include "clustering/GreedyClusterer.hpp"

#include <iomanip>
#include <sstream>

namespace facerec::clustering {

std::string deterministicClusterName(size_t index) {
  std::ostringstream os;
  os << "unknown-person-" << std::setw(4) << std::setfill('0') << (index + 1);
  return os.str();
}

std::vector<FaceCluster> GreedyClusterer::cluster(const std::vector<ClusterItem>& items,
                                                  double threshold) {
  std::vector<FaceCluster> clusters;
  for (size_t i = 0; i < items.size(); ++i) {
    size_t best = clusters.size();
    double bestScore = threshold;
    for (size_t c = 0; c < clusters.size(); ++c) {
      const auto rep = clusters[c].itemIndexes.front();
      const double score = face::cosineSimilarity(items[i].embedding, items[rep].embedding);
      if (score >= bestScore) {
        bestScore = score;
        best = c;
      }
    }
    if (best == clusters.size()) {
      clusters.push_back({deterministicClusterName(clusters.size()), {i}});
    } else {
      clusters[best].itemIndexes.push_back(i);
    }
  }
  return clusters;
}

}  // namespace facerec::clustering

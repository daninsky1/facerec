#pragma once

#include "face/Embedding.hpp"

#include <string>
#include <vector>

namespace facerec::clustering {

struct ClusterItem {
  face::FaceEmbedding embedding;
  std::string label;
};

struct FaceCluster {
  std::string name;
  std::vector<size_t> itemIndexes;
};

class FaceClusterer {
 public:
  virtual ~FaceClusterer() = default;
  virtual std::vector<FaceCluster> cluster(const std::vector<ClusterItem>& items,
                                           double threshold) = 0;
};

std::string deterministicClusterName(size_t index);

}  // namespace facerec::clustering

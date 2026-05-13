#pragma once

#include "clustering/Clusterer.hpp"

namespace facerec::clustering {

class GreedyClusterer final : public FaceClusterer {
 public:
  std::vector<FaceCluster> cluster(const std::vector<ClusterItem>& items,
                                   double threshold) override;
};

}  // namespace facerec::clustering

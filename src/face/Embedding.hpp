#pragma once

#include <cmath>
#include <numeric>
#include <vector>

namespace facerec::face {

struct FaceEmbedding {
  std::vector<float> values;
};

inline double cosineSimilarity(const FaceEmbedding& a, const FaceEmbedding& b) {
  if (a.values.empty() || a.values.size() != b.values.size()) return 0.0;
  double dot = 0.0;
  double an = 0.0;
  double bn = 0.0;
  for (size_t i = 0; i < a.values.size(); ++i) {
    dot += static_cast<double>(a.values[i]) * b.values[i];
    an += static_cast<double>(a.values[i]) * a.values[i];
    bn += static_cast<double>(b.values[i]) * b.values[i];
  }
  if (an == 0.0 || bn == 0.0) return 0.0;
  return dot / (std::sqrt(an) * std::sqrt(bn));
}

}  // namespace facerec::face

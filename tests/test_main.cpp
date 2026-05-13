#include "cli/Args.hpp"
#include "clustering/GreedyClusterer.hpp"
#include "face/DetectedFace.hpp"
#include "face/Embedding.hpp"
#include "metadata/MwgXmpWriter.hpp"
#include "storage/KnownFacesIndex.hpp"
#include "storage/ManifestWriter.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

void requireNear(double actual, double expected, double eps, const std::string& message) {
  if (std::fabs(actual - expected) > eps) {
    throw std::runtime_error(message + " actual=" + std::to_string(actual));
  }
}

void testBoundingBoxNormalization() {
  const facerec::face::BoundingBox box{100, 50, 200, 100};
  const auto norm = box.normalized({1000, 500});
  requireNear(norm.x, 0.1, 1e-9, "normalized x");
  requireNear(norm.y, 0.1, 1e-9, "normalized y");
  requireNear(norm.width, 0.2, 1e-9, "normalized width");
  requireNear(norm.height, 0.2, 1e-9, "normalized height");
}

void testCropPadding() {
  const facerec::face::BoundingBox box{10, 10, 20, 20};
  const auto padded = box.padded(0.25, {100, 100});
  requireNear(padded.x, 5, 1e-9, "padded x");
  requireNear(padded.y, 5, 1e-9, "padded y");
  requireNear(padded.width, 30, 1e-9, "padded width");
  requireNear(padded.height, 30, 1e-9, "padded height");

  const auto clamped = facerec::face::BoundingBox{0, 0, 20, 20}.padded(0.5, {25, 25});
  requireNear(clamped.x, 0, 1e-9, "clamped x");
  requireNear(clamped.y, 0, 1e-9, "clamped y");
  requireNear(clamped.width, 25, 1e-9, "clamped width");
  requireNear(clamped.height, 25, 1e-9, "clamped height");
}

void testDeterministicClusterNaming() {
  require(facerec::clustering::deterministicClusterName(0) == "unknown-person-0001",
          "first cluster name");
  require(facerec::clustering::deterministicClusterName(18) == "unknown-person-0019",
          "nineteenth cluster name");
}

void testCosineSimilarity() {
  using facerec::face::FaceEmbedding;
  requireNear(facerec::face::cosineSimilarity(FaceEmbedding{{1, 0}}, FaceEmbedding{{1, 0}}),
              1.0, 1e-9, "same vector cosine");
  requireNear(facerec::face::cosineSimilarity(FaceEmbedding{{1, 0}}, FaceEmbedding{{0, 1}}),
              0.0, 1e-9, "orthogonal vector cosine");
}

void testManifestGeneration() {
  facerec::storage::ManifestEntry entry;
  entry.sourceImagePath = "photos/a.jpg";
  entry.outputCropPath = "known/unknown-person-0001/a_face0001.jpg";
  entry.clusterDirectory = "known/unknown-person-0001";
  entry.boxPixels = {1, 2, 3, 4};
  entry.normalizedBox = {0.1, 0.2, 0.3, 0.4};
  entry.detectorModelName = "yunet.onnx";
  entry.recognizerModelName = "sface.onnx";
  entry.extractionTimestamp = "2026-05-13T00:00:00Z";
  const auto json = facerec::storage::manifestJson({entry});
  require(json.find("\"version\": 1") != std::string::npos, "manifest version");
  require(json.find("photos/a.jpg") != std::string::npos, "manifest source");
  require(json.find("\"padding\"") != std::string::npos, "manifest padding");
}

void testMwgCoordinateConversion() {
  const auto area = facerec::metadata::toMwgArea({0.4, 0.2, 0.1, 0.3});
  requireNear(area.centerX, 0.45, 1e-9, "mwg center x");
  requireNear(area.centerY, 0.35, 1e-9, "mwg center y");
  requireNear(area.width, 0.1, 1e-9, "mwg width");
  requireNear(area.height, 0.3, 1e-9, "mwg height");
}

void testExtractRejectsApply() {
  std::vector<const char*> argv = {
      "facerec", "--extract", "--apply", "--input", "photos", "--known", "known"};
  bool rejected = false;
  try {
    facerec::cli::parseArgs(static_cast<int>(argv.size()), const_cast<char**>(argv.data()));
  } catch (const std::runtime_error& ex) {
    rejected = std::string(ex.what()).find("--apply is only valid") != std::string::npos;
  }
  require(rejected, "extract should reject apply");
}

void testExtractAcceptsPathValue() {
  std::vector<const char*> argv = {
      "facerec", "--extract", "photos", "--known", "known"};
  const auto options = facerec::cli::parseArgs(static_cast<int>(argv.size()),
                                               const_cast<char**>(argv.data()));
  require(options.extract, "extract mode should be enabled");
  require(options.input == "photos", "extract path should come from --extract value");
}

void testTagInputAndDefaultOutput() {
  std::vector<const char*> argv = {
      "facerec", "--known", "known", "--input", "photo.jpg"};
  const auto options = facerec::cli::parseArgs(static_cast<int>(argv.size()),
                                               const_cast<char**>(argv.data()));
  require(!options.extract, "tag mode should not be extract");
  require(options.input == "photo.jpg", "tag input should be set");
  require(options.output == "photo-output.jpg", "default file output");
}

void testKnownFacesBestCandidateBelowThreshold() {
  facerec::storage::KnownFacesIndex index;
  index.add({"Daniel", "daniel.jpg", {{1.0F, 0.0F}}});
  const auto result = index.bestMatch({{0.5F, 0.8660254F}}, 0.65);
  require(!result.matched, "below-threshold candidate should not match");
  require(result.matchedName == "Unknown", "below-threshold matched name");
  require(result.bestCandidateName == "Daniel", "below-threshold best candidate");
  requireNear(result.bestSimilarity, 0.5, 1e-6, "below-threshold best score");
}

}  // namespace

int main() {
  try {
    testBoundingBoxNormalization();
    testCropPadding();
    testDeterministicClusterNaming();
    testManifestGeneration();
    testCosineSimilarity();
    testMwgCoordinateConversion();
    testExtractRejectsApply();
    testExtractAcceptsPathValue();
    testTagInputAndDefaultOutput();
    testKnownFacesBestCandidateBelowThreshold();
  } catch (const std::exception& ex) {
    std::cerr << "test failed: " << ex.what() << '\n';
    return 1;
  }
  std::cout << "all tests passed\n";
  return 0;
}

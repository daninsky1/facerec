#include "workflows/TagWorkflow.hpp"

#include "face/OpenCvFaceDetector.hpp"
#include "face/OpenCvFaceRecognizer.hpp"
#include "metadata/ExifToolMwgXmpWriter.hpp"
#include "storage/KnownFacesIndex.hpp"
#include "utils/FileUtils.hpp"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace facerec::workflows {
namespace {

void validateModels(const cli::Options& options) {
  if (!options.detectorModel.empty() && !std::filesystem::exists(options.detectorModel)) {
    throw std::runtime_error("detector model does not exist: " + options.detectorModel.string());
  }
  if (!options.recognizerModel.empty() && !std::filesystem::exists(options.recognizerModel)) {
    throw std::runtime_error("recognizer model does not exist: " + options.recognizerModel.string());
  }
  if (options.backend != "cpu") {
    throw std::runtime_error("only --backend cpu is supported in this version");
  }
}

storage::KnownFacesIndex loadKnown(const cli::Options& options, face::OpenCvFaceRecognizer& recognizer) {
  storage::KnownFacesIndex index;
  if (!std::filesystem::exists(options.known)) {
    throw std::runtime_error("known-faces directory does not exist: " + options.known.string());
  }
  std::vector<std::filesystem::path> people;
  for (const auto& entry : std::filesystem::directory_iterator(options.known)) {
    if (entry.is_directory()) people.push_back(entry.path());
  }
  std::ranges::sort(people);

  for (const auto& personDir : people) {
    const auto images = utils::listImages(personDir, false);
    for (const auto& image : images) {
      const face::BoundingBox fullImage{0, 0, 1000000, 1000000};
      auto embedding = recognizer.embedFace(image, fullImage, options.alignFaces);
      if (!embedding.values.empty()) {
        index.add({personDir.filename().string(), image, std::move(embedding)});
      }
    }
  }
  return index;
}

}  // namespace

int runTag(const cli::Options& options) {
  validateModels(options);
  face::OpenCvFaceDetector detector(options.detectorModel);
  face::OpenCvFaceRecognizer recognizer(options.recognizerModel);
  auto known = loadKnown(options, recognizer);

  const auto imageSize = detector.imageSize(options.image);
  if (imageSize.width <= 0 || imageSize.height <= 0) {
    throw std::runtime_error("failed to read image: " + options.image.string());
  }
  const auto faces = detector.detect(options.image, options.minFaceSize);

  struct Match {
    std::string name;
    double similarity = 0.0;
    face::BoundingBox normalizedBox;
  };
  std::vector<Match> matches;
  for (const auto& detected : faces) {
    const auto embedding = recognizer.embedFace(options.image, detected.boxPixels, options.alignFaces);
    const auto [name, score] = known.bestMatch(embedding, options.similarityThreshold);
    matches.push_back({name, score, detected.boxPixels.normalized(imageSize)});
  }

  std::cout << "Image: " << options.image.filename().string() << '\n'
            << "Faces detected: " << matches.size() << "\n\n";
  for (size_t i = 0; i < matches.size(); ++i) {
    const auto& match = matches[i];
    std::cout << (i + 1) << ". " << match.name << '\n';
    if (match.name == "Unknown") {
      std::cout << "   similarity: n/a\n";
    } else {
      std::cout << "   similarity: " << std::fixed << std::setprecision(2) << match.similarity << '\n';
    }
    std::cout << "   box: x=" << std::fixed << std::setprecision(3) << match.normalizedBox.x
              << " y=" << match.normalizedBox.y
              << " w=" << match.normalizedBox.width
              << " h=" << match.normalizedBox.height << "\n\n";
  }

  if (options.apply) {
    std::vector<metadata::FaceRegion> regions;
    for (const auto& match : matches) regions.push_back({match.name, match.normalizedBox});
    metadata::ExifToolMwgXmpWriter writer;
    writer.write({options.image, options.output, options.sidecar, options.backup, options.force}, regions);
  }
  return 0;
}

}  // namespace facerec::workflows

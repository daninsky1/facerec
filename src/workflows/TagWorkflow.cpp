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
#include <vector>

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

storage::KnownFacesIndex loadKnown(const cli::Options& options,
                                   face::OpenCvFaceDetector& detector,
                                   face::OpenCvFaceRecognizer& recognizer) {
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
      auto faces = detector.detect(image, 1);
      if (faces.empty()) {
        const face::BoundingBox fullImage{0, 0, 1000000, 1000000};
        auto embedding = recognizer.embedFace(image, fullImage, options.alignFaces);
        if (!embedding.values.empty()) {
          index.add({personDir.filename().string(), image, std::move(embedding)});
        }
        continue;
      }
      std::ranges::sort(faces, [](const face::DetectedFace& a, const face::DetectedFace& b) {
        return a.boxPixels.width * a.boxPixels.height > b.boxPixels.width * b.boxPixels.height;
      });
      auto embedding = recognizer.embedDetectedFace(image, faces.front());
      if (!embedding.values.empty()) {
        index.add({personDir.filename().string(), image, std::move(embedding)});
      }
    }
  }
  return index;
}

std::vector<std::filesystem::path> tagInputs(const std::filesystem::path& input) {
  return utils::listImages(input, true);
}

std::filesystem::path outputForImage(const std::filesystem::path& image,
                                     const std::filesystem::path& input,
                                     const std::filesystem::path& outputRoot) {
  if (!std::filesystem::is_directory(input)) return outputRoot;
  const auto relative = std::filesystem::relative(image, input);
  return outputRoot / relative;
}

struct Match {
  std::string name;
  std::string bestCandidateName;
  double similarity = 0.0;
  bool matched = false;
  bool hasCandidate = false;
  face::BoundingBox normalizedBox;
};

std::vector<Match> matchImage(const std::filesystem::path& imagePath,
                              const cli::Options& options,
                              face::OpenCvFaceDetector& detector,
                              face::OpenCvFaceRecognizer& recognizer,
                              const storage::KnownFacesIndex& known) {
  const auto imageSize = detector.imageSize(imagePath);
  if (imageSize.width <= 0 || imageSize.height <= 0) {
    throw std::runtime_error("failed to read image: " + imagePath.string());
  }
  const auto faces = detector.detect(imagePath, options.minFaceSize);

  std::vector<Match> matches;
  for (const auto& detected : faces) {
    const auto embedding = recognizer.embedFace(imagePath, detected.boxPixels, options.alignFaces);
    const auto alignedEmbedding = recognizer.embedDetectedFace(imagePath, detected);
    const auto& comparable = alignedEmbedding.values.empty() ? embedding : alignedEmbedding;
    const auto result = known.bestMatch(comparable, options.similarityThreshold);
    matches.push_back({
        result.matchedName,
        result.bestCandidateName,
        result.bestSimilarity,
        result.matched,
        result.bestCandidateName != "Unknown",
        detected.boxPixels.normalized(imageSize),
    });
  }
  return matches;
}

void printMatches(const std::filesystem::path& imagePath, const std::vector<Match>& matches) {
  std::cout << "Image: " << imagePath.filename().string() << '\n'
            << "Faces detected: " << matches.size() << "\n\n";
  for (size_t i = 0; i < matches.size(); ++i) {
    const auto& match = matches[i];
    std::cout << (i + 1) << ". " << match.name << '\n';
    if (!match.hasCandidate) {
      std::cout << "   similarity: n/a\n";
    } else {
      std::cout << "   similarity: " << std::fixed << std::setprecision(2) << match.similarity << '\n';
      if (!match.matched) {
        std::cout << "   best candidate: " << match.bestCandidateName << '\n';
      }
    }
    std::cout << "   box: x=" << std::fixed << std::setprecision(3) << match.normalizedBox.x
              << " y=" << match.normalizedBox.y
              << " w=" << match.normalizedBox.width
              << " h=" << match.normalizedBox.height << "\n\n";
  }
}

}  // namespace

int runTag(const cli::Options& options) {
  validateModels(options);
  face::OpenCvFaceDetector detector(options.detectorModel);
  face::OpenCvFaceRecognizer recognizer(options.recognizerModel);
  auto known = loadKnown(options, detector, recognizer);

  const auto images = tagInputs(options.input);
  if (images.empty()) throw std::runtime_error("no images found in input: " + options.input.string());
  if (std::filesystem::is_directory(options.input) && options.apply && !options.sidecar) {
    utils::ensureDirectory(options.output);
  }

  for (const auto& image : images) {
    const auto matches = matchImage(image, options, detector, recognizer, known);
    printMatches(image, matches);
    if (!options.apply) continue;

    std::vector<metadata::FaceRegion> regions;
    for (const auto& match : matches) regions.push_back({match.name, match.normalizedBox});
    const auto output = outputForImage(image, options.input, options.output);
    utils::ensureDirectory(output.parent_path());
    metadata::ExifToolMwgXmpWriter writer;
    writer.write({image, output, options.sidecar, options.backup, options.force}, regions);
  }
  return 0;
}

}  // namespace facerec::workflows

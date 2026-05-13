#include "workflows/ExtractWorkflow.hpp"

#include "clustering/GreedyClusterer.hpp"
#include "face/OpenCvFaceDetector.hpp"
#include "face/OpenCvFaceRecognizer.hpp"
#include "image/ImageSource.hpp"
#include "storage/ManifestWriter.hpp"
#include "utils/FileUtils.hpp"

#include <filesystem>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#if FACEREC_HAVE_OPENCV
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#endif

namespace facerec::workflows {
namespace {

struct ExtractedFace {
  std::filesystem::path source;
  facerec::face::ImageSize imageSize;
  facerec::face::DetectedFace detection;
  facerec::face::BoundingBox cropBox;
  facerec::face::FaceEmbedding embedding;
  std::string cropFileName;
};

std::string cropFileName(const std::filesystem::path& source, size_t faceIndex) {
  std::ostringstream os;
  os << source.stem().string() << "_face" << std::setw(4) << std::setfill('0') << (faceIndex + 1)
     << ".jpg";
  return os.str();
}

bool saveCrop(const std::filesystem::path& source, const facerec::face::BoundingBox& box,
              const std::filesystem::path& output, bool force) {
#if FACEREC_HAVE_OPENCV
  if (std::filesystem::exists(output) && !force) {
    throw std::runtime_error("refusing to overwrite crop without --force: " + output.string());
  }
  const cv::Mat image = cv::imread(source.string());
  if (image.empty()) return false;
  const auto clamped = box.clamped({image.cols, image.rows});
  cv::Rect roi(static_cast<int>(std::round(clamped.x)), static_cast<int>(std::round(clamped.y)),
               std::max(1, static_cast<int>(std::round(clamped.width))),
               std::max(1, static_cast<int>(std::round(clamped.height))));
  roi &= cv::Rect(0, 0, image.cols, image.rows);
  if (roi.empty()) return false;
  facerec::utils::ensureDirectory(output.parent_path());
  return cv::imwrite(output.string(), image(roi));
#else
  (void)source;
  (void)box;
  (void)output;
  return false;
#endif
}

}  // namespace

int runExtract(const cli::Options& options) {
  if (!options.detectorModel.empty() && !std::filesystem::exists(options.detectorModel)) {
    throw std::runtime_error("detector model does not exist: " + options.detectorModel.string());
  }
  if (!options.recognizerModel.empty() && !std::filesystem::exists(options.recognizerModel)) {
    throw std::runtime_error("recognizer model does not exist: " + options.recognizerModel.string());
  }
  if (options.backend != "cpu") {
    throw std::runtime_error("only --backend cpu is supported in this version");
  }
  utils::ensureDirectory(options.known);
  image::ImageSource source(options.input, options.recursive);
  const auto imagePaths = source.images();
  face::OpenCvFaceDetector detector(options.detectorModel);
  face::OpenCvFaceRecognizer recognizer(options.recognizerModel);

  std::vector<ExtractedFace> extracted;
  size_t imagesRead = 0;
  size_t facesSkipped = 0;
  for (const auto& imagePath : imagePaths) {
    const auto size = detector.imageSize(imagePath);
    if (size.width <= 0 || size.height <= 0) {
      ++facesSkipped;
      continue;
    }
    ++imagesRead;
    auto faces = detector.detect(imagePath, options.minFaceSize);
    for (size_t i = 0; i < faces.size(); ++i) {
      const auto crop = faces[i].boxPixels.padded(options.padding, size);
      auto embedding = recognizer.embedFace(imagePath, crop, options.alignFaces);
      if (embedding.values.empty()) {
        ++facesSkipped;
        continue;
      }
      extracted.push_back({imagePath, size, faces[i], crop, std::move(embedding), cropFileName(imagePath, i)});
    }
  }

  std::vector<clustering::ClusterItem> items;
  items.reserve(extracted.size());
  for (const auto& face : extracted) items.push_back({face.embedding, face.cropFileName});

  clustering::GreedyClusterer clusterer;
  const auto clusters = clusterer.cluster(items, options.similarityThreshold);
  std::vector<storage::ManifestEntry> manifest;
  const auto timestamp = utils::isoTimestampUtc();

  for (const auto& cluster : clusters) {
    const auto clusterDir = options.known / cluster.name;
    utils::ensureDirectory(clusterDir);
    for (const auto itemIndex : cluster.itemIndexes) {
      const auto& face = extracted[itemIndex];
      const auto cropPath = clusterDir / face.cropFileName;
      if (!saveCrop(face.source, face.cropBox, cropPath, options.force)) {
        ++facesSkipped;
        continue;
      }
      const auto repIndex = cluster.itemIndexes.front();
      manifest.push_back({
          face.source,
          cropPath,
          clusterDir,
          face.detection.boxPixels,
          face.detection.boxPixels.normalized(face.imageSize),
          face::cosineSimilarity(face.embedding, extracted[repIndex].embedding),
          detector.modelName(),
          detector.modelHash(),
          recognizer.modelName(),
          recognizer.modelHash(),
          recognizer.preprocessingVersion(),
          timestamp,
          options.alignFaces,
          options.padding,
      });
    }
  }

  storage::JsonManifestWriter writer;
  const auto manifestPath = options.known / "manifest.json";
  if (std::filesystem::exists(manifestPath) && !options.force) {
    throw std::runtime_error("refusing to overwrite manifest without --force: " + manifestPath.string());
  }
  writer.write(manifestPath, manifest);

  std::cout << "Images scanned: " << imagePaths.size() << '\n'
            << "Images read: " << imagesRead << '\n'
            << "Faces detected: " << extracted.size() << '\n'
            << "Faces skipped: " << facesSkipped << '\n'
            << "Faces clustered: " << manifest.size() << '\n'
            << "Estimated people/clusters: " << clusters.size() << "\n\n";
  for (const auto& cluster : clusters) {
    std::cout << "Cluster " << cluster.name << ":\n"
              << "  faces: " << cluster.itemIndexes.size() << '\n';
    if (!cluster.itemIndexes.empty()) {
      std::cout << "  representative: " << extracted[cluster.itemIndexes.front()].cropFileName << "\n\n";
    }
  }
  return 0;
}

}  // namespace facerec::workflows

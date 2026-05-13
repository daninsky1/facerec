#include "face/OpenCvFaceRecognizer.hpp"

#include "utils/Hash.hpp"

#include <array>
#include <cmath>

#if FACEREC_HAVE_OPENCV
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#endif

namespace facerec::face {

OpenCvFaceRecognizer::OpenCvFaceRecognizer(std::filesystem::path modelPath)
    : modelPath_(std::move(modelPath)) {}

FaceEmbedding OpenCvFaceRecognizer::embedFace(const std::filesystem::path& imagePath,
                                              const BoundingBox& faceBox,
                                              bool alignFaces) {
  (void)alignFaces;
#if FACEREC_HAVE_OPENCV
  const cv::Mat image = cv::imread(imagePath.string());
  if (image.empty()) return {};
  const auto box = faceBox.clamped({image.cols, image.rows});
  cv::Rect roi(static_cast<int>(std::round(box.x)), static_cast<int>(std::round(box.y)),
               std::max(1, static_cast<int>(std::round(box.width))),
               std::max(1, static_cast<int>(std::round(box.height))));
  roi &= cv::Rect(0, 0, image.cols, image.rows);
  if (roi.empty()) return {};
  cv::Mat crop = image(roi);
  cv::Mat resized;
  cv::resize(crop, resized, cv::Size(112, 112));
  if (!modelPath_.empty()) {
    auto recognizer = cv::FaceRecognizerSF::create(modelPath_.string(), "");
    cv::Mat feature;
    recognizer->feature(resized, feature);
    FaceEmbedding embedding;
    embedding.values.reserve(static_cast<size_t>(feature.total()));
    const cv::Mat row = feature.reshape(1, 1);
    for (int i = 0; i < row.cols; ++i) {
      embedding.values.push_back(row.at<float>(0, i));
    }
    return embedding;
  }

  cv::resize(crop, resized, cv::Size(16, 16));
  cv::Scalar mean, stddev;
  cv::meanStdDev(resized, mean, stddev);
  FaceEmbedding embedding;
  embedding.values = {
      static_cast<float>(mean[0]), static_cast<float>(mean[1]), static_cast<float>(mean[2]),
      static_cast<float>(stddev[0]), static_cast<float>(stddev[1]), static_cast<float>(stddev[2])};
  return embedding;
#else
  (void)imagePath;
  (void)faceBox;
  return {};
#endif
}

std::string OpenCvFaceRecognizer::modelName() const {
  return modelPath_.empty() ? "opencv-recognizer-placeholder" : modelPath_.filename().string();
}

std::string OpenCvFaceRecognizer::modelHash() const {
  return utils::fnv1aFileHash(modelPath_);
}

std::string OpenCvFaceRecognizer::preprocessingVersion() const {
  return "facerec-preprocess-v1";
}

}  // namespace facerec::face

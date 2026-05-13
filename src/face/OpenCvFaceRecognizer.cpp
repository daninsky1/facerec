#include "face/OpenCvFaceRecognizer.hpp"

#include "utils/Hash.hpp"

#include <cmath>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

namespace facerec::face {
namespace {

FaceEmbedding featureToEmbedding(const cv::Mat& feature) {
  FaceEmbedding embedding;
  embedding.values.reserve(static_cast<size_t>(feature.total()));
  const cv::Mat row = feature.reshape(1, 1);
  for (int i = 0; i < row.cols; ++i) {
    embedding.values.push_back(row.at<float>(0, i));
  }
  return embedding;
}

cv::Mat faceRow(const DetectedFace& face) {
  cv::Mat row(1, 15, CV_32F, cv::Scalar(0));
  row.at<float>(0, 0) = static_cast<float>(face.boxPixels.x);
  row.at<float>(0, 1) = static_cast<float>(face.boxPixels.y);
  row.at<float>(0, 2) = static_cast<float>(face.boxPixels.width);
  row.at<float>(0, 3) = static_cast<float>(face.boxPixels.height);
  for (size_t i = 0; i < face.landmarks.size() && i < 10; ++i) {
    row.at<float>(0, static_cast<int>(4 + i)) = static_cast<float>(face.landmarks[i]);
  }
  row.at<float>(0, 14) = static_cast<float>(face.confidence);
  return row;
}

}  // namespace

OpenCvFaceRecognizer::OpenCvFaceRecognizer(std::filesystem::path modelPath)
    : modelPath_(std::move(modelPath)) {}

FaceEmbedding OpenCvFaceRecognizer::embedFace(const std::filesystem::path& imagePath,
                                              const BoundingBox& faceBox,
                                              bool alignFaces) {
  (void)alignFaces;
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
    return featureToEmbedding(feature);
  }

  cv::resize(crop, resized, cv::Size(16, 16));
  cv::Scalar mean, stddev;
  cv::meanStdDev(resized, mean, stddev);
  FaceEmbedding embedding;
  embedding.values = {
      static_cast<float>(mean[0]), static_cast<float>(mean[1]), static_cast<float>(mean[2]),
      static_cast<float>(stddev[0]), static_cast<float>(stddev[1]), static_cast<float>(stddev[2])};
  return embedding;
}

FaceEmbedding OpenCvFaceRecognizer::embedDetectedFace(const std::filesystem::path& imagePath,
                                                      const DetectedFace& face) {
  if (modelPath_.empty() || face.landmarks.size() < 10) {
    return embedFace(imagePath, face.boxPixels, false);
  }
  const cv::Mat image = cv::imread(imagePath.string());
  if (image.empty()) return {};

  auto recognizer = cv::FaceRecognizerSF::create(modelPath_.string(), "");
  cv::Mat aligned;
  recognizer->alignCrop(image, faceRow(face), aligned);
  if (aligned.empty()) return {};

  cv::Mat feature;
  recognizer->feature(aligned, feature);
  return featureToEmbedding(feature);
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

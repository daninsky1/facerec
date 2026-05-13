#include "face/OpenCvFaceDetector.hpp"

#include "utils/Hash.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

namespace facerec::face {
namespace {

cv::Mat resizedForDetection(const cv::Mat& image, double& scale) {
  constexpr double kMaxDetectionSide = 1280.0;
  const auto longest = static_cast<double>(std::max(image.cols, image.rows));
  if (longest <= kMaxDetectionSide) {
    scale = 1.0;
    return image;
  }
  scale = kMaxDetectionSide / longest;
  cv::Mat resized;
  cv::resize(image, resized, cv::Size(), scale, scale, cv::INTER_AREA);
  return resized;
}

}  // namespace

OpenCvFaceDetector::OpenCvFaceDetector(std::filesystem::path modelPath)
    : modelPath_(std::move(modelPath)) {}

std::vector<DetectedFace> OpenCvFaceDetector::detect(const std::filesystem::path& imagePath,
                                                     int minFaceSize) {
  const cv::Mat image = cv::imread(imagePath.string());
  if (image.empty()) return {};

  std::vector<DetectedFace> faces;
  if (!modelPath_.empty()) {
    double scale = 1.0;
    const cv::Mat detectionImage = resizedForDetection(image, scale);
    const auto detector = cv::FaceDetectorYN::create(modelPath_.string(), "", detectionImage.size(),
                                                     0.6F, 0.3F, 5000);
    cv::Mat detections;
    detector->detect(detectionImage, detections);
    for (int i = 0; i < detections.rows; ++i) {
      const float* row = detections.ptr<float>(i);
      const double x = row[0] / scale;
      const double y = row[1] / scale;
      const double w = row[2] / scale;
      const double h = row[3] / scale;
      if (w < minFaceSize || h < minFaceSize) continue;
      std::vector<double> landmarks;
      landmarks.reserve(10);
      for (int j = 4; j < 14; ++j) {
        landmarks.push_back(row[j] / scale);
      }
      faces.push_back({{x, y, w, h}, row[14], std::move(landmarks)});
    }
    return faces;
  }

  return faces;
}

ImageSize OpenCvFaceDetector::imageSize(const std::filesystem::path& imagePath) {
  const cv::Mat image = cv::imread(imagePath.string());
  if (image.empty()) return {};
  return {image.cols, image.rows};
}

std::string OpenCvFaceDetector::modelName() const {
  return modelPath_.empty() ? "opencv-detector-unconfigured" : modelPath_.filename().string();
}

std::string OpenCvFaceDetector::modelHash() const {
  return utils::fnv1aFileHash(modelPath_);
}

}  // namespace facerec::face

#include "face/OpenCvFaceDetector.hpp"

#include "utils/Hash.hpp"

#include <stdexcept>

#if FACEREC_HAVE_OPENCV
#include <opencv2/imgcodecs.hpp>
#include <opencv2/objdetect.hpp>
#endif

namespace facerec::face {

OpenCvFaceDetector::OpenCvFaceDetector(std::filesystem::path modelPath)
    : modelPath_(std::move(modelPath)) {}

std::vector<DetectedFace> OpenCvFaceDetector::detect(const std::filesystem::path& imagePath,
                                                     int minFaceSize) {
#if FACEREC_HAVE_OPENCV
  const cv::Mat image = cv::imread(imagePath.string());
  if (image.empty()) return {};

  std::vector<DetectedFace> faces;
  if (!modelPath_.empty()) {
    cv::FaceDetectorYN detector = cv::FaceDetectorYN::create(modelPath_.string(), "", image.size());
    cv::Mat detections;
    detector.detect(image, detections);
    for (int i = 0; i < detections.rows; ++i) {
      const float* row = detections.ptr<float>(i);
      const double w = row[2];
      const double h = row[3];
      if (w < minFaceSize || h < minFaceSize) continue;
      faces.push_back({{row[0], row[1], w, h}, row[14], {}});
    }
    return faces;
  }

  return faces;
#else
  (void)imagePath;
  (void)minFaceSize;
  return {};
#endif
}

ImageSize OpenCvFaceDetector::imageSize(const std::filesystem::path& imagePath) {
#if FACEREC_HAVE_OPENCV
  const cv::Mat image = cv::imread(imagePath.string());
  if (image.empty()) return {};
  return {image.cols, image.rows};
#else
  (void)imagePath;
  return {};
#endif
}

std::string OpenCvFaceDetector::modelName() const {
  return modelPath_.empty() ? "opencv-detector-unconfigured" : modelPath_.filename().string();
}

std::string OpenCvFaceDetector::modelHash() const {
  return utils::fnv1aFileHash(modelPath_);
}

}  // namespace facerec::face

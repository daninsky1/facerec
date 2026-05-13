#include "storage/ManifestWriter.hpp"

#include "utils/FileUtils.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace facerec::storage {

std::string manifestJson(const std::vector<ManifestEntry>& entries) {
  std::ostringstream os;
  os << "{\n  \"version\": 1,\n  \"entries\": [\n";
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    os << "    {\n"
       << "      \"source_image_path\": \"" << utils::jsonEscape(e.sourceImagePath.string()) << "\",\n"
       << "      \"output_crop_path\": \"" << utils::jsonEscape(e.outputCropPath.string()) << "\",\n"
       << "      \"cluster_directory\": \"" << utils::jsonEscape(e.clusterDirectory.string()) << "\",\n"
       << "      \"bounding_box_pixels\": {\"x\": " << e.boxPixels.x << ", \"y\": " << e.boxPixels.y
       << ", \"w\": " << e.boxPixels.width << ", \"h\": " << e.boxPixels.height << "},\n"
       << "      \"bounding_box_normalized\": {\"x\": " << e.normalizedBox.x << ", \"y\": " << e.normalizedBox.y
       << ", \"w\": " << e.normalizedBox.width << ", \"h\": " << e.normalizedBox.height << "},\n"
       << "      \"similarity_to_cluster_representative\": " << e.similarityToRepresentative << ",\n"
       << "      \"detector_model_name\": \"" << utils::jsonEscape(e.detectorModelName) << "\",\n"
       << "      \"detector_model_hash\": \"" << utils::jsonEscape(e.detectorModelHash) << "\",\n"
       << "      \"recognizer_model_name\": \"" << utils::jsonEscape(e.recognizerModelName) << "\",\n"
       << "      \"recognizer_model_hash\": \"" << utils::jsonEscape(e.recognizerModelHash) << "\",\n"
       << "      \"preprocessing_version\": \"" << utils::jsonEscape(e.preprocessingVersion) << "\",\n"
       << "      \"extraction_timestamp\": \"" << utils::jsonEscape(e.extractionTimestamp) << "\",\n"
       << "      \"aligned\": " << (e.aligned ? "true" : "false") << ",\n"
       << "      \"padding\": " << e.padding << "\n"
       << "    }" << (i + 1 == entries.size() ? "" : ",") << "\n";
  }
  os << "  ]\n}\n";
  return os.str();
}

void JsonManifestWriter::write(const std::filesystem::path& path,
                               const std::vector<ManifestEntry>& entries) {
  utils::ensureDirectory(path.parent_path());
  std::ofstream out(path);
  if (!out) throw std::runtime_error("failed to write manifest: " + path.string());
  out << manifestJson(entries);
}

}  // namespace facerec::storage

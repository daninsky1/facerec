#pragma once

#include <filesystem>
#include <string>

namespace facerec::cli {

struct Options {
  bool help = false;
  bool extract = false;
  bool apply = false;
  bool recursive = false;
  bool alignFaces = false;
  bool deduplicate = false;
  bool sidecar = false;
  bool backup = false;
  bool force = false;
  bool debug = false;
  bool verbose = false;

  std::filesystem::path input;
  std::filesystem::path known;
  std::filesystem::path output;
  std::filesystem::path detectorModel;
  std::filesystem::path recognizerModel;
  std::filesystem::path cache = "facerec-cache.sqlite";

  std::string backend = "cpu";
  int minFaceSize = 64;
  double similarityThreshold = 0.65;
  double padding = 0.25;
};

Options parseArgs(int argc, char** argv);
std::string usage();
std::filesystem::path defaultOutputPath(const std::filesystem::path& input);

}  // namespace facerec::cli

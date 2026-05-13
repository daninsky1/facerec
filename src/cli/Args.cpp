#include "cli/Args.hpp"

#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace facerec::cli {
namespace {

bool needsValue(std::string_view arg) {
  static const std::unordered_set<std::string_view> names = {
      "--extract", "--input", "--image", "--known", "--output", "--min-face-size",
      "--similarity-threshold", "--detector-model", "--recognizer-model",
      "--backend", "--cache", "--padding"};
  return names.contains(arg);
}

bool hasInlineValue(int i, int argc, char** argv) {
  if (i + 1 >= argc) return false;
  return std::string_view(argv[i + 1]).starts_with("--") == false;
}

std::string requireValue(int& i, int argc, char** argv, std::string_view flag) {
  if (i + 1 >= argc) {
    throw std::runtime_error(std::string(flag) + " requires a value");
  }
  ++i;
  return argv[i];
}

}  // namespace

std::filesystem::path defaultOutputPath(const std::filesystem::path& input) {
  const auto parent = input.parent_path();
  const bool directory = std::filesystem::is_directory(input);
  const auto stem = directory || input.stem().empty() ? input.filename().string() : input.stem().string();
  const auto name = stem + "-output" + (directory ? std::string{} : input.extension().string());
  return parent.empty() ? std::filesystem::path(name) : parent / name;
}

Options parseArgs(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--help" || arg == "-h") options.help = true;
    else if (arg == "--extract") {
      options.extract = true;
      if (hasInlineValue(i, argc, argv)) {
        options.input = requireValue(i, argc, argv, arg);
      }
    }
    else if (arg == "--apply") options.apply = true;
    else if (arg == "--recursive") options.recursive = true;
    else if (arg == "--align-faces") options.alignFaces = true;
    else if (arg == "--deduplicate") options.deduplicate = true;
    else if (arg == "--sidecar") options.sidecar = true;
    else if (arg == "--backup") options.backup = true;
    else if (arg == "--force") options.force = true;
    else if (arg == "--debug") options.debug = true;
    else if (arg == "--verbose") options.verbose = true;
    else if (arg == "--input") options.input = requireValue(i, argc, argv, arg);
    else if (arg == "--image") options.input = requireValue(i, argc, argv, arg);
    else if (arg == "--known") options.known = requireValue(i, argc, argv, arg);
    else if (arg == "--output") options.output = requireValue(i, argc, argv, arg);
    else if (arg == "--detector-model") options.detectorModel = requireValue(i, argc, argv, arg);
    else if (arg == "--recognizer-model") options.recognizerModel = requireValue(i, argc, argv, arg);
    else if (arg == "--backend") options.backend = requireValue(i, argc, argv, arg);
    else if (arg == "--cache") options.cache = requireValue(i, argc, argv, arg);
    else if (arg == "--min-face-size") options.minFaceSize = std::stoi(requireValue(i, argc, argv, arg));
    else if (arg == "--similarity-threshold") options.similarityThreshold = std::stod(requireValue(i, argc, argv, arg));
    else if (arg == "--padding") options.padding = std::stod(requireValue(i, argc, argv, arg));
    else if (needsValue(arg)) throw std::runtime_error(std::string(arg) + " requires a value");
    else throw std::runtime_error("unknown argument: " + std::string(arg));
  }

  if (options.help) return options;
  if (options.known.empty()) throw std::runtime_error("--known is required");
  if (options.extract && options.apply) {
    throw std::runtime_error("--apply is only valid for the tag workflow; do not use it with --extract");
  }
  if (options.input.empty()) {
    throw std::runtime_error(options.extract ? "--extract requires a path" : "tag workflow requires --input");
  }
  if (!options.extract && options.output.empty()) options.output = defaultOutputPath(options.input);
  if (options.padding < 0.0) throw std::runtime_error("--padding must be non-negative");
  if (options.minFaceSize < 1) throw std::runtime_error("--min-face-size must be positive");
  return options;
}

std::string usage() {
  return R"(facerec - local-first face extraction and tagging

Usage:
  facerec --extract ./photos --known ./known-faces
  facerec --known ./known-faces --input ./photo.jpg
  facerec --apply --known ./known-faces --input ./photo.jpg [--output ./photo-output.jpg]

Important flags:
  --detector-model PATH       YuNet/SCRFD/RetinaFace ONNX model path
  --recognizer-model PATH     SFace/ArcFace/MobileFaceNet ONNX model path
  --input PATH                image or directory to tag
  --output PATH               defaults to input name plus -output
  --similarity-threshold N    default 0.65
  --padding N                 crop padding fraction, default 0.25
  --sidecar                   write XMP sidecar in apply mode
  --backup                    keep a backup before modifying files
  --force                     allow overwriting output files
)";
}

}  // namespace facerec::cli

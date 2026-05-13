#include "metadata/ExifToolMwgXmpWriter.hpp"

#include "utils/FileUtils.hpp"
#include "utils/Subprocess.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace facerec::metadata {

MwgArea toMwgArea(const face::BoundingBox& normalizedTopLeftRect) {
  return {
      normalizedTopLeftRect.x + normalizedTopLeftRect.width / 2.0,
      normalizedTopLeftRect.y + normalizedTopLeftRect.height / 2.0,
      normalizedTopLeftRect.width,
      normalizedTopLeftRect.height,
  };
}

std::string mwgAreaXml(const FaceRegion& region) {
  const auto area = toMwgArea(region.normalizedRect);
  std::ostringstream os;
  os << "<rdf:li rdf:parseType=\"Resource\">"
     << "<mwg-rs:Type>Face</mwg-rs:Type>"
     << "<mwg-rs:Name>" << utils::xmlEscape(region.name) << "</mwg-rs:Name>"
     << "<mwg-rs:Area stArea:x=\"" << area.centerX << "\""
     << " stArea:y=\"" << area.centerY << "\""
     << " stArea:w=\"" << area.width << "\""
     << " stArea:h=\"" << area.height << "\""
     << " stArea:unit=\"normalized\"/>"
     << "</rdf:li>";
  return os.str();
}

namespace {

std::string xmpPacket(const std::vector<FaceRegion>& regions) {
  std::ostringstream os;
  os << R"(<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:mwg-rs="http://www.metadataworkinggroup.com/schemas/regions/"
 xmlns:stArea="http://ns.adobe.com/xmp/sType/Area#">
<rdf:Description rdf:about="">
<mwg-rs:Regions rdf:parseType="Resource">
<mwg-rs:RegionList><rdf:Bag>)";
  for (const auto& region : regions) os << mwgAreaXml(region);
  os << R"(</rdf:Bag></mwg-rs:RegionList>
</mwg-rs:Regions>
</rdf:Description>
</rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>)";
  return os.str();
}

}  // namespace

void ExifToolMwgXmpWriter::write(const MwgApplyOptions& options,
                                 const std::vector<FaceRegion>& regions) {
  if (options.sidecar) {
    auto sidecarPath = options.outputPath.empty() ? options.imagePath : options.outputPath;
    sidecarPath.replace_extension(".xmp");
    if (std::filesystem::exists(sidecarPath) && !options.force) {
      throw std::runtime_error("refusing to overwrite sidecar without --force: " + sidecarPath.string());
    }
    std::ofstream out(sidecarPath);
    if (!out) throw std::runtime_error("failed to write sidecar: " + sidecarPath.string());
    out << xmpPacket(regions);
    return;
  }

  if (!options.outputPath.empty()) {
    if (std::filesystem::exists(options.outputPath) && !options.force) {
      throw std::runtime_error("refusing to overwrite output without --force: " + options.outputPath.string());
    }
    std::filesystem::copy_file(options.imagePath, options.outputPath,
                               options.force ? std::filesystem::copy_options::overwrite_existing
                                             : std::filesystem::copy_options::none);
  }

  const auto target = options.outputPath.empty() ? options.imagePath : options.outputPath;
  auto temp = std::filesystem::temp_directory_path() /
              ("facerec-mwg-" + std::to_string(static_cast<long long>(getpid())) + ".xmp");
  {
    std::ofstream out(temp);
    if (!out) throw std::runtime_error("failed to write temporary XMP packet");
    out << xmpPacket(regions);
  }
  std::vector<std::string> args = {"exiftool", "-overwrite_original"};
  if (options.backup) args = {"exiftool"};
  args.push_back("-tagsFromFile");
  args.push_back(temp.string());
  args.push_back("-XMP-mwg-rs:Regions");
  args.push_back(target.string());
  const int code = utils::runProcess(args);
  std::error_code ec;
  std::filesystem::remove(temp, ec);
  if (code != 0) {
    throw std::runtime_error("exiftool failed while writing MWG region metadata");
  }
}

}  // namespace facerec::metadata

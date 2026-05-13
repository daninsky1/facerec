# facerec

`facerec` is a local-first C++20 CLI for face extraction and tagging. It has two workflows:

- `--extract PATH`: scan an image or directory, detect faces, crop them, cluster similar unknown faces, and write folders under `known-faces/`.
- tag/apply: load each `known-faces/<person name>/` directory as a person, detect faces in one image or directory, print matches, and optionally write MWG face-region XMP metadata.

No cloud APIs are used. The face backend is isolated behind `FaceDetector` and `FaceRecognizer` so YuNet/SCRFD/RetinaFace and SFace/ArcFace/MobileFaceNet implementations can be swapped in.

## Build

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

OpenCV is required at configure time. If CMake cannot find it, install OpenCV development files or pass `OpenCV_DIR` explicitly:

```bash
cmake -S . -B build -DOpenCV_DIR=/path/to/opencv/lib/cmake/opencv4
cmake --build build
```

## Extract

```bash
./build/facerec --extract ./photos \
  --known ./known-faces \
  --detector-model ./models/yunet.onnx \
  --recognizer-model ./models/sface.onnx
```

Output layout:

```text
known-faces/
  unknown-person-0001/
    IMG_001_face0001.jpg
  unknown-person-0002/
    IMG_002_face0001.jpg
  manifest.json
```

Input files are traversed recursively and sorted before processing, clusters are named deterministically, and original photos are not modified. Users can manually rename cluster directories, for example `unknown-person-0001` to `Daniel Silva dos Santos`; the tag workflow uses the subdirectory name as the person name.

`manifest.json` records source image path, crop path, cluster directory, pixel and normalized boxes, cluster representative similarity, model names/hashes, preprocessing version, timestamp, alignment flag, and padding.

## Tag

```bash
./build/facerec \
  --known ./known-faces \
  --input ./photo.jpg \
  --detector-model ./models/yunet.onnx \
  --recognizer-model ./models/sface.onnx
```

Dry-run output uses normalized top-left rectangle coordinates:

```text
Image: photo.jpg
Faces detected: 3

1. Daniel
   similarity: 0.82
   box: x=0.412 y=0.231 w=0.108 h=0.176
```

## Apply MWG Regions

```bash
./build/facerec --apply \
  --known ./known-faces \
  --input ./photo.jpg \
  --detector-model ./models/yunet.onnx \
  --recognizer-model ./models/sface.onnx
```

If `--output` is omitted, the default is the input name with `-output` appended, for example `photo-output.jpg` or `photos-output/`. Directory inputs are traversed recursively and output files preserve their relative paths under the output directory.

Sidecar mode writes `photo.xmp` instead of modifying image metadata:

```bash
./build/facerec --apply --sidecar --force \
  --known ./known-faces \
  --input ./photo.jpg
```

MWG/XMP `mwg-rs:Area` stores normalized center-based `x`/`y` plus `w`/`h`. The CLI report and manifest store normalized rectangle coordinates as top-left `x`/`y` plus `w`/`h`; conversion is covered by tests. Embeddings are never written into image metadata.

When writing into an image, `facerec` copies the input to `--output` unless targeting a sidecar. It invokes ExifTool using a subprocess argument array, not shell command concatenation, to preserve existing metadata as much as ExifTool allows.

## Current Backend Status

This first implementation provides the CLI, filesystem safety, deterministic clustering, manifest writing, MWG sidecar generation, and backend interfaces. `--detector-model` is loaded through `cv::FaceDetectorYN` and `--recognizer-model` is loaded through `cv::FaceRecognizerSF`, which fits YuNet plus SFace-style OpenCV models.

## TODO

- GPU backend.
- Full YuNet/SCRFD detector implementation.
- Full SFace/ArcFace/MobileFaceNet embedding implementation.
- Better face quality scoring.
- Duplicate filtering.
- DBSCAN/HDBSCAN clustering.
- Contact sheet generation.
- GUI review tool.

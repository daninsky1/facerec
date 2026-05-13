cmake_minimum_required(VERSION 3.20)

project(facerec VERSION 0.1.0 LANGUAGES CXX)

option(FACEREC_BUILD_TESTS "Build facerec tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV QUIET COMPONENTS core imgcodecs imgproc objdetect dnn)

add_library(facerec_lib
  src/cli/Args.cpp
  src/face/OpenCvFaceDetector.cpp
  src/face/OpenCvFaceRecognizer.cpp
  src/clustering/GreedyClusterer.cpp
  src/image/ImageSource.cpp
  src/metadata/ExifToolMwgXmpWriter.cpp
  src/storage/KnownFacesIndex.cpp
  src/storage/JsonManifestWriter.cpp
  src/utils/FileUtils.cpp
  src/utils/Hash.cpp
  src/utils/Subprocess.cpp
  src/workflows/ExtractWorkflow.cpp
  src/workflows/TagWorkflow.cpp
)

target_include_directories(facerec_lib PUBLIC src)

if(OpenCV_FOUND)
  target_compile_definitions(facerec_lib PUBLIC FACEREC_HAVE_OPENCV=1)
  target_link_libraries(facerec_lib PUBLIC ${OpenCV_LIBS})
else()
  target_compile_definitions(facerec_lib PUBLIC FACEREC_HAVE_OPENCV=0)
endif()

add_executable(facerec src/main.cpp)
target_link_libraries(facerec PRIVATE facerec_lib)

if(FACEREC_BUILD_TESTS)
  enable_testing()
  add_executable(facerec_tests
    tests/test_main.cpp
  )
  target_link_libraries(facerec_tests PRIVATE facerec_lib)
  add_test(NAME facerec_tests COMMAND facerec_tests)
endif()

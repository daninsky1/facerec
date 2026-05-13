#include "cli/Args.hpp"
#include "workflows/ExtractWorkflow.hpp"
#include "workflows/TagWorkflow.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
  try {
    auto options = facerec::cli::parseArgs(argc, argv);
    if (options.help) {
      std::cout << facerec::cli::usage();
      return 0;
    }

    if (options.extract) {
      return facerec::workflows::runExtract(options);
    }
    return facerec::workflows::runTag(options);
  } catch (const std::exception& ex) {
    std::cerr << "facerec: " << ex.what() << '\n';
    return 1;
  }
}

#include <exception>
#include <iostream>
#include <utility>

#include "config/engine_config.h"
#include "engine/engine.h"

int main(int argc, char** argv) {
  try {
    engine::EngineConfig config = engine::load_config(argc, argv);
    engine::Engine instance(std::move(config));
    return instance.run();
  } catch (const std::exception& error) {
    std::cerr << "engine: " << error.what() << "\n";
    return 1;
  }
}

# sm70 (Volta / V100) targeting for CUDA translation units.
#
# Modern CMake expresses this as CMAKE_CUDA_ARCHITECTURES=70, which emits
# -arch=sm_70 (with the matching virtual arch) per CUDA target. We set the
# variable, not a bare -arch flag, so CXX and CUDA targets stay consistent
# and CUDA sources added by later work pick it up automatically.
# FORCE: enable_language(CUDA) pre-populates this cache var (to 52 when no
# GPU is detected, e.g. in CI), so a plain CACHE set would be a no-op.
set(CMAKE_CUDA_ARCHITECTURES "70" CACHE STRING "CUDA architectures (sm70 = Volta/V100)" FORCE)

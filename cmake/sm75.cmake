# sm75 (Turing / T4) targeting for CUDA translation units.
#
# Modern CMake expresses this as CMAKE_CUDA_ARCHITECTURES=75, which emits
# -arch=sm_75 (with the matching virtual arch) per CUDA target. We set the
# variable, not a bare -arch flag, so CXX and CUDA targets stay consistent
# and future CUDA files added by Tasks 10-12/15/18 pick it up automatically.
# FORCE: enable_language(CUDA) pre-populates this cache var (to 52 when no
# GPU is detected, e.g. in CI), so a plain CACHE set would be a no-op.
set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures (sm75 = Turing/T4)" FORCE)

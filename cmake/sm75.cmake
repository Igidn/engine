# sm75 (Turing / T4) targeting for CUDA translation units.
#
# Modern CMake expresses this as CMAKE_CUDA_ARCHITECTURES=75, which emits
# -arch=sm_75 (with the matching virtual arch) per CUDA target. We set the
# variable, not a bare -arch flag, so CXX and CUDA targets stay consistent
# and future CUDA files added by Tasks 10-12/15/18 pick it up automatically.
set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures (sm75 = Turing/T4)")

// Select Vulkan at build time when tools/build_vulkan.sh has generated the shaders;
// otherwise use hip_bridge.c (runtime probe: NVIDIA CUDA first, then AMD ROCm/HIP).
#if __has_include("kernels/vulkan/kernels_spv.h")
#include "vulkan_bridge.c"
#else
#include "hip_bridge.c"
#endif

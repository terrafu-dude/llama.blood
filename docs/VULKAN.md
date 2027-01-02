# Vulkan on Linux

The Vulkan backend uses Vulkan 1.3 compute and 64-bit buffer device addresses for GGUF weights, without a Vulkan SDK build dependency. It was tested on Intel Arc B390. Inkling 2 Mini uses the CUDA backend.

## Build

Install Blood 0.0.28, Python 3, `glslc` (Shaderc), and your GPU's Vulkan driver and loader. In a fresh checkout:

```sh
bash tools/build_vulkan.sh
blood pkg fetch
blood build bcpp.main --release -o blood_cpp
blood build llama_blood_server.main --release -o llama-blood-server
./blood_cpp selfcheck
```

With the generated `src/kernels/vulkan/kernels_spv.h` present, Linux builds select Vulkan. Running `tools/build_cuda.sh` removes that generated header so Linux builds switch back to CUDA (or use a separate checkout).

The driver must support buffer device addresses, scalar block layout, FP16 and INT8 shader arithmetic, and storage-buffer access for 8- and 16-bit types. Hardware Vulkan GPUs are required by default; set `LLAMA_BLOOD_VK_ALLOW_CPU=1` to allow software CPU devices such as llvmpipe. Cooperative matmuls additionally need a subgroup size of 16 and the `8×16×16` subgroup FP16-input, FP32-accumulator operation. Devices without that operation use scalar matmuls. Set `LLAMA_BLOOD_NO_COOPMAT=1` to force the scalar path.

## Muse Glimmer 1.5

The 30B text GGUF runs on the Vulkan build above. Load the base model file, without an mmproj file:

```sh
./blood_cpp generate Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --chat --temp 0 --prompt "Name three rivers." -n 64
./llama-blood-server Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --agents 1 --reasoning-effort high
```

The GGUF selects the Glimmer chat template automatically. The server supports ATEM function calls
through the OpenAI and Anthropic APIs. Set `reasoning_effort` on OpenAI requests (or `output_config.effort`
when requesting thinking on Anthropic) to `low`, `medium`, `high`, or `xhigh`. The server defaults
to `high`. Anthropic returns thinking blocks only when requested. GPU memory is needed for the
15.7 GB model and the KV cache, which grows with `--ctx`, `--tail`, and `--agents`.

See [GGUF speculative decoding](GGUF_SPECULATION.md) for DFlash2 and n-gram options.

## Kernel checks

```sh
blood build gate0.main --release -o gate0_run
blood build gate1.main --release -o gate1_run
uv run --with numpy --with gguf python3 tests/kernel_cases_v2.py
LLAMA_BLOOD_NO_COOPMAT=1 uv run --with numpy --with gguf python3 tests/kernel_cases_v2.py
```

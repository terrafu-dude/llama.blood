# Install llama.blood

One paste builds both programs from source: `blood_cpp` (685 KB) and `llama-blood-server` (1.5 MB on a Mac). The same paste downloads a 2.02 GB model.

## Before you start

Install [Blood 0.0.28](https://github.com/anomalyco/blood) and check it.

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood --version
```

- On a Mac, you need Apple Silicon and macOS 15 or later.
- On Linux, you need x86-64, an NVIDIA driver, `nvcc`, and `xxd`. The build targets the A100, L4, and H100 generations. We tested the L4 and H100.

## macOS on Apple Silicon

```sh
git clone https://github.com/Heman10x-NGU/llama.blood && cd llama.blood
blood pkg fetch
blood build bcpp.main --release -o blood_cpp
blood build llama_blood_server.main --release -o llama-blood-server

mkdir -p models && curl -fL -o models/l32-3b-q4_k_m.gguf \
  https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf
./llama-blood-server models/l32-3b-q4_k_m.gguf --kv-cache-dir ~/.cache/llama-blood-kv
```

## Linux with NVIDIA CUDA

`tools/build_cuda.sh` compiles the CUDA kernels. Run it again after a kernel change.

```sh
git clone https://github.com/Heman10x-NGU/llama.blood && cd llama.blood
blood pkg fetch
bash tools/build_cuda.sh
blood build bcpp.main --release -o blood_cpp
blood build llama_blood_server.main --release -o llama-blood-server

mkdir -p models && curl -fL -o models/l32-3b-q4_k_m.gguf \
  https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf
./llama-blood-server models/l32-3b-q4_k_m.gguf --kv-cache-dir ~/.cache/llama-blood-kv
```

## Windows x64 with NVIDIA CUDA (experimental)

Install Git for Windows, Visual Studio C++ Build Tools with Clang and the Windows SDK, and a compatible CUDA Toolkit. Open Git Bash from an x64 Native Tools Command Prompt. Follow the Linux build commands above, adding `.exe` to both output names. Replace the last server command with these two commands.

```sh
./blood_cpp.exe selfcheck
./llama-blood-server.exe models/l32-3b-q4_k_m.gguf
```

Inkling 2 inference is unavailable on Windows. Windows supports sharing prompts in memory. Leave out `--kv-cache-dir` because the server cannot verify private file permissions on Windows.

## Check the build

The server listens on `http://127.0.0.1:8080`. In a second terminal, run these from the repository root.

```sh
curl http://127.0.0.1:8080/health
./blood_cpp --version
bash tests/check_seal.sh  # macOS and Linux only
```

`blood pkg fetch` downloads the locked dependencies, once per clone. If a build can’t verify a dependency, run it first.

## Next steps

- [Connect Claude Code or an SDK](./server.html#claude-code).
- [Use a GGUF you already have](./models.html).
- [Run eight agents on one prompt](./agents.html#run-eight-agents).

There’s no native build for Intel Macs, AMD GPUs, Vulkan, or CPU only. Pull requests are welcome.

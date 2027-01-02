# Get your first reply

You’ll build a terminal program and a local API server. Start with the terminal so you can check the model before adding a client.

## Install

Install [Blood 0.0.28](https://github.com/anomalyco/blood) and check that `blood --version` finds it. On macOS, add `$HOME/.blood/bin` to your PATH if needed.

- On a Mac, you need Apple Silicon and macOS 15 or later.
- On Linux, you need x86-64 with an NVIDIA GPU, CUDA driver, `nvcc`, and `xxd`. The build targets A100, L4, and H100 generations. We tested L4 and H100.
- On Windows x64 (experimental), you need an NVIDIA GPU and the tools in the [Windows steps](./download.html#windows-x64-with-nvidia-cuda-experimental). Run every command below in the Git Bash described there, and add `.exe` to both output names.

Fetch the source and packages.

```sh
git clone https://github.com/Heman10x-NGU/llama.blood
cd llama.blood
blood pkg fetch
```

On Linux and Windows, compile the CUDA kernels. Repeat this step after changing them.

```sh
bash tools/build_cuda.sh
```

Build both executables.

```sh
blood build bcpp.main --release -o blood_cpp
blood build llama_blood_server.main --release -o llama-blood-server
```

Download Llama 3.2 3B Instruct and inspect its settings.

```sh
mkdir -p models
curl -fL -o models/l32-3b-q4_0.gguf \
  https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf
./blood_cpp info models/l32-3b-q4_0.gguf
```

If you already have a [supported GGUF](./models.html), use its path in the examples.

## Chat in the terminal

```sh
./blood_cpp generate models/l32-3b-q4_0.gguf --chat \
  --system "Be brief." --prompt "In one sentence, what does mmap do?" -n 200
```

This streams one reply and exits. Use `--file prompt.txt` in place of `--prompt` for longer input. The `-n` value caps new tokens. If the prompt plus `-n` exceeds the model’s `context_length`, the command stops with an error.

## Pick your next step

- [Use the CLI](./cli.html) to change sampling or read a prompt from a file.
- [Start the server](./server.html) to connect Python or Claude Code.
- [Run the demo](./agents.html) to watch eight agents work on the same input.

## Build problems

| Symptom | Check |
| --- | --- |
| Blood can’t verify a locked dependency | Run `blood pkg fetch` from the repository root. |
| Linux or Windows reports that the CUDA kernels are missing | Check `nvcc` and `xxd`, then run `bash tools/build_cuda.sh` before rebuilding. |

The [platform instructions](./download.html) separate the Mac, Linux, and Windows builds. If the model fails to load, compare its architecture with the [tested files](./models.html).

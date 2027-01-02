# llama.blood and Ollama

llama.blood is a 2.3 MB engine with its own GPU kernels. Ollama is a 243 MB model manager built on llama.cpp and MLX. That makes the llama.blood programs about 105 times smaller.

## Side by side

| | llama.blood | [Ollama](https://docs.ollama.com/quickstart) |
| --- | --- | --- |
| Size on a Mac | **2.3 MB** | 243 MB |
| GPU kernels | **Its own Metal and PTX Tensor Core code** | From llama.cpp and MLX |
| Your existing GGUF | **Pass the path** | Write a Modelfile and run `ollama create` |
| Background service | **None. It runs while you run it** | The app keeps a server running |
| CLI without network code | **Yes, 0 network symbols** ([Windows: 4 Winsock helpers](./privacy.html)) | No, the CLI calls the server |
| Several requests at once | Up to 16 that read one shared prompt together | Set with `OLLAMA_NUM_PARALLEL` |
| Prompt cache after a restart | GGUF, with `--kv-cache-dir` on macOS and Linux | [MLX models](https://github.com/ollama/ollama/releases/tag/v0.40.22) |
| NVIDIA on headless Linux | Yes, tested on L4 and H100 | Yes |
| APIs | OpenAI and Anthropic | OpenAI, Anthropic, and its own |
| First run | Build from source, then download a GGUF | **Install the app and run a model by name** |
| Platforms | Apple Silicon, NVIDIA on Linux or Windows x64 (experimental on Windows) | **Also AMD, CPU, and Docker** |
| Models | Llama 3.1, Llama 3.2, Qwen3 | **A large library** |
| License | MIT | MIT |

Sizes are our two built programs and Ollama’s Apple Silicon download on 26 December 2026. We haven’t measured the speed of the two against each other. Our [benchmarks](./benchmarks.html) cover llama.cpp and vLLM.

## Move a model over

Point the server at a GGUF from Hugging Face. There’s nothing to import.

```sh
./llama-blood-server models/l32-3b-q4_k_m.gguf
```

Then change your client’s base URL from port 11434 to `http://127.0.0.1:8080`, with `/v1` for OpenAI clients. Clients that use Ollama’s own `/api` routes need an OpenAI or Anthropic mode.

## Choose this if

Choose llama.blood if you keep your own GGUF files, run [agents on a shared prompt](./agents.html), or want a small engine you can read. Choose Ollama if you want one command to pull any model.

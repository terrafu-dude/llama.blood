# llama.blood and LM Studio

llama.blood is a 2.3 MB open-source engine for your terminal and your code. LM Studio is a 702 MB desktop app with a closed source. That makes the llama.blood programs about 300 times smaller.

## Side by side

| | llama.blood | [LM Studio](https://lmstudio.ai/docs/app) |
| --- | --- | --- |
| Size on a Mac | **2.3 MB** | 702 MB |
| Source code | **Open, MIT** | Closed app, with some open parts |
| GPU kernels | **Its own Metal and PTX Tensor Core code** | From llama.cpp and MLX |
| Your existing GGUF | **Pass the path** | Import it into the app’s model folder |
| Background service | **None. It runs while you run it** | The app, or the `llmster` daemon |
| CLI without network code | **Yes, 0 network symbols** ([Windows: 4 Winsock helpers](./privacy.html)) | No, `lms` calls the app |
| Prompt cache after a restart | **Yes, with `--kv-cache-dir`** on macOS and Linux | [MLX disk cache, cleared on unload](https://lmstudio.ai/blog/mlx-engine-agentic-workloads) |
| NVIDIA on headless Linux | Yes, tested on L4 and H100 | Yes, with [llmster](https://lmstudio.ai/docs/developer/core/headless) |
| APIs | OpenAI and Anthropic | OpenAI, Anthropic, and its own |
| Chat | Terminal | **Desktop app** |
| Find a model | Download a GGUF yourself | **Search inside the app** |
| Platforms | Apple Silicon, NVIDIA on Linux or Windows x64 (experimental on Windows) | **Also AMD and CPU** |

Sizes are our two built programs and LM Studio’s Apple Silicon download on 26 December 2026. We haven’t measured the speed of the two against each other. Our [benchmarks](./benchmarks.html) cover llama.cpp and vLLM.

## Choose this if

Choose llama.blood if you want a server you can build, read, and run on a [headless NVIDIA machine](./download.html#linux-with-nvidia-cuda), or [agents that share one prompt](./agents.html). Choose LM Studio if you want to browse and chat with models in a desktop app.

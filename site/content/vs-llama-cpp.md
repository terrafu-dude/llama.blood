# llama.blood and llama.cpp

Move a shared-prompt workload to llama.blood and you get up to 3.92× the throughput from the same GGUF file. Stay with llama.cpp for single chats, large models, and wider hardware support.

## Side by side

| | llama.blood | [llama.cpp](https://github.com/ggml-org/llama.cpp) b13707 |
| --- | --- | --- |
| 16 requests, one shared prompt | **2,533 tok/s** | 646 tok/s |
| First token, 16 requests | **275 ms** | 1,583 ms |
| Decode after the first token, 16 requests | **3,881 tok/s** | 1,317 tok/s |
| GPU memory, 16 requests | **3.8 GiB** | 9.5 GiB |
| One request | 322 tok/s | **358 tok/s** |
| First token, one request | 26 ms | **16 ms** |
| Qwen3 32B, engine only, 16 agents | 547 tok/s | **843 tok/s** |
| Size on a Mac | **2.3 MB** | 18 MB |
| CLI without network code | **Yes, 0 network symbols** ([Windows: 4 Winsock helpers](./privacy.html)) | No, it can fetch models |
| CUDA activations for quantized weights | **FP16** | 8-bit (`Q8_1`) |
| Prompt cache after a restart | `--kv-cache-dir` on macOS and Linux, 21.6× faster than a cold read | `--cache-disk`, experimental |
| Hardware | Apple Silicon, NVIDIA on Linux or Windows x64 (experimental on Windows) | **Also CPU, AMD, Intel, and Vulkan** |
| Models | Llama 3.1, Llama 3.2, Qwen3 | **Many more architectures, and images** |
| Server | OpenAI and Anthropic chat, loopback only | **Also a web UI, embeddings, API keys, and any host** |

Speed and memory come from an NVIDIA H100 over HTTP with Llama 3.2 3B Q4_K_M, except the Qwen3 row. The memory gap depends on flags: llama-server reserved 4,096 tokens for each of 16 slots, and llama.blood kept one shared prefix and 512 private tokens per agent. We haven’t timed the two disk caches against each other. [Method and every result](./benchmarks.html)

## When to switch

Try llama.blood when your agents start together with the same long instructions or source files. Put each agent’s question last. The server can then batch the work on everything up to the first difference.

For example, send the same patch to two reviewers. Ask one to trace the error path and the other to check the tests. Put the patch first in both requests. A different reviewer name at the top can spoil the match.

## When to stay

- Keep llama-server for one conversation at a time. It delivered more tokens per second in every single-request HTTP test.
- Keep llama.cpp in the comparison for Qwen3 32B Q4_K_M. Its engine was faster at every batch size we measured on the H100.
- For Llama 3.1 8B on the L4 or H100, include vLLM in your trial. Its AWQ INT4 run beat both GGUF servers at 8 and 16 concurrent requests.
- If each agent carries a long, different history, expect requests to queue. Extra slots alone won’t fix that.

[Compare the results by model](./benchmarks.html)

## Run the same GGUF

After you [install llama.blood](./download.html), run these from the directory containing `models/`. Try one server at a time if the GPU can’t hold two copies of the model.

Start llama-server on port 8080.

```sh
llama-server -m models/l32-3b-q4_k_m.gguf --host 127.0.0.1 --port 8080 -np 8
```

Try llama.blood on port 8081.

```sh
./llama-blood-server models/l32-3b-q4_k_m.gguf --port 8081 --agents 8
```

Use `http://127.0.0.1:8081/v1` for OpenAI Chat Completions or `http://127.0.0.1:8081` for Anthropic Messages. Set the client key to `local`. Keep your provider keys out of the test.

## Translate the flags

| [llama-server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | llama-blood-server | What changes |
| --- | --- | --- |
| `-m FILE` | `FILE` | Put the GGUF path first. |
| `--port N` | `--port N` | Set the port explicitly when comparing servers. |
| `--host 127.0.0.1` | Omit | The server only listens on IPv4 loopback. |
| `-np N` | `--agents N` | Choose 1 to 16 active requests. They must fit the same batch. |
| `-c N` | `--ctx P --tail T` | Size these separately. P limits each input prompt. T covers its private tokens and generation. Don’t copy the old context value blindly. |
| `-ngl N` | Omit | No layer offload control or CPU fallback. |

## What’s missing

There’s no CPU-only or Vulkan backend. Stick to the [checked Llama and Qwen models](./models.html). The server accepts text and tool messages. It has no image input, embeddings, Responses API, browser chat UI, or API key authentication.

Tool selection is automatic unless you disable tools. If your app must force a particular function, keep that request on your current server.

## Decide on your own traffic

Start both trials with a warm prompt. Send the same batch with fresh private questions, then repeat with a single request. Compare output quality, time to first token, and total output tokens divided by elapsed time. Count truncated replies separately.

[Read the benchmark method](./benchmarks.html#how-we-measured-http) or [configure the server](./server.html#server-flags).


## Choose this if

Choose llama.blood if you run agents, reviewers, or evals on a common prompt, or want a CLI with no network code. Choose llama.cpp if you mostly chat alone, need a CPU fallback, or rely on a server feature listed above.

# Use the command line

The [install](./download.html) builds `blood_cpp`, a 685 KB program with no network capability. Run these examples from the repository root with the example GGUF in `models/`.

## Help and version

```sh
./blood_cpp --help
./blood_cpp --version
```

`llama-blood-server` takes the same two flags.

## Inspect the input

The first command prints the model settings and tensors. The second shows how the tokenizer splits a text file into token IDs.

```sh
./blood_cpp info models/l32-3b-q4_0.gguf
./blood_cpp tokenize models/l32-3b-q4_0.gguf tests/prompts/shared_3072.txt
```

## Chat in the terminal

```sh
./blood_cpp generate models/l32-3b-q4_0.gguf --chat \
  --system "Be brief." --prompt "In one sentence, what does mmap do?" -n 200
```

This streams one reply and exits. Use `--file prompt.txt` in place of `--prompt` for longer input. The `-n` value caps new tokens. If the prompt plus `-n` exceeds the model’s `context_length`, the command stops with an error before it generates.

## Sampling

Raw generation defaults to the most likely token at each step. Chat or any sampling flag enables sampling. Use `--temp 0` for greedy decoding. Set `--seed 42` to repeat a draw sequence. Other controls include `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, and `--repeat-last-n`.

## Chat templates

With `--chat`, use `--system` for instructions and `--no-think` to skip Qwen3’s thinking preamble. If detection fails, set `--chat-template llama3` or `--chat-template chatml` as appropriate.

## Run the agent demo

```sh
./blood_cpp agents models/l32-3b-q4_0.gguf \
  --prefix tests/prompts/shared_3072.txt \
  --suffixes tests/prompts/suffixes.json \
  -n 64 --demo
```

The prefix file holds the common text. The suffixes file holds a JSON array of strings, one question per agent. The example opens eight panes. Replace the files to try your own batch of up to 16. Use `--json` in place of `--demo` for token IDs and timings.

[See how the agents share a prompt](./agents.html).

## Check the executables

The CLI package omits `.Net`, so the Blood compiler rejects network calls in its code. On macOS and Linux, the seal check scans the binary’s imported symbols and linked libraries: 0 network symbols in `blood_cpp`, and 6 in the server, which needs them. On Windows, the CLI has [four Winsock imports](./privacy.html), and none of them can open a connection or send data. The CLI retains `.Process`, which permits child processes, and Blood’s capability checks don’t cover native bridge code. Use an OS sandbox if you need network isolation.

```sh
bash tests/check_seal.sh llama-blood-server
```

On Metal and CUDA, 269 of 269 kernel cases match NumPy. CUDA keeps 16-bit activations where llama.cpp rounds them to 8 bits. [Verification](./benchmarks.html#verification-and-numerical-precision) has the full results and tolerances.

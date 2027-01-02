# Speculative decoding for GGUF models

On the [Vulkan backend](VULKAN.md), the target model verifies proposed tokens in batches. `--draft N` uses repeated n-grams from the current conversation. `--draft-model PATH` uses a compatible DFlash2 GGUF. Both operate on greedy decoding; sampled requests run ordinary decoding.

```sh
# N-gram drafting without a second model
./blood_cpp generate model.gguf --draft 8 --prompt "Continue this pattern:" -n 128

# DFlash2 with Muse Glimmer 1.5
./blood_cpp generate Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --chat --temp 0 --prompt "Explain Vulkan subgroups." -n 128

./llama-blood-server Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

Speculation is off by default. `--draft` accepts `0` to `15`; it defaults to `15` when a drafter path is supplied. `--draft 0` disables guesses and skips loading the drafter. `--draft-p-min` sets the DFlash2 confidence cutoff from `0` to `1` (default `0`).

The server uses GGUF speculation when one greedy request can verify into shared KV. Coalesced concurrent requests use the regular engine. A later request joins only if its prompt matches the current shared prefix; otherwise it waits for its own group. With a DFlash2 drafter loaded, the server prefills both models rather than restoring target-only KV from disk, and `--prefix-slots` stays at `1`. Inkling 2 Mini keeps its own `--spec` and `--drafter` options.

![On-GPU DFlash2 draft and verify loop](assets/vulkan-dflash-arch.svg)

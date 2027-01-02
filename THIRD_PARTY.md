# Third-party code

`src/metal_bridge.m` follows the design of blood-metal's Objective-C shim (error text kept per
thread, retained handles passed as `uint64_t`). Its license:

MIT License

Copyright (c) 2026 blood-metal contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Inkling 2 Mini

`src/ink_*.blood` and `src/kernels/cuda/inkling/` are our own code. They contain no source text of another project.
The arithmetic follows public references, so that results can be compared:

- [vLLM](https://github.com/vllm-project/vllm) at commit 99bbe6c20f (Apache-2.0), `vllm/models/inkling2/nvidia`: the order
  of operations, the roundings to BF16, the scales of the NVFP4 and MXFP8 products, and the normalized weights of the
  experts. `tests/ink_oracle.py` runs this code from its published image to record reference results.
- vLLM's DFlash-2 drafter (Apache-2.0), `model_executor/models/qwen3_dflash.py` and `qwen3_dflash2.py` and
  `v1/worker/gpu/spec_decode/dflash2/`: the layout of the drafter's block, its rotary positions, and the scores of token pairs.
  The weights come from the published model Inkling-2-Mini-DFlash2 (Apache-2.0) and are not part of this repository.
- [samedice-sglang](https://github.com/Heman10x-NGU/samedice-sglang) (Apache-2.0, Copyright 2026 Hemant), patch 0012: the rule of
  `--ze-mode sb`, which gives a guess a head start that grows with the guesses behind it, and the KL divergence it reports.
  `src/ink_spec.blood` is our Blood version of that rule.
- The model's own files (`config.json`, `tokenizer.json`, `chat_template.jinja`): the layer order, the word split, and the
  layout of chat prompts.
- [NVIDIA's PTX documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/): the operand layout of the tensor
  core instructions in `mma.cuh`.
- The Unicode Character Database 15.1, as Python 3.13 ships it: the tables in `src/ink_unicode.blood`, which
  `tools/ink_unicode.py` generates.

## ggml

`src/kernels/cuda/iq3.cuh` holds the IQ3_S codebook `iq3s_grid` of ggml, copied unchanged.
`tests/kernel_cases_iq3.py` checks it against the `gguf` package.

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

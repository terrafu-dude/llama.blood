# Product

## Platform

web

## Users

People who run language models on their own Mac or NVIDIA machine, usually with llama.cpp, Ollama, or LM Studio today. Many run several agents at once. They read benchmark tables with suspicion and decide in under a minute whether to try something.

## Product Purpose

llama.blood is an LLM inference engine written from scratch in Blood 0.0.28 with its own Metal and CUDA kernels. It has a CLI and a server with the OpenAI and Anthropic chat APIs. Success for the site: a visitor knows whether llama.blood can replace their llama-server, trusts the numbers, and builds it.

## Positioning

A llama.cpp alternative written in Blood: a complete local engine with a command line and a server. Its strongest case is several requests that share one long prompt. At 16 requests it beat the best llama-server setting we tried in every HTTP test. At one request, llama-server won every time, and the site says so with the exact share.

## Brand Personality

Exact, dry, unhurried.

## Anti-references

Dripping-blood gore, generic SaaS dark gradients, invented benchmarks or testimonials.

## Design Principles

- Show the mechanism working before describing it.
- Print the number together with its source and its conditions.
- Say where llama.cpp and vLLM are ahead.
- Never say sixteen agents share one physical read: the kernels group eight rows at a time.
- Lead with the whole product. Shared prompts are one feature and have their own page.
- Blood red (`#e81728`) ground with pure black (`#09080a`) bands: the terminal, the charts, tables, and code sit on black. There, bright red marks llama.blood and dark venous red marks llama-server.
- One visual idea: blood cells moving through vessels. The name, the vein, the speed bars, and the menus all use it.

## Accessibility & Inclusion

WCAG 2.2 AA contrast, full keyboard use, a complete page under prefers-reduced-motion.

Assumption: written from the brief and README without a user interview.

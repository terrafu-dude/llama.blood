# Distributed llama.blood cluster service — design

Status: **DRAFT — awaiting David's review.** No implementation ticket is unblocked until this
design is approved (see `t_edccde82`, gated on an approval comment on the design ticket).
Author: researcher worker. Branch: `cluster-design`, base `main` @ `c2ef293`.

Every claim about llama.blood below was verified by reading the code on this branch, not assumed
from llama.cpp. File:line citations are given so the reviewer can check each one.

---

## 1. TL;DR

1. **llama.blood cannot run on this host today.** The engine has exactly two GPU backends —
   Apple Metal and NVIDIA CUDA/PTX (`src/metal.blood`, `src/cuda_bridge.c`,
   `tools/build_cuda.sh` targeting sm_80/89/90/120a). There is no ROCm, no Vulkan, and no CPU
   inference path (CPU is used only by the sampler, `src/sampler.blood:1`). The host is a Ryzen
   AI Max+ 395 with a Radeon 8060S — neither backend drives it — and the container has no GPU
   devices at all (`/dev/dri`, `/dev/kfd` absent; verified on this machine). Any plan that says
   "just run inference here" is wrong today.
2. **Therefore "cluster" realistically means two things:** (a) a control plane + router over
   one-or-more *NVIDIA* nodes running unmodified `llama-blood-server` replicas (feasible with
   zero engine changes), and (b) a future prerequisite ticket: a Vulkan/ROCm backend (or GPU
   passthrough + hardware change) if the 8060S itself is to serve.
3. **Tensor/pipeline parallelism is out of reach without engine surgery.** There is no
   cross-device communication, no RPC, no NCCL usage anywhere in `src/` or `server/` (verified
   by grep); the model graph is monolithic and single-GPU; the engine is explicitly
   single-threaded (`server/engine.blood:2`). Do not promise these.
4. **What we recommend:** a replica-level cluster (data parallelism) fronted by a
   prefix-affinity router, operated by an evo-style gated optimization loop. Every config or
   kernel change is an experiment that must pass correctness gates (greedy-token parity against
   recorded references) and beat the incumbent champion on throughput, or it is discarded. The
   cluster is always in the last-known-good ("champion") state — the evo discipline applied to
   infrastructure instead of code scores.
5. **Two hard constraints shape everything:** the server binds `127.0.0.1` only with no flag to
   change it (`server/main.blood:161-164`, README "Safety"), and it has no authentication.
   Multi-node therefore needs either a minimal `--bind` server change (one small ticket, blood
   rules apply) or per-node SSH tunnels. Auth must live in the router.

---

## 2. Survey

### 2.1 What llama.blood is today (verified)

**Engine and scheduling** (`server/engine.blood`, 506 lines):

- Single process, single thread: "The scheduler: up to 16 requests share one prefilled prefix
  and decode together. `Engine.pull` drives it. Nothing here runs on another thread."
  (`server/engine.blood:1-2`). State is one mutex-protected `Engine` (`server/main.blood:157`).
- Shared-prefix batching: requests arriving within 5 ms (`COALESCE_NS`, `engine.blood:10`) that
  share a token prefix run as one group; later requests join when their private rest is ≤ 256
  tokens (`REST_MAX`, `engine.blood:6`) and matches the running group's full shared prefix
  (`can_join`, `engine.blood:116-118`). Groups run **one at a time** (`engine.blood:224-227`).
- Capacity: `--agents` 1–16 for GGUF models; Inkling 2 Mini up to 64 (`INK_CREW = 64`,
  `src/ink_layout.blood:26`). Hard cap of 256 live requests (`MAX_LIVE`, `engine.blood:14`).
- `--prefix-slots N` keeps N shared prefixes resident in GPU memory; switching swaps slots
  between groups only (`Parked`, `engine.blood:79-83`, `use_prefix`, `engine.blood:265-274`).
  Each extra slot costs `ctx × layers × kv_heads × head_dim × 4` bytes (README).
- Private per-request state lives in a tail cache (`--tail`, default 1024 tokens); reply length
  is capped by `tail − private_rest + 1` (`engine.blood:300-302`).
- KV disk cache (`--kv-cache-dir`): full 256-token blocks of the shared prefix, one file per
  block, key = BLAKE3 chain over the whole model file + every preceding token
  (`server/kvstore.blood:1-16`), FP16, `KV_VERSION = 1`, dirs 0700 / files 0600, LRU eviction,
  10 GB free-space reserve. Cache is **local to one server process** — there is no network
  sharing of KV blocks. Measured effect: 3,106-token prompt first-token 9.06 s → 0.42 s (21.6×,
  README "Prompt cache on the SSD").
- Speculative decoding exists for Inkling 2 (`--spec dflash2`, `--ze-mode`), token-identical
  under `ze` (README). Not a distribution mechanism.

**Server surface** (`server/main.blood`, `server/routes.blood`, `site/content/server.md`):

- Routes: `POST /v1/chat/completions` (OpenAI, streaming, tools), `POST /v1/messages` +
  `/v1/messages/count_tokens` (Anthropic, streaming, tools), `GET /v1/models`, `GET /health`
  (status, active/queued requests, step count).
- **Binds `127.0.0.1` only, no option to change** (`server/main.blood:161-164`; README: "The
  server listens on `127.0.0.1` and has no option to change that"). Checks Host header, rejects
  unlisted browser origins, JSON-only POSTs, 16 MiB body cap. **No API key check** — any key
  accepted. `/health` can block for one prefill chunk during a long prompt (README "Limits").
- One model per process. Model switch = restart.

**Backends** (`src/`):

- Metal: `src/metal.blood` + `src/kernels/*.metal` (Apple Silicon, macOS).
- CUDA: `src/cuda_bridge.c` + `src/kernels/cuda/*.cu` built by `tools/build_cuda.sh` for
  sm_80 (A100), sm_89 (L4), sm_90 (H100); Inkling adds sm_120a (RTX PRO 6000) via
  `BC_ARCHS=120a` (README). Tested on L4, H100, RTX 4090, RTX PRO 6000.
- **Nothing else.** No ROCm/HIP, no Vulkan, no CPU matmul/attention (grep of `src/`, `server/`
  for `rocm|vulkan|hip|cpu` returns only the CPU sampler). README's contribution list explicitly
  invites "Vulkan and CPU backends" — i.e., they do not exist.
- Inkling 2 Mini requires NVIDIA sm_90/sm_120a only ("It does not run on Metal", README).

**Verification culture** (this matters for the gates design, §4.3):

- Greedy tokens checked against `llama-server b13707` (20 prompts × 64 tokens, tie rules
  documented), kernels against NumPy (269/269), batched-vs-solo agent parity, CUDA-vs-Metal
  token parity, `compute-sanitizer` clean (README "Verification"; golden files in
  `tests/expected/greedy_*.json`, `agents_3b.json`).
- Benchmark discipline: `bench/http_bench.py` — greedy, 128 new tokens, one ~3,072-token shared
  system prompt, fresh questions per round, median over rounds, raw JSON with exact commands in
  `bench/results/`. Engine-level: `bench/run_bench.py`, `blood_cpp agents` / `jobs`.
- Repo process rules (`docs/PLAN.md`): frozen files (`docs/FROZEN.sha256`), verify stages,
  "never loosen a tolerance", "a correct BLOCKED report is a successful outcome". The cluster
  design adopts the same rules for its code tickets.

### 2.2 Host reality check (verified on this machine, 2026-12-30)

- CPU: AMD Ryzen AI Max+ 395, 32 cores. RAM: 122 GiB (91 GiB already used by other work).
- GPU: Radeon 8060S (integrated). **No `/dev/dri`, no `/dev/kfd`** in this container; no
  `nvcc`, no `rocm-smi` on PATH.
- Consequences:
  1. Even with device passthrough fixed, the 8060S has no llama.blood backend (Metal is macOS;
     CUDA is NVIDIA). A Vulkan or ROCm/HIP backend would have to be written first — that is a
     substantial engine project (upstream explicitly wants it as a PR), not a cluster-service
     task.
  2. Until passthrough is fixed, not even a future ROCm backend could be tested here.
  3. The realistic near-term serving hardware is an **NVIDIA node** (anything sm_80+ for GGUF
     models; H100 / RTX PRO 6000 for Inkling 2 Mini), reachable over the network, with this
     host running the control plane, router, and benchmark harness (all CPU-only work).

### 2.3 The evo model (github.com/evo-hq/evo, cloned and read)

evo is an "autoresearch orchestrator": you give it a codebase, it discovers what to measure,
then runs experiments in a loop, keeping what improves the score and discarding what doesn't
(README). Mechanics that matter for us:

- **discover → optimize**: `/evo:discover` instruments a benchmark and attaches gates;
  `/evo:optimize` runs the loop until the score stops improving.
- **Tree search over greedy hill climb**: experiments fork from committed nodes; multiple
  directions can be explored; frontier strategies (argmax, top_k, epsilon_greedy, softmax,
  pareto_per_task) choose what to extend next.
- **Gates**: pass/fail commands (exit 0 = pass) that run on *every* experiment. "An experiment
  that fails a gate is discarded even if its score beats the current best. Without gates, the
  search will find ways to return a constant, skip work, or trade correctness for speed."
  Gates inherit down the tree. (`README` "Gates"; SDK implementation: `sdk/node/src/gate.js` —
  a list of checks, `finish()` exits 0 iff all passed.)
- **Shared state**: failure traces, annotations, and discarded hypotheses are visible to every
  future experiment before it chooses what to try.
- **Isolation**: each experiment runs in its own git worktree (or pool/ssh/cloud backend), so
  the working tree is always the last committed good state.
- **Observability**: dashboard over experiments and scores.

### 2.4 Distributed-inference patterns, ranked by feasibility for *this* codebase

| Pattern | What it needs | Feasible today? | Why |
|---|---|---|---|
| **Replica cluster + prefix-aware routing** (data parallelism) | N independent `llama-blood-server` processes + a router | **Yes — zero engine changes** | Each replica is already a complete OpenAI/Anthropic server; the engine's shared-prefix batching is per-process, so routing prefix-similar requests to the same replica preserves its win |
| KV-cache *sharing* across nodes | network KV transfer, identical GPU layouts | No | Disk cache is per-process and local (`kvstore.blood`); GPU blocks are never exported; no network code in the engine. Mitigation: **locality routing** — pin a prompt family to the node whose `--kv-cache-dir` is warm |
| Multi-process on one GPU | nothing | Possible but usually wrong | One process already batches 16 (64 Inkling) agents; extra processes contend for the same GPU. Only useful for model multiplexing (several models, router picks by name) |
| Pipeline parallelism (layers across devices) | layer-split graph, stage RPC, activation transfer | No | Monolithic single-GPU `Graph` (`server/main.blood:101`); no RPC anywhere (grep-verified); engine single-threaded |
| Tensor parallelism (matmul split across devices) | collectives (NCCL/RCCL), split kernels, fused attention across ranks | No | No collective ops in `src/`; CUDA kernels assume one device's full weights; the CLI is even network-sealed by design (`tests/check_seal.sh`) |
| Speculative decoding as "distribution" | drafter + verifier on one device | Exists (Inkling `--spec dflash2`) | It is a per-node throughput lever, not a scaling mechanism — but it is a great *optimization-loop candidate* (§4.3) |

---

## 3. Architecture

### 3.1 Topology (recommended): replica cluster + prefix-affinity router

```
                         ┌────────────────────────────────────────────┐
 clients (OpenAI/        │  router  (cluster entrypoint)              │
 Anthropic SDKs,         │  - OpenAI+Anthropic passthrough, SSE-safe  │
 Claude Code) ──────────▶│  - route by model name + prefix affinity   │
                         │  - API-key auth, rate limits               │
                         └───────┬───────────────┬────────────────────┘
                                 │               │
                    ┌────────────▼──┐       ┌────▼─────────────┐
                    │ node A        │       │ node B (future)  │
                    │ llama-blood- │       │ llama-blood-     │
                    │ server        │       │ server           │
                    │ + kv-cache-  │       │ + kv-cache-dir   │
                    │   dir (warm) │       │                  │
                    └────────────▲──┘       └────▲─────────────┘
                                 │               │
                         ┌───────┴───────────────┴────────────┐
                         │ controller + node agents           │
                         │ - registry (static config → YAML)  │
                         │ - health poll /health              │
                         │ - start/stop, flag rendering       │
                         │ - champion config store            │
                         ├────────────────────────────────────┤
                         │ benchmark harness + optimization   │
                         │ loop (evo-style gates, §4.3)       │
                         └────────────────────────────────────┘
```

- **Replicas** are unmodified `llama-blood-server` binaries, one model each, each with its own
  `--kv-cache-dir`. Nothing about the engine changes.
- **Router** is the only component clients see. It speaks both APIs (pass-through with light
  rewrite of `model` → replica), enforces an API key (the servers have none), and is
  streaming-safe (SSE chunks forwarded as they arrive; `Engine.pull` already streams in ≤32 KiB
  writes, `engine.blood:16`).
- **Controller** keeps desired state (cluster.yaml) vs actual state (health polls), renders
  per-node flags, and owns the champion config. Phase 1 discovery is a static YAML node list;
  dynamic discovery (mDNS/etcd) is a later ticket, only if nodes are added/removed often.
- **Health**: poll `GET /health` with a generous timeout (it can block one prefill chunk,
  README). Node is *draining* when `active > 0` (don't restart mid-group), *down* on probe
  failure. `/health` also exposes queued count and step count — useful liveness signal.

### 3.2 The bind problem (decision needed)

Servers listen on `127.0.0.1` only, no flag. Two options:

- **Option 1 (recommended): minimal server change — add `--bind ADDR`.** Small, testable,
  blood-rules ticket (`blood check`/`lint`/`test` green; Host/Origin policy kept; document the
  security consequence: with no auth in the server, `--bind` must only be used on a trusted
  network segment, and the router in front enforces keys). Keeps multi-node simple and
  performant.
- **Option 2: no engine change — SSH tunnels per node** (`ssh -L` forward to each node's
  127.0.0.1:8080, router talks to the tunnels). Works today, adds tunnel supervision and
  latency/robustness burden; fine for 2–3 nodes, painful at scale.

The design proceeds with Option 1 but flags it as an open question (§6, Q4). If David says
"engine untouched", Option 2 is the fallback and Phase 1 shrinks to single-host control plane.

### 3.3 Config model

One declarative file, e.g. `cluster/cluster.yaml`:

```yaml
nodes:
  - name: node-a
    host: 10.0.0.11            # or "local" for the control-plane host
    model: models/l32-3b-q4_k_m.gguf
    flags: { ctx: 8192, tail: 1024, agents: 16, prefix_slots: 2, kv_cache_dir: ~/.cache/lb-kv-a, kv_cache_gb: 40 }
router:
  listen: 0.0.0.0:9000
  api_keys_file: cluster/keys.txt
  affinity: prefix-hash        # route same-prefix families to same node
champion:
  config: cluster/champion.yaml   # last config that passed all gates
  binary: builds/llama-blood-server-<sha>
```

- The controller renders node flags from this file; **humans never edit running flags by hand**
  — flag changes are experiments (§4.3), which is what keeps the cluster always-working.
- `--prefix-slots` and `--kv-cache-dir` are the two knobs that make prefix-affinity routing pay
  off: a node that has seen a prompt family keeps it warm in GPU (slots) and on disk (kv dir).

### 3.4 GPU passthrough requirement (container)

Current state (verified): `/dev/dri` and `/dev/kfd` do not exist in this container; no NVIDIA
devices either. Checklist before any GPU work happens anywhere:

1. **Decide the target GPU path**: NVIDIA node (works with today's engine) vs 8060S (needs a
   new Vulkan/ROCm backend — separate design, §5 risk R1).
2. **Container config** (whoever owns it): mount `/dev/dri` + `/dev/kfd` (ROCm/Vulkan path) or
   `--gpus all` / nvidia-container-toolkit (CUDA path); add the container user to `render`/
   `video` groups.
3. **Verify before benchmarking**: `blood_cpp selfcheck` (opens the GPU, checks kernels), then
   one greedy-parity prompt against `tests/expected/` goldens. **Never fabricate or extrapolate
   benchmark numbers** — if a gate cannot run because hardware is missing, the experiment is
   BLOCKED, reported, and discarded (repo culture, `docs/PLAN.md`).
4. The optimization loop treats "gate could not run" as fail-closed: no promotion without a
   real gate pass.

---

## 4. Throughput-driven optimization loop (evo-style)

### 4.1 Objects

- **Champion**: the last config+binary that passed every gate and is deployed. The cluster's
  live state *is* the champion state. Rollback = redeploy champion (restart nodes with
  champion flags; `--kv-cache-dir` survives restarts, which is exactly its purpose).
- **Experiment**: one proposed change — a flag-set change (`--agents`, `--tail`, `--ctx`,
  `--prefix-slots`, kv size), a kernel build (new `tools/build_cuda.sh` output), or a
  scheduling change — built in a worktree/branch, evo-style.
- **Shared state**: log of discarded hypotheses + failure traces (evo), so future experiments
  don't repeat dead ends.

### 4.2 Metrics (measured by the harness, §4.4)

- **Score (primary)**: aggregate tok/s on the standard workload (shared-prefix fan-out, the
  engine's home turf), median over ≥3 rounds with fresh questions (existing `http_bench.py`
  discipline).
- **Secondary / guard metrics**: single-stream greedy tok/s (T=0, 1 agent), TTFT cold and warm,
  p99 TTFT, error rate, KV-cache hit rate (parse `kv cache: loaded N blocks` from server
  stderr), GPU memory high-water.
- Workload variants are scored separately (evo's `pareto_per_task` idea): e.g. "long shared
  repo prompt, 16 agents" vs "short prompts, 64 Inkling agents" vs "single user latency".
  A candidate improves the *portfolio*, not just one number.

### 4.3 Gates (pass/fail, run on every experiment; fail ⇒ discard even if faster)

- **G1 Correctness — greedy parity**: fixed prompt set (extend `tests/expected/` goldens; add
  cluster-relevant prompts incl. multi-turn and tool-call traces). Candidate must reproduce
  reference greedy tokens within the repo's existing tie rules (README "Verification"). This is
  the anti-goodhart gate: it catches "faster by computing less".
- **G2 Batch-parity**: 1-agent tokens == 8-agent tokens == 16-agent tokens for the same
  prompts (the property the repo already verifies; a regression here means a kernel/scheduling
  bug, whatever the throughput).
- **G3 KV-cache round-trip parity**: with `--kv-cache-dir`, restart + restore must produce the
  same tokens as a cold run (`tests/check_kvstore.py` pattern).
- **G4 Stability floor**: zero non-2xx responses, zero mid-stream errors, no crash/restart
  during the benchmark; TTFT p99 ≤ champion × 1.5 (catches "throughput up, latency collapse").
- **G5 (canary, before promotion to full traffic)**: route a small share (e.g. 5–10%) of live
  traffic to the candidate replica for a bounded window; compare error rate and TTFT against
  champion under real load. Promotion only if clean.

Gate semantics mirror evo exactly: any command exiting 0/1; gates inherit (G1–G3 run on every
experiment; G5 only at promotion); a failing gate discards the experiment regardless of score.

### 4.4 Benchmark harness plan

Extend the existing harness rather than replace it:

- `bench/cluster_bench.py` (new): imports/reuses `bench/http_bench.py` methodology (greedy,
  128 tokens, ~3,072-token shared system prompt, fresh questions per round, median, raw JSON
  with exact commands into `bench/results/`). Additions:
  - target can be a **router URL** (cluster) or a direct server (node) — same request stream;
  - per-node attribution via `/health` polling during the run (active/queued/step deltas) and
    optional per-replica server logs;
  - arrival-pattern modes: synchronized fan-out (today), staggered arrivals, prefix-family mix
    (several shared prompts, exercising `--prefix-slots` and affinity routing);
  - **correctness-probe mode**: fixed prompts, T=0, tokens compared against golden files
    (G1–G3 automation);
  - KV-hit reporting parsed from server stderr.
- Determinism notes carried over: greedy T=0, fixed seeds where sampling, the template's fixed
  date quirk (`http_bench.py` `DATE`), one warm-up round excluded from counts.
- Results are committed JSON (existing culture) — the optimization loop's score history lives
  in `bench/results/cluster-*.json`.

### 4.5 The loop

1. Pick next experiment: flag-space walk or hypothesis from shared state (evo frontier:
   start argmax on the score portfolio, add epsilon-greedy once there are ≥2 live directions).
2. Build candidate (worktree; `blood check`/`lint`/`test` green if code touched).
3. Run harness on an idle shadow replica → G1–G4. Fail ⇒ discard, log hypothesis + trace.
4. Pass and score > champion beyond noise (≥3 rounds, fresh questions; require improvement >
   run-to-run spread, else "no change") ⇒ canary (G5).
5. Canary clean ⇒ promote: champion := candidate; controller redeploys all nodes with the new
   config; old champion retained as rollback. Canary dirty ⇒ discard, nodes untouched.
6. Loop until score stops improving (evo termination), then switch to maintenance mode
   (regression-only: G1–G4 on every merge).

Exclusive-resource sizing, evo-style: benchmarks needing the whole GPU run **one experiment at
a time**; multi-node portfolio checks can parallelize across nodes.

### 4.6 What the loop can actually climb (concrete knob list)

- `--agents` (1–16 / 64), `--tail`, `--ctx`, `--prefix-slots`, `--kv-cache-size`, `--no-think`
- kernel builds: `BC_ARCHS` variants, future kernel optimizations (README shows kernel work is
  where the big wins came from: 2.3× attention, 8× MoE router)
- `--spec dflash2` / `--ze-mode` on Inkling nodes (token-identical under `ze` — G1 passes by
  construction; the climb is pure throughput)
- routing policy weights (affinity strength, slot-replacement rules) — measured via KV-hit
  rate and TTFT, gated by G1 (routing must never change tokens; it only moves requests)

---

## 5. Risks and unknowns

- **R1 (largest): no backend for the 8060S.** If David wants inference *on this host*, the
  prerequisite is a Vulkan or ROCm/HIP backend — a real engine project (upstream's welcome-PR
  list), plus device passthrough. Until then the cluster serves from NVIDIA hardware only, or
  the control plane is built against mock/llama.cpp nodes (useful for testing the router and
  loop mechanics, explicitly labeled as such — never as benchmarks).
- **R2: one prefix group at a time.** The engine runs groups sequentially; a cluster with
  heterogeneous prompt families can thrash `--prefix-slots`. Affinity routing + slot sizing are
  the mitigation; the loop measures it (KV-hit rate).
- **R3: security.** Servers have no auth and (today) loopback-only binding. `--bind` + no-auth
  means the network segment must be trusted; router keys are the only gate. KV cache files can
  reveal prompts (server warns; 0700/0600; delete dir to forget) — multi-node widens the
  exposure surface; document per-node cache retention.
- **R4: Inkling 2 Mini hardware lock-in** (sm_90/sm_120a only). If the target models include
  Inkling, the node list is constrained to H100/RTX PRO 6000 class.
- **R5: benchmark noise.** Single-host thermal throttling (seen on M4, README) and cloud GPU
  variance; mitigated by medians over rounds, fresh questions, and requiring improvement beyond
  spread before promotion.
- **R6: the loop optimizes configs, not code.** Kernel-level wins still come from humans/PRs;
  the loop's job is to not regress them and to climb the flag/routing space safely.

---

## 6. Open questions for David

1. **Scope — single-host vs multi-host, and the hardware question.** Accept that this host
   cannot run llama.blood inference today (no Metal/CUDA backend for the 8060S; no GPU
   passthrough)? Options:
   (a) target an NVIDIA node now, control plane here; (b) invest in a Vulkan/ROCm backend so
   the 8060S can serve (bigger project, separate design); (c) build Phase 1 control plane +
   router + harness against mock/llama.cpp nodes first. Which?
2. **Models.** Which models must the cluster serve? Llama 3.2 3B / Qwen3 4B / Llama 3.1 8B
   GGUF (broad GPU support) vs Inkling 2 Mini (needs H100/RTX PRO 6000, unlocks 64 agents +
   `--spec dflash2`)? This decides node hardware and whether `--ze-mode` is in the climb space.
3. **API compatibility.** OpenAI endpoint only, or also Anthropic `/v1/messages` and Claude
   Code-style clients? Tool calling needed? (Router passthrough cost is similar either way,
   but test matrices differ.)
4. **May the server change?** Is a minimal `--bind ADDR` flag acceptable (Option 1, §3.2), or
   must the engine/server stay byte-identical (then SSH tunnels, Option 2)?
5. **Vulkan/ROCm backend appetite.** Do you want the 8060S path designed as a follow-up
   (upstream welcomes it), or is NVIDIA-only fine indefinitely?
6. **Container/device control.** Who can change the container's device mounts (passthrough),
   and on what timeline? Blocks any GPU verification here.
7. **Traffic reality.** Is there live traffic to canary against (G5), or is the loop
   benchmark-only for now? Determines whether Phase 5 ships with canary or stops at G1–G4.

---

## 7. Proposed implementation ticket split (proposal only — file nothing until approved)

Phase 0 — prerequisites (blockers for everything after):
- **P0.1** GPU passthrough + target-hardware decision (answers Q1/Q6). Verification: device
  nodes present, `blood_cpp selfcheck` passes on the chosen node.
- **P0.2** (if Q1=b) Vulkan/ROCm backend spike — separate design doc, out of scope here.

Phase 1 — minimal serving cluster (single host or 2–3 NVIDIA nodes):
- **P1.1** Server `--bind` flag (+ docs, security note) — *only if Q4=yes*; blood rules,
  `blood check`/`lint`/`test` green.
- **P1.2** Controller + node agent MVP: static YAML registry, health polling, start/stop,
  flag rendering, champion config store.
- **P1.3** Router: OpenAI+Anthropic passthrough, SSE-safe streaming, model-based routing,
  API-key auth.
- **P1.4** `bench/cluster_bench.py`: router-target mode, per-node attribution, correctness
  probe mode (G1–G3 automation), JSON results.

Phase 2 — optimization:
- **P2.1** Gate runner (G1–G4 as exit-code commands, evo-style inheritance).
- **P2.2** Hill-climb loop over the flag space with shared-state log of discarded hypotheses;
  champion promotion with rollback.
- **P2.3** Prefix-affinity routing (hash prompt families → nodes; warm-cache locality), gated
  by "routing never changes tokens".

Phase 3 — scale and hardening (later, coordinator files after Phase 2 lands):
- **P3.1** Dynamic node discovery; **P3.2** TLS + auth hardening; **P3.3** multi-model
  multiplexing; **P3.4** dashboard (evo-style experiment view).

Every code ticket follows repo rules: branch off main, blood check/lint/test green where code
is touched, frozen files untouched, BLOCKED reports instead of workarounds, no fabricated
benchmarks.

---

## Appendix A — evo concept → cluster-service counterpart

| evo | Cluster service |
|---|---|
| discover: instrument benchmark, attach gates | harness (§4.4) + gate set G1–G5 (§4.3) |
| optimize loop, hill climb | §4.5 loop over flags/kernels/routing |
| experiment = git worktree branch | candidate build in worktree; champion = deployed state |
| gate = exit-0/1 command, inherited | G1–G4 every experiment; G5 at promotion |
| discard failing experiment | fail-closed: no promotion without real gate pass |
| frontier strategies | argmax first; epsilon-greedy once ≥2 live directions |
| shared state (traces, dead ends) | discarded-hypothesis log in `cluster/state/` |
| dashboard | Phase 3 (P3.4); Phase 1–2 use JSON results + `/health` |
| backends (worktree/ssh/modal) | nodes are the backends; controller renders per-node |

## Appendix B — key verified citations

- Engine single-threaded, 16-agent shared-prefix scheduler: `server/engine.blood:1-2,6,10,14`
- Group join rules: `server/engine.blood:98-118` (`plan_group`, `can_join`)
- Prefix slots: `server/engine.blood:79-83,265-274`; `server/main.blood:115-121`
- KV disk cache format/keys/permissions: `server/kvstore.blood:1-40`
- Bind 127.0.0.1 only, no flag; no auth; Host/Origin checks; 16 MiB cap:
  `server/main.blood:161-164`; README "Safety"; `site/content/server.md` "Local access"
- Routes incl. `/health` fields: `site/content/server.md` "Routes"
- Backends Metal/CUDA only; Vulkan+CPU listed as wanted PRs: README "v1 scope and contributing";
  `src/metal.blood`, `src/cuda_bridge.c`, `tools/build_cuda.sh` (sm_80/89/90), README Inkling
  section (sm_120a)
- Inkling 64 agents: `src/ink_layout.blood:26` (`INK_CREW = 64`)
- No RPC/NCCL/distributed code: grep of `src/`, `server/` (2026-12-30)
- Verification goldens: `tests/expected/greedy_1b.json`, `greedy_3b.json`, `agents_3b.json`;
  README "Verification"
- Benchmark methodology: `bench/http_bench.py` (docstring), `bench/results/*.json`
- evo gates/loop/frontiers/backends: evo README ("How it works", "Gates"),
  `sdk/node/src/gate.js`
- Host facts: verified on this machine 2026-12-30 (32 cores, 122 GiB RAM, no `/dev/dri`,
  no `/dev/kfd`, no `nvcc`/`rocm-smi`; GPU = Radeon 8060S per `/proc/cpuinfo` + task context)
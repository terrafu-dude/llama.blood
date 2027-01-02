"""Linux and CUDA checks on Modal. Run from the repo root:

  modal run bench/modal_cuda.py::warm   build the cached base image, no GPU
  modal run bench/modal_cuda.py::cpu    build, seal check, and the no-driver error, no GPU
  modal run bench/modal_cuda.py::fetch  download the models to the Volume and check them, no GPU
  modal run bench/modal_cuda.py::gpu    every check on an L4, billed per second
  modal run bench/modal_cuda.py::gpu --stages kernels,memcheck    only these (see STAGES)

`fetch` cannot download l32-3b-q4_k_m.gguf, because tests/make_models_v2.sh makes it. Upload it once:
  modal volume put llama-blood-models models/l32-3b-q4_k_m.gguf /l32-3b-q4_k_m.gguf
`fetch` also makes the REFS files, about 50 GB: the same weights without quantization, for llama-server.

The base image holds the compilers, Blood, and llama.cpp, so an edit to this repo rebuilds only the last
layer. That layer compiles our binaries on a CPU builder, so the GPU function only runs them.
"""
import json
import subprocess
import time

import modal

CUDA_TAG = "12.6.3-devel-ubuntu24.04"
BLOOD = "0.0.28"
BLOOD_SHA256 = "6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b"
LLAMA_TAG = "b13707"
LLAMA_COMMIT = "6db905fd7330a1684474c418282effaf8f418a6a"
# File: SHA-256 and Hugging Face path. The same files as on the Mac (tests/fetch_models_v2.sh).
MODELS = {
    "l32-1b-q4_0.gguf": ("fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8",
                         "bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf"),
    "l32-3b-q4_0.gguf": ("4d491003bf6b470e4d04233824c5c939b76d6c81974ba17a3ff207343e1d8e85",
                         "bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf"),
    "l32-3b-q4_k_m.gguf": ("ee78d4f09292164c2422ca7a6b478df6c08fb8874bf674544074bbce05d2f9d8", ""),
    "qwen3-4b-q4_k_m.gguf": ("7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
                             "Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"),
    "l31-8b-q4_k_m.gguf": ("7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
                           "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
    "qwen3-32b-q4_k_m.gguf": ("efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689",
                              "Qwen/Qwen3-32B-GGUF/resolve/main/Qwen3-32B-Q4_K_M.gguf"),
}
M1, M3, Q4, M8 = "l32-1b-q4_0.gguf", "l32-3b-q4_k_m.gguf", "qwen3-4b-q4_k_m.gguf", "l31-8b-q4_k_m.gguf"
M32 = "qwen3-32b-q4_k_m.gguf"
# What llama-server loads in the parity checks. Its CUDA kernels round the input of every product with a
# quantized weight to 8 bits (ggml-cuda/mmvq.cu, block_q8_1), which moves log-probabilities by more than
# the tie rule allows. Stored as F32, the same weights take the exact path. The 8B needs 32 GB as F32,
# so it is F16.
REFS = {M1: "F32", M3: "F32", Q4: "F32", M8: "F16"}
TIMEOUT = 600
GPU_TIMEOUT = 1200

app = modal.App("llama-blood-cuda")
models = modal.Volume.from_name("llama-blood-models", create_if_missing=True)


def build_llama():
    # An image step of its own, because the default builder has too few cores for 3 GPU targets.
    # The builder and the GPU host can have different CPUs, so no -march=native.
    # The builder has no libcuda.so.1, so the linker must leave the driver's symbols for run time.
    subprocess.run(
        "cmake -S /llama -B /llama/build -DGGML_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES=80;89;90'"
        " -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release"
        " -DCMAKE_CUDA_FLAGS=-t3 -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined"
        " && cmake --build /llama/build -j 32 --target llama-server llama-batched-bench llama-bench llama-tokenize",
        shell=True, check=True)


base = (
    modal.Image.from_registry(
        f"nvidia/cuda:{CUDA_TAG}",
        # Modal needs Python in the image before it adds its own layers.
        setup_dockerfile_commands=[
            "RUN apt-get update && apt-get install -y --no-install-recommends git clang lld cmake curl xxd"
            " python3 python3-pip binutils ca-certificates && ln -sf /usr/bin/python3 /usr/bin/python"
        ],
    )
    .run_commands(
        "pip install --break-system-packages numpy==2.3.5 gguf==0.19.0",
        f"curl -fsSL -o /tmp/blood.tgz https://github.com/anomalyco/blood/releases/download/v{BLOOD}/blood-{BLOOD}-linux-x86_64.tar.gz"
        f" && echo '{BLOOD_SHA256}  /tmp/blood.tgz' | sha256sum -c -"
        " && mkdir -p /opt/blood && tar -xzf /tmp/blood.tgz -C /opt/blood && rm /tmp/blood.tgz"
        " && ln -s /opt/blood/blood /opt/blood/blood-dev /usr/local/bin/ && blood --version",
    )
    .run_commands(
        f"git clone --depth 1 -b {LLAMA_TAG} https://github.com/ggml-org/llama.cpp /llama"
        f" && test \"$(git -C /llama rev-parse HEAD)\" = {LLAMA_COMMIT}",
    )
    .run_function(build_llama, cpu=32, memory=65536, timeout=TIMEOUT)
)


@app.function(image=base, timeout=TIMEOUT)
def warm():
    subprocess.run(
        "blood --version; nvcc --version | tail -2; clang --version | head -1; ls /llama/build/bin | grep '^llama-'",
        shell=True, check=True)


# Only what a build and the checks need. models/, site/, and old binaries stay here.
src = base
for d in ("src", "gate0", "gate1", "server", "tests", "tools"):
    src = src.add_local_dir(d, f"/src/{d}", copy=True, ignore=["**/__pycache__", "fixtures", "**/kernels_fatbin.h", "**/kernels.fatbin", "**/kernels_spv.h"])
for f in ("package.blood", "workspace.blood", "package.lock"):
    src = src.add_local_file(f, f"/src/{f}", copy=True)
src = src.workdir("/src").run_commands("blood pkg fetch")
built = src.run_commands(
    "bash tools/build_cuda.sh",
    "blood build bcpp.main --release -o blood_cpp",
    "blood build gate0.main --release -o gate0_run",
    "blood build gate1.main --release -o gate1_run",
    "blood build llama_blood_server.main --release -o llama-blood-server",
    "which compute-sanitizer && mkdir -p bench/baseline && ln -s /llama/build/bin bench/baseline/llama-b13707",
    "clang -std=gnu23 -O2 -Wall -Wextra -Werror -Isrc tests/cuda_bridge_test.c src/cuda_bridge.c -ldl -o cuda_bridge_test",
)


def run(cmd: str, want_code: int = 0, want_text: str = "") -> None:
    """Runs CMD, prints it with its raw output, and raises when the exit code or the text is wrong."""
    print(f"\n$ {cmd}", flush=True)
    t = time.monotonic()
    p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"{p.stdout.rstrip()}\n[exit {p.returncode}, {time.monotonic() - t:.1f} s]", flush=True)
    if p.returncode != want_code or want_text not in p.stdout:
        raise RuntimeError(f"want exit {want_code} and {want_text!r}: {cmd}")


@app.function(image=src, timeout=TIMEOUT, cpu=8)
def cpu():
    """A clean build without the CUDA kernels, then with them, on a machine without a GPU."""
    run("blood check")
    run("blood build bcpp.main --release -o blood_cpp")
    run("./blood_cpp selfcheck", 1, "no NVIDIA driver found")
    run("grep -c 'built without CUDA kernels' blood_cpp", 0, "1")
    run("bash tools/build_cuda.sh")
    # The build must notice the new header, or a stale binary would have no kernels.
    run("blood build bcpp.main --release -o blood_cpp")
    run("grep -c 'built without CUDA kernels' blood_cpp", 1, "0")
    run("./blood_cpp selfcheck", 1, "no NVIDIA driver found")
    run("blood build llama_blood_server.main --release -o llama-blood-server")
    run("objdump -p blood_cpp | grep NEEDED")
    run("bash tests/check_seal.sh llama-blood-server", 0, "seal ok: 0 network symbols in blood_cpp, 6 in llama-blood-server")
    run("cp llama-blood-server /tmp/s && cp blood_cpp /tmp/c && cp /tmp/s blood_cpp && bash tests/check_seal.sh; r=$?; cp /tmp/c blood_cpp; exit $r",
        1, "network symbols in the CLI")
    print("\nmodal cpu: PASS")


@app.function(image=src, timeout=TIMEOUT, cpu=8)
def kernel_info(pattern: str = "mul_mm.*q4_K|attn_.*r4_d128|attn_.*r8_d128"):
    """Registers, spills, and shared memory of the kernels whose name matches, for the L4. No GPU."""
    run("cd src/kernels/cuda && for f in *.cu; do echo \"#include \\\"$f\\\"\"; done > /tmp/k.cu && "
        "nvcc -O3 -std=c++17 -Werror all-warnings -I. -gencode arch=compute_89,code=sm_89 -cubin -o /tmp/k.cubin /tmp/k.cu "
        f"&& cuobjdump -res-usage /tmp/k.cubin 2>&1 | paste - - | grep -E '{pattern}' | sed -E 's/ +/ /g'")


def ref_path(name: str) -> str:
    return f"/models/ref-{REFS[name].lower()}-{name}"


@app.function(image=base, timeout=GPU_TIMEOUT, volumes={"/models": models})
def fetch_one(name: str):
    sha, path = MODELS[name]
    f = f"/models/{name}"
    if path:
        run(f"[ -f {f} ] || (curl -fsSL --retry 5 -o {f}.part https://huggingface.co/{path} && mv {f}.part {f})")
    run(f"echo '{sha}  {f}' | sha256sum -c -")
    models.commit()


# llama-quantize links the NVIDIA driver library, which a machine without a GPU lacks. The SDK's stub will do.
quantize = base.run_commands(
    "cmake --build /llama/build -j 8 --target llama-quantize",
    "mkdir /stub && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /stub/libcuda.so.1",
).env({"LD_LIBRARY_PATH": "/stub"})


@app.function(image=quantize, timeout=GPU_TIMEOUT, cpu=8, memory=16384, volumes={"/models": models})
def make_ref(name: str):
    out = ref_path(name)
    run(f"[ -f {out} ] || (/llama/build/bin/llama-quantize --allow-requantize /models/{name} {out}.part {REFS[name]} 8 >/tmp/q.log 2>&1"
        f" && mv {out}.part {out}) || (tail -5 /tmp/q.log; exit 1); ls -la {out}")
    models.commit()


@app.local_entrypoint()
def fetch():
    list(fetch_one.map(MODELS))
    list(make_ref.map(REFS))


def local(name: str) -> str:
    """Copies a model from the Volume to local disk, because every check opens it many times."""
    run(f"mkdir -p /tmp/m && cp /models/{name} /tmp/m/{name}")
    return f"/tmp/m/{name}"


def kernels():
    m1 = local(M1)
    run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")
    run("./blood_cpp selfcheck", 0, "shaders ok")
    run("./cuda_bridge_test", 0, "cuda_bridge_test: PASS")
    run(f"./blood_cpp info {m1} | diff - tests/expected/info_1b.txt")
    run("python3 tests/kernel_cases_cuda.py", 0, "9/9 cases")
    run("python3 tests/kernel_cases_attn.py", 0, "144/144 cases")


def frozen(cmd: str, want: str):
    """A frozen Mac check, unchanged, on the two Q4_0 files."""
    run(f"python3 tests/{cmd.format(m1=local(M1), m3=local('l32-3b-q4_0.gguf'))}", 0, want)


def check(script: str, name: str, *args: str, ref: bool = True):
    """One parity script. llama-server loads the unquantized weights, unless ref is False."""
    env = f"PARITY_REFERENCE={ref_path(name)} " if ref else ""
    run(f"{env}python3 tests/{script}.py {' '.join([local(name), *args])}", 0, "PASS")


BOS = ("--bos", "128000")


def server():
    m = local(M1)
    body = json.dumps({"model": "l32-1b-q4_0", "messages": [{"role": "user", "content": "Name three rivers."}],
                       "max_tokens": 32, "temperature": 0})
    run(f"./llama-blood-server {m} --port 8099 2>/tmp/s.log & p=$!; "
        "for i in $(seq 100); do curl -fsS http://127.0.0.1:8099/health 2>/dev/null && break; sleep 0.2; done; "
        f"curl -fsS http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{body}'; r=$?; "
        "kill $p; cat /tmp/s.log; exit $r", 0, '"finish_reason"')


def speed():
    """Decode speed after a shared prefix of 3,072 tokens. Printed, not gated."""
    for name in ("l32-3b-q4_k_m.gguf", "l31-8b-q4_k_m.gguf"):
        m = local(name)
        for n in (1, 8, 16):
            with open("/tmp/sufs.json", "w") as f:
                json.dump([f" Agent {a}: write a short report.\nAnswer:" for a in range(n)], f)
            for _ in range(2):  # the first run also fills the page cache
                p = subprocess.run(["./blood_cpp", "agents", m, "--prefix", "tests/prompts/shared_3072.txt", "--suffixes",
                                    "/tmp/sufs.json", "-n", "128", "--ignore-eos", "--json"], capture_output=True, text=True, check=True)
            o = json.loads(p.stdout.strip().splitlines()[-1])
            print(f"speed {name} agents={n:2} step_ms={o['step_ms']:.2f} tok/s={n * 1000 / o['step_ms']:.1f}"
                  f" prefill_ms={o['prefill_ms']:.0f} prefix={o['prefix_len']}", flush=True)


STAGES = {
    "kernels": kernels,
    "kernels-v2": lambda: run("python3 tests/kernel_cases_v2.py", 0, "269/269 cases"),
    "logits": lambda: frozen("check_logits.py {m1} {m3}", "check_logits: PASS"),
    "greedy-1b": lambda: frozen("check_greedy.py {m1} tests/expected/greedy_1b.json", "PASS"),
    "greedy-3b": lambda: frozen("check_greedy.py {m3} tests/expected/greedy_3b.json", "PASS"),
    "agents-frozen": lambda: frozen("check_agents.py {m3} tests/expected/agents_3b.json", "PASS"),
    "memcheck-cases": lambda: run("python3 tests/check_memcheck.py cases", 0, "check_memcheck: PASS"),
    "memcheck-agents": lambda: run(f"python3 tests/check_memcheck.py agents {local(M1)}", 0, "check_memcheck: PASS"),
    "parity-1b": lambda: check("check_parity_v2", M1, *BOS),
    "parity-3b": lambda: check("check_parity_v2", M3, *BOS),
    "parity-qwen3-4b": lambda: check("check_parity_v2", Q4),
    "parity-8b": lambda: check("check_parity_v2", M8, *BOS),
    "agents-3b": lambda: check("check_agents_v2", M3),
    "agents-qwen3-4b": lambda: check("check_agents_v2", Q4),
    # Ties are judged by llama-server on the same quantized file: the weights as F16 would take 65 GB.
    "agents-qwen3-32b": lambda: check("check_agents_v2", M32, ref=False),
    "cross-1b": lambda: check("check_cross_backend", M1, "tests/expected/mac_greedy_1b_q4_0.json"),
    "cross-8b": lambda: check("check_cross_backend", M8, "tests/expected/mac_greedy_8b_q4_k_m.json"),
    "server": server,
    "speed": speed,
}
# Against llama-server on the quantized files. These fail, for the reason given at REFS, so they are not
# part of the default run.
# kernels-frozen fails too. It allows an absolute error of 1e-3, which the tensor core products miss by up to
# 8e-3 on real weights in its 50 mul_mm_pre cases, because they round weights and X to halves. The other 86
# cases pass. kernels-v2 checks the same kernels with a relative limit of 1e-3, and the parity stages check
# the tokens.
RAW = {"kernels-frozen": lambda: frozen("kernel_cases.py {m1} {m3}", " 0 failed")} | {f"raw-{n}": (lambda m=m, b=b: check("check_parity_v2", m, *b, ref=False))
       for n, m, b in (("1b", M1, BOS), ("3b", M3, BOS), ("qwen3-4b", Q4, ()), ("8b", M8, BOS))}


@app.function(image=built, timeout=900, gpu="L4", cpu=4, memory=24576, volumes={"/models": models}, scaledown_window=2, max_containers=1)
def l4(stage: str) -> float:
    t = time.monotonic()
    (STAGES | RAW)[stage]()
    spent = time.monotonic() - t
    print(f"\nmodal l4 {stage}: PASS in {spent:.1f} s")
    return spent


@app.local_entrypoint()
def gpu(stages: str = ",".join(STAGES)):
    names = stages.split(",")
    # Run sequentially on 1 GPU container so we never fan out across multiple GPUs.
    results = []
    for name in names:
        try:
            r = l4.remote(name)
        except Exception as e:
            r = e
        results.append(r)
        print(f"{name}: {f'PASS in {r:.0f} s' if isinstance(r, float) else f'FAIL: {r!r}'}")
    if not all(isinstance(r, float) for r in results):
        raise SystemExit(1)
    print(f"modal gpu: PASS, {sum(results):.0f} s of L4 time")

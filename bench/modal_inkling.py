"""Inkling 2 Mini on a rented RTX PRO 6000. Run from the repo root:

  modal run bench/modal_inkling.py::warm        build the images, no GPU
  modal run bench/modal_inkling.py::fetch       the GGUF for the llama-server baseline, no GPU
  modal run bench/modal_inkling.py::inventory   sizes and hashes of the cached model files, no GPU
  modal run bench/modal_inkling.py::build       our binary with the Inkling kernels, the seal check, and the job lists, no GPU.
                                                With --times, the binary for the stage times, whose kernels record when they run
  modal run bench/modal_inkling.py::sh --cmd CMD  any command on the source tree, no GPU
  modal run bench/modal_inkling.py::reference --stages probe,oracle,baseline     the vLLM image, on the GPU
  modal run bench/modal_inkling.py::ours --stages smoke,parity,speed,shared,replay,text,llama,vram     our build and llama.cpp, on the GPU
                                                Also matrix, crowd32, and crowd64 (speculation, 1 to 64 agents), agents:MODE, agents32:MODE, and agents64:MODE (over HTTP),
                                                replies:MODE, rest:MODE (the other 64 problems of HumanEval), and niah:MODE (quality), with a MODE of SPEC
  modal run bench/modal_inkling.py::questions --cmd prompts   the prompts of the quality checks, or --cmd rest. --cmd ze:vllm_plain scores replies, --cmd rest:ze:vllm_plain those of rest. No GPU
  modal run bench/modal_inkling.py::build_h100                                   the same for the H100, no GPU. ours, reference, and check take --h100
  modal run bench/modal_inkling.py::memcheck                                     compute-sanitizer, on an H100. --checks memcheck,racecheck:racecheck
                                                picks some of CHECKS, and --cover "" skips the list of kernels that the jobs reach
  modal run bench/modal_inkling.py::check --modes trace,teacher,greedy,shared    compares the results with the reference, no GPU

GPU rules: one container, one job at a time, a timeout of 10 minutes, and every compile on a CPU. Each GPU
job prints its seconds. Add them to GPU_BUDGET_LOG.md.
"""
import json
import re
import subprocess
import sys
import time

import modal

CUDA_TAG = "12.9.1-devel-ubuntu24.04"
BLOOD = "0.0.28"
BLOOD_SHA256 = "6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b"
LLAMA_TAG = "b13707"
LLAMA_COMMIT = "6db905fd7330a1684474c418282effaf8f418a6a"
# The nightly image just before vLLM commit 99bbe6c20f, the reference that notes/architecture.md reads.
# None of the 18 commits between them touches vllm/models/inkling2.
VERIFY_COMMIT = "94fd95b6812bf679ceef2678fb63895b7d6784dd"
VLLM_IMAGE = "vllm/vllm-openai:nightly-20a55dfe0f4bf30a7a519990d9515922264f5772@sha256:85c83fc9cd95fbf87be576d9a1871fed9446eaeb749330a839076acd8cb4ea0e"
GGUF = "Inkling-2-Mini-UD-Q4_K_XL.gguf"
GGUF_URL = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file"
GPU = "RTX-PRO-6000"
USD_PER_S = 0.00103
H100_USD_PER_S = 0.00129
MODEL = "/vol/models/Inkling-2-Mini"
DRAFTER = "/vol/models/Inkling-2-Mini-DFlash2"
WITH_DRAFTER = ("matrix", "sweep", "crowd32", "crowd64", "rollback", "taps", "draft", "spec", "spec_drawn", "headline", "headline_times")
QUALITY = {"replies": "prompts", "rest": "rest"}  # stage: file of its prompts in /results/quality
LIMIT = {"matrix": 300, "crowd32": 150, "crowd64": 200, "rollback": 90, "spec": 150, "spec_drawn": 120, "headline": 150, "headline_times": 60, "times": 100, "smoke": 75, "parity": 150, "speed": 180, "shared": 120}  # seconds per stage
HTTP = "mkdir -p /tmp/http && cp /results/bin/*.py /tmp/http/ && timeout {} python3 /tmp/http/ink_http.py {} {}/{}.json m {}"
SPEC = {"plain": "", "ze": "--spec dflash2", "mze": "--spec dflash2 --ze-mode mze", "sb": "--spec dflash2 --ze-mode sb", "sb60": "--spec dflash2 --ze-mode sb:0.6"}
# vLLM with room for 16 agents on a prompt of 32K: alone, with the drafter of the checkpoint as in the recipe of vLLM, with fewer
# guesses for many requests, and with our drafter, of which it accepts no guess. Double braces, because the client fills in {port}.
VLLM = (f"vllm serve {MODEL} --port {{port}} --served-model-name m --reasoning-parser inkling --max-model-len 40960 --max-num-seqs 16 --max-num-batched-tokens 40960"
        " --gpu-memory-utilization 0.85 --limit-mm-per-prompt.image 0 --seed 0")
DSPARK = '{{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"'
VLLM_SPEC = {"plain": "", "dspark": f" --speculative-config '{DSPARK}}}}}'", "dspark3": f" --speculative-config '{DSPARK},\"num_speculative_tokens_per_batch_size\":[[1,2,7],[3,32,3]]}}}}'",
             "dflash2": f" --speculative-config.method dflash --speculative-config.model {DRAFTER} --speculative-config.num_speculative_tokens 7"}
# llama.cpp on the same card: one stream and 4, 8, and 16 streams that share a prefix.
LLAMA_BENCH = (f"cp /results/gguf/{GGUF} /tmp/m.gguf && nvidia-smi --query-gpu=memory.used --format=csv,noheader"
               " && /llama/build/bin/llama-batched-bench -m /tmp/m.gguf -ngl 99 -fa on -c 40960 -b 2048 -ub 2048 -npp 4096 -ntg 128 -npl 1,1,4,8,16 -pps -kvu --output-format jsonl | tee /results/ours/llama_4k.jsonl"
               " && /llama/build/bin/llama-batched-bench -m /tmp/m.gguf -ngl 99 -fa on -c 40960 -b 2048 -ub 2048 -npp 32768 -ntg 128 -npl 1,1,4,8,16 -pps -kvu --output-format jsonl | tee /results/ours/llama_32k.jsonl")

app = modal.App("llama-blood-inkling")
weights = modal.Volume.from_name("seppia-ze-vol").read_only()
results = modal.Volume.from_name("inkling-bench-results", create_if_missing=True)
VOLUMES = {"/vol": weights, "/results": results}


def build_llama():
    subprocess.run(
        "cmake -S /llama -B /llama/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_NATIVE=OFF"
        " -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined"
        " && cmake --build /llama/build -j 32 --target llama-server llama-batched-bench llama-bench",
        shell=True, check=True)


def build_llama_h100():
    subprocess.run(
        "cmake -S /llama -B /llama/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DGGML_NATIVE=OFF"
        " -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined"
        " && cmake --build /llama/build -j 32 --target llama-batched-bench",
        shell=True, check=True)


base = (
    modal.Image.from_registry(
        f"nvidia/cuda:{CUDA_TAG}",
        setup_dockerfile_commands=[
            "RUN apt-get update && apt-get install -y --no-install-recommends git clang lld cmake curl xxd"
            " python3 python3-pip binutils ca-certificates && ln -sf /usr/bin/python3 /usr/bin/python"
        ],
    )
    .run_commands(
        "pip install --break-system-packages numpy==2.3.5 safetensors==0.6.2",
        f"curl -fsSL -o /tmp/blood.tgz https://github.com/anomalyco/blood/releases/download/v{BLOOD}/blood-{BLOOD}-linux-x86_64.tar.gz"
        f" && echo '{BLOOD_SHA256}  /tmp/blood.tgz' | sha256sum -c -"
        " && mkdir -p /opt/blood && tar -xzf /tmp/blood.tgz -C /opt/blood && rm /tmp/blood.tgz"
        " && ln -s /opt/blood/blood /opt/blood/blood-dev /usr/local/bin/ && blood --version",
    )
)
llama_source = base.run_commands(
    f"git clone --depth 1 -b {LLAMA_TAG} https://github.com/ggml-org/llama.cpp /llama"
    f" && test \"$(git -C /llama rev-parse HEAD)\" = {LLAMA_COMMIT}",
)
llama_h100 = llama_source.run_function(build_llama_h100, cpu=32, memory=65536, timeout=1800)
llama = llama_source.run_function(build_llama, cpu=32, memory=65536, timeout=1800).run_commands(
    f"git clone https://github.com/thinking-machines-lab/inkling-verify /verify && git -C /verify checkout -q {VERIFY_COMMIT}"
    " && apt-get install -y --no-install-recommends python3-venv && python3 -m venv /verify/venv && /verify/venv/bin/pip install -q -r /verify/requirements.txt",
)

# The source tree as a mount, so an edit does not rebuild an image.
dev = base
for d in ("src", "gate0", "gate1", "server", "tests", "tools", "bench"):
    dev = dev.add_local_dir(d, f"/src/{d}", ignore=["**/__pycache__", "fixtures", "**/kernels_fatbin.h", "**/kernels.fatbin", "**/kernels_spv.h"])
for f in ("package.blood", "workspace.blood", "package.lock"):
    dev = dev.add_local_file(f, f"/src/{f}")

vllm = (
    modal.Image.from_registry(VLLM_IMAGE, setup_dockerfile_commands=["RUN ln -sf $(command -v python3) /usr/local/bin/python && python --version"])
    .entrypoint([])
    .env({"VLLM_CACHE_ROOT": "/results/cache/vllm", "TRITON_CACHE_DIR": "/results/cache/triton", "HF_HUB_OFFLINE": "1",
          "TRITON_HOME": "/results/cache", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"})
    .add_local_file("tests/ink_oracle.py", "/ink/ink_oracle.py", copy=True)
)


def run(cmd: str, want_code: int = 0, want_text: str = "") -> str:
    """Runs CMD, shows its output as it comes, and raises when the exit code or the text is wrong."""
    print(f"\n$ {cmd}", flush=True)
    t = time.monotonic()
    p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    code = p.wait()
    print(f"[exit {code}, {time.monotonic() - t:.1f} s]", flush=True)
    text = "".join(lines)
    if code != want_code or want_text not in text:
        raise RuntimeError(f"want exit {want_code} and {want_text!r}: {cmd}")
    return text


@app.function(image=llama, timeout=600)
def warm_llama():
    run("/llama/build/bin/llama-batched-bench --help | head -3; compute-sanitizer --version")


@app.function(image=llama_h100, timeout=600)
def warm_llama_h100():
    run("/llama/build/bin/llama-batched-bench --help | head -3")


@app.function(image=vllm, timeout=600, cpu=4, volumes=VOLUMES)
def warm_vllm():
    run(f"cd /tmp && CUDA_VISIBLE_DEVICES= python /ink/ink_oracle.py dry {MODEL} /results/cases.json /tmp/dry 2>&1", 0, "dry: PASS")


@app.function(image=dev, timeout=600, cpu=8, volumes=VOLUMES)
def build_probe():
    run("cd /src && mkdir -p /results/bin && nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -Isrc/kernels/cuda/inkling"
        " tests/ink_probe.cu -o /results/bin/ink_probe && ls -la /results/bin")
    results.commit()


@app.function(image=dev, timeout=600, cpu=8, volumes=VOLUMES)
def build_l2():
    run("cd /src && nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a tests/ink_probe_l2.cu -o /results/bin/ink_probe_l2")
    results.commit()


@app.function(image=dev, gpu=GPU, cpu=4, memory=16384, timeout=120, max_containers=1, scaledown_window=2, volumes=VOLUMES)
def l2():
    """How well the L2 cache can hold weights that a kernel fetches ahead."""
    t = time.monotonic()
    run("cp /results/bin/ink_probe_l2 /tmp/p && chmod +x /tmp/p && timeout 60 /tmp/p | tee /results/probe_l2.json")
    results.commit()
    print(f"GPU seconds: {time.monotonic() - t:.0f}", flush=True)


@app.function(image=dev, timeout=600, cpu=8, volumes=VOLUMES)
def kernels(sass: str = "", times: bool = False, arch: str = "120a"):
    """Compiles the Inkling kernels and prints the registers, shared memory, and spills of each, or the machine code of one."""
    run(f"cd /src/src/kernels/cuda && mkdir -p /results/bin && for f in attn dense moe state load draft; do (nvcc -O3 -std=c++17 -Werror all-warnings -I. -gencode arch=compute_{arch},code=sm_{arch}"
        f" {'-DIK_TIMES' if times else ''}"
        " -cubin -Xptxas -v -o /tmp/$f.cubin inkling/$f.cu > /tmp/$f.log 2>&1; echo $? > /tmp/$f.exit) & done; wait; cat /tmp/*.log | grep -E 'error|warning|Compiling|Used|spill'; cat /tmp/*.exit | sort -u | grep -qx 0 && [ $(sort -u /tmp/*.exit | wc -l) = 1 ]")
    # Each quarter of an SM has 512 registers per lane of a warp, and a warp gets them in groups of 8.
    blocks = dict(re.findall(r'\{"(ik_\w+)", (\d+)\}', open("/src/src/cuda_bridge.c").read()))
    log = subprocess.run("cat /tmp/*.log", shell=True, capture_output=True, text=True).stdout
    for name, regs in re.findall(r"entry function '(ik_\w+)'.*?Used (\d+) registers", log, re.S):
        if int(blocks[name]) > 4 * 32 * (512 // ((int(regs) + 7) // 8 * 8)):
            raise RuntimeError(f"{name}: {regs} registers for {blocks[name]} threads do not fit in an SM")
    # ptxas 12.9 can drop the upper half of a constant above 4 GiB that it adds to an address (github.com/NVIDIA/nccl/issues/2445).
    code = subprocess.run("for f in /tmp/*.cubin; do cuobjdump -sass $f; done", shell=True, capture_output=True, text=True).stdout
    bad = [f.split()[0] for f in code.split("Function : ")[1:] if re.search(r"IADD3 R\d+, PT, PT, R\d+(\.reuse)?, -0x80000000, RZ", f)]
    if (bad and arch == "120a") or "Function : ik_d_keep" not in code:
        raise RuntimeError(f"addresses without their upper half: {bad}")
    if sass:
        run(f"for f in /tmp/*.cubin; do cuobjdump -sass -fun {sass} $f 2>/dev/null; done | grep -E '^ +/\\*[0-9a-f]+\\*/' | sed -E 's/^ +//; s,/\\* 0x.*,,'")


@app.function(image=dev, timeout=600, cpu=16, volumes=VOLUMES)
def sh(cmd: str):
    run(f"cd /src && {cmd}")


@app.function(image=dev, timeout=900, cpu=16, memory=32768, volumes=VOLUMES)
def build(times: bool = False):
    run(f"cd /src && blood pkg fetch && BC_INK=1 BC_INK_TIMES={'1' if times else ''} BC_ARCHS=120a bash tools/build_cuda.sh && blood build bcpp.main --release -o blood_cpp"
        f" && blood build llama_blood_server.main --release -o llama-blood-server && ./blood_cpp --version && mkdir -p /results/bin /results/jobs && cp blood_cpp /results/bin/blood_cpp{'_times' if times else ''} && bash tests/check_seal.sh", 0, "seal ok")
    if not times:
        run("cp /src/llama-blood-server /src/bench/ink_http.py /src/bench/http_bench.py /results/bin/")
    run("python3 -I /src/tests/ink_check.py jobs /results/cases.json /results/jobs && sha256sum /results/bin/blood_cpp*")
    results.commit()


@app.function(image=dev, timeout=600, cpu=8, volumes=VOLUMES)
def prompt():
    """The shared prompt of the benchmark with coding agents: source files of this repository, cut after a line near 32,700 tokens."""
    files = sorted(subprocess.run("ls /src/src/*.blood /src/server/*.blood | grep -v -e _tests -e unicode", shell=True, capture_output=True, text=True).stdout.split())
    text = "You are a coding agent. You work in the repository below, and answer the question of the user about it.\n\n"
    text += "\n".join(f"=== {f[5:]} ===\n{open(f, encoding='utf-8').read()}" for f in files)
    lines, low, high = text.splitlines(keepends=True), 0, len(text.splitlines())
    subprocess.run("mkdir -p /results/headline && cp /results/bin/blood_cpp /tmp/ && chmod +x /tmp/blood_cpp", shell=True, check=True)

    def tokens(n: int) -> int:
        open("/tmp/t.txt", "w", encoding="utf-8").write("".join(lines[:n]))
        out = subprocess.run(["/tmp/blood_cpp", "tokenize", MODEL, "/tmp/t.txt", "--inkling"], capture_output=True, text=True, check=True).stdout
        return out.count(",") + 1
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if tokens(mid) <= 32700 else (low, mid)
    print(tokens(low), "tokens,", low, "lines")
    run("cp /tmp/t.txt /results/headline/repo_32k.txt && sha256sum /results/headline/repo_32k.txt")
    # The prompts of the 16 agents as token IDs, for jobs without a server.
    sys.path.insert(0, "/src/bench")
    from ink_http import QUESTIONS
    message = lambda role, content: {"role": role, "content": content, "thinking": "", "name": "", "calls": []}
    chats = [{"messages": [message("system", "".join(lines[:low])), message("user", q)], "tools": "", "effort": ""} for q in QUESTIONS]
    json.dump(chats, open("/tmp/chats.json", "w"))
    run(f"/tmp/blood_cpp tokenize {MODEL} /tmp/chats.json --inkling --chats | sed -e '1s/^/[/' -e '$!s/$/,/' -e '$s/$/]/' > /results/headline/ids.json"
        " && python3 -c 'import json; x = json.load(open(\"/results/headline/ids.json\")); print([len(y) for y in x])'")
    results.commit()


@app.function(image=llama, timeout=900, cpu=8, volumes=VOLUMES)
def quality(cmd: str, script: str):
    """prompts, rest: the prompts of the quality checks. NAME:..., rest:NAME:...: the scores of the replies."""
    open("/tmp/ink_quality.py", "w").write(script)
    if cmd == "prompts":
        run("mkdir -p /results/quality && python3 -I /tmp/ink_quality.py prompts /results/quality/prompts.json", 0, "prompts: PASS")
        run(f"cd /verify && venv/bin/python -m inkling_verify.benchmarks.niah prepare --data-dir /results/quality/niah_data --tokenizer {MODEL} --context-lengths 4096 32768 65536 131072 --depths 0 25 50 75 100 --samples-per-cell 3")
    elif cmd == "rest":
        run("python3 -I /tmp/ink_quality.py rest /results/quality/rest.json", 0, "rest: PASS")
    else:
        kind, names = ("rest", cmd[5:]) if cmd.startswith("rest:") else ("replies", cmd)
        files = " ".join(f"/results/ours/{kind}_{x}.json" for x in names.split(":"))
        run(f"cp /results/bin/blood_cpp /tmp/ && chmod +x /tmp/blood_cpp && python3 -I /tmp/ink_quality.py score /results/quality/{QUALITY[kind]}.json /tmp/blood_cpp {MODEL} {files}")
    results.commit()


@app.local_entrypoint()
def questions(cmd: str = "prompts"):
    quality.remote(cmd, open("tests/ink_quality.py").read())


@app.function(image=base, timeout=900, cpu=16, memory=32768, volumes=VOLUMES)
def compare(script: str, modes: list[str], out: str):
    open("/tmp/ink_check.py", "w").write(script)
    for m in modes:
        if m.startswith("times:"):
            run(f"python3 -I /tmp/ink_check.py times {out} {m[6:].replace(':', ' ')}")
            continue
        args = {"trace": f"/results/oracle {out}", "teacher": f"/results/oracle {out} {MODEL} /results/cases.json", "greedy": f"/results/oracle {out}",
                "sublayers": f"/results/oracle {out} sublayers", "rest": f"/results/oracle {out} rest", "inject": "/results/oracle /results/inject",
                "spec": f"{out} /results/jobs", "spec_drawn": f"{out} /results/jobs spec_drawn", "crowd32": f"{out} crowd32", "crowd64": f"{out} crowd64"}
        what = {"sublayers": "trace", "rest": "trace", "spec_drawn": "spec", "crowd32": "matrix", "crowd64": "matrix"}.get(m, m)
        run(f"python3 -I /tmp/ink_check.py {what} {args.get(m, out)}")
    results.commit()


@app.local_entrypoint()
def check(modes: str = "trace,teacher,greedy", h100: bool = False):
    script = open("tests/ink_check.py").read()
    list(compare.starmap([(script, [m], "/results/ours" + "_h100" * h100) for m in modes.split(",")]))


@app.local_entrypoint()
def warm():
    calls = [f.spawn() for f in (warm_llama, warm_vllm, build_probe)]
    for c in calls:
        c.get()


@app.function(image=base, timeout=1800, volumes=VOLUMES)
def fetch():
    run(f"mkdir -p /results/gguf && cd /results/gguf && ([ -f {GGUF} ] || (curl -fsSL --retry 5 -o {GGUF}.part '{GGUF_URL}' && mv {GGUF}.part {GGUF}))"
        f" && ls -la {GGUF} && sha256sum {GGUF}")
    results.commit()


@app.function(image=base, timeout=1800, cpu=8, volumes=VOLUMES)
def inventory():
    run(f"cd {MODEL} && ls -la . tiktoken && find . -maxdepth 2 -type f -size +0 -not -path './.cache/*' -print0 | xargs -0 -P 8 -n 1 sha256sum | sort -k 2"
        " | tee /results/model_sha256.txt")
    results.commit()


def reference_work(stages: list[str], tag: str, usd_per_s: float) -> float:
    out = f"/results/ours{tag}"
    t = time.monotonic()
    run("nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max --format=csv")
    try:
        for s in stages:
            kind, _, name = s.partition(":")
            if kind == "agents":
                run(HTTP.format(420, "agents", out, f"agents_vllm_{name}", f"/results/headline/repo_32k.txt 16 {'0' if name == 'plain' else '0,1'} 3 0 {VLLM}{VLLM_SPEC[name]}"))
            elif kind in QUALITY:
                run(HTTP.format(600, "replies", out, f"{kind}_vllm_{name}", f"/results/quality/{QUALITY[kind]}.json 16 {VLLM}{VLLM_SPEC[name]}"), 0, "replies: PASS")
            elif s == "probe":
                run("cp /results/bin/ink_probe /tmp/p && chmod +x /tmp/p && /tmp/p | tee /results/probe.json")
            else:
                run(f"cd /tmp && python /ink/ink_oracle.py {s} {MODEL} /results/cases.json /results/oracle 2>&1 | grep --line-buffered -v '^$'; exit ${{PIPESTATUS[0]}}", 0, f"{s}: PASS")
    finally:
        spent = time.monotonic() - t
        print(f"GPU seconds: {spent:.0f}, about ${spent * usd_per_s:.2f}", flush=True)
        results.commit()
    return spent


@app.function(image=vllm, gpu=GPU, cpu=8, memory=65536, timeout=900, max_containers=1, scaledown_window=2, volumes=VOLUMES)
def reference_gpu(stages: list[str]) -> float:
    return reference_work(stages, "", USD_PER_S)


@app.function(image=vllm, gpu="H100", cpu=8, memory=65536, timeout=900, max_containers=1, scaledown_window=2, volumes=VOLUMES)
def reference_h100(stages: list[str]) -> float:
    return reference_work(stages, "_h100", H100_USD_PER_S)


@app.local_entrypoint()
def reference(stages: str = "probe,oracle", h100: bool = False):
    print(f"reference: PASS, {(reference_h100 if h100 else reference_gpu).remote(stages.split(',')):.0f} s")


def work(stages: list[str], tag: str, usd_per_s: float) -> float:
    """The stages on the GPU of the caller. The binaries and the folder of the results have the tag of the card."""
    out = f"/results/ours{tag}"
    t = time.monotonic()
    try:
        run(f"for x in blood_cpp blood_cpp_times llama-blood-server; do cp /results/bin/${{x}}{tag} /tmp/$x; done; chmod +x /tmp/*blood*; mkdir -p {out} && sha256sum /tmp/*blood* && nvidia-smi --query-gpu=name,driver_version,memory.used,clocks.sm --format=csv,noheader")
        for s in stages:
            kind, _, name = s.partition(":")
            server = f"/tmp/llama-blood-server {MODEL} --port {{port}} --kv-cache-dir /tmp/kv {SPEC.get(name, '')}"
            check = (" --check" if s == "parity" else "") + (f" --drafter {DRAFTER}" if s in WITH_DRAFTER else "")
            if s == "text":
                run(f"timeout 60 /tmp/blood_cpp info {MODEL} --inkling && timeout 60 /tmp/blood_cpp generate {MODEL} --inkling --chat --effort low --prompt 'What is the capital of France? Answer in one sentence.' -n 120", 0, "Paris")
                run("printf 'Paris is the capital of France. Tokyo is the capital of Japan. Lima is the capital of Peru.\\nThe capital of' > /tmp/p.txt"
                    " && echo '[\" Japan is\", \" Peru is\", \" France is\"]' > /tmp/s.json"
                    f" && timeout 60 /tmp/blood_cpp agents {MODEL} --inkling --prefix /tmp/p.txt --suffixes /tmp/s.json -n 8", 0, "Tokyo")
                # Speculation must not change the tokens, whether greedy or drawn. The second run of each pair reads the prefix from a file.
                head = f"timeout 60 /tmp/blood_cpp agents {MODEL} --inkling --prefix /tmp/p.txt --suffixes /tmp/s.json -n 64 --json --kv-cache-dir /tmp/kv"
                tokens = "python3 -c 'import json,sys; x = json.load(sys.stdin); print({k: v for k, v in x.items() if k != \"tokens\"}, file=sys.stderr); print(x[\"tokens\"])'"
                for how in ("", " --temp 0.8 --top-k 40 --top-p 0.95 --seed 7"):
                    for i, spec in enumerate(("", " --spec dflash2", " --spec dflash2")):
                        run(f"set -o pipefail; {head}{how}{spec} | {tokens} > /tmp/t{i}")
                    run("wc -c /tmp/t0 && cmp /tmp/t0 /tmp/t1 && cmp /tmp/t0 /tmp/t2")
            elif s == "vram":
                # What the driver reports at the most, with 16 streams after 32K tokens.
                peak = "(while sleep 0.2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > /tmp/mib) & w=$!; {}; r=$?; kill $w; echo peak $(sort -n /tmp/mib | tail -1) MiB; exit $r"
                run(peak.format(f"timeout 60 /tmp/blood_cpp jobs {MODEL} /results/jobs/vram.json /tmp --inkling | cut -c 1-300"), 0, "MiB")
                run(f"cp /results/gguf/{GGUF} /tmp/m.gguf")
                run(peak.format("timeout 90 /llama/build/bin/llama-batched-bench -m /tmp/m.gguf -ngl 99 -fa on -c 40960 -b 2048 -ub 2048 -npp 32768 -ntg 32 -npl 16 -pps -kvu --output-format jsonl"), 0, "MiB")
            elif s == "snap":
                # Three processes: one saves a prefix, one loads it, and one finds that the files were damaged.
                jobs = "set -o pipefail; timeout 60 /tmp/blood_cpp jobs {} /results/jobs/{}.json /tmp --inkling --drafter " + DRAFTER + f" 2>&1 | tee {out}/{{}}.jsonl"
                run("rm -rf /tmp/snaps; " + jobs.format(MODEL, "snap", "snap"), 0, '"saved":true')
                run("ls -la /tmp/snaps; for f in /tmp/snaps/*.ink; do dd if=$f of=/dev/null bs=64M iflag=direct 2>&1 | tail -1; done; df -h /tmp | tail -1")
                run(jobs.format(MODEL, "snap_warm", "snap_warm"), 0, '"restored":32768')
                run("python3 -c 'import glob\nfor p in glob.glob(\"/tmp/snaps/*.ink\"):\n  f = open(p, \"r+b\"); f.seek(500_000_001); x = f.read(1)[0]; f.seek(500_000_001); f.write(bytes([x ^ 4]))'")
                run(jobs.format(MODEL, "snap_damaged", "snap_damaged"), 0, "wrong digest")
            elif s == "server":
                run(f"mkdir -p /tmp/http && cp /results/bin/*.py /tmp/http/ && timeout 150 python3 /tmp/http/ink_http.py check /tmp/llama-blood-server {MODEL} {out}/server.json", 0, "server: PASS")
            elif kind in ("agents", "agents32", "agents64"):
                # 16 coding agents on one repository with 512 new tokens each: cold, 3 times warm for each temperature, and after a restart.
                # At temperature 0, the other modes are ze.
                run("rm -rf /tmp/kv && " + HTTP.format(200, "agents", out, f"{kind}_{name}", f"/results/headline/repo_32k.txt {kind[6:] or 16} {'0,1' if name in ('plain', 'ze') else 1} 3 1 {server} --ctx 40000 --tail 2048 --agents {kind[6:] or 16}"))
            elif kind in QUALITY:
                run("rm -rf /tmp/kv && " + HTTP.format(400, "replies", out, f"{kind}_{name}", f"/results/quality/{QUALITY[kind]}.json 16 {server} --ctx 8192 --tail 8192"), 0, "replies: PASS")
            elif kind == "niah":
                # The retrieval test of inkling-verify: 15 prompts each of 4K, 32K, 64K, and 128K tokens. The model thinks at effort none
                # too, so a reply needs more than 128 tokens. The default limit of the test is 4,096. Then the speed of one stream.
                data, dest = "/results/quality/niah_data", f"/results/quality/niah_{name}_1024"
                run(f"rm -rf {dest}; cp /results/bin/*.py /tmp/; (/tmp/llama-blood-server {MODEL} --port 8099 --ctx 135168 --tail 4096 {SPEC[name]} > /tmp/niah.log 2>&1 &)"
                    "; (while sleep 0.2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > /tmp/mib) & w=$!"
                    "; timeout 90 bash -c 'until curl -fs http://127.0.0.1:8099/health > /dev/null; do sleep 0.2; done' || { cat /tmp/niah.log; kill $w; exit 1; }; cd /verify"
                    " && OPENAI_API_KEY=local timeout 500 venv/bin/python -m inkling_verify.benchmarks.niah run --data-dir " + data + " --api openai-completions --model m"
                    f" --base-url http://127.0.0.1:8099/v1 --max-output-tokens 1024 --concurrency 1 --output {dest} 2>&1 | tail -5; cat {dest}/summary.json"
                    f"; python3 /tmp/ink_http.py needles {dest}/speed.json {data}/niah 8099; kill $w; sort -n /tmp/mib | tail -1 > {dest}/peak_mib; echo peak $(cat {dest}/peak_mib) MiB; cat /tmp/niah.log; pkill llama-blood", 0, '"status": "completed"')
            elif s == "probe":
                run(f"cp /results/bin/ink_probe{tag} /tmp/p && chmod +x /tmp/p && /tmp/p | tee {out}/probe.json", 0, '"mma_ok": true')
            elif s == "llama_server":
                run(f"cp /results/gguf/{GGUF} /tmp/m.gguf")
                run(HTTP.format(420, "agents", out, "agents_llama_cpp", "/results/headline/repo_32k.txt 16 0 3 0 /llama/build/bin/llama-server -m /tmp/m.gguf -ngl 99 -fa on -c 557056 -np 16 -kvu -b 2048 -ub 2048 --jinja --port {port}"))
            elif s == "llama":
                run(f"timeout 240 bash -c '{LLAMA_BENCH.replace('/results/ours', out)}'")
            else:
                # Results of an earlier run must not pass for those of a run that failed.
                for job in json.load(open(f"/results/jobs/{s}.json")):
                    subprocess.run(f"rm -rf {out}/{job['name']} {out}/{job['name']}.*", shell=True, check=True)
                # The time limit stops a kernel that hangs, before it costs 10 minutes of GPU time.
                run(f"set -o pipefail; timeout {LIMIT.get(s, 60)} /tmp/blood_cpp{'_times' if s.endswith('times') else ''} jobs {MODEL} /results/jobs/{s}.json {out} --inkling{check} 2>&1 | tee {out}/{s}.jsonl"
                    " | python3 -c 'import sys; [print(x[:420].rstrip(), flush=True) for x in sys.stdin]'")
    finally:
        spent = time.monotonic() - t
        print(f"GPU seconds: {spent:.0f}, about ${spent * usd_per_s:.2f}", flush=True)
        results.commit()
    return spent


@app.function(image=llama, gpu=GPU, cpu=8, memory=65536, timeout=600, max_containers=1, scaledown_window=2, volumes=VOLUMES)
def ours_gpu(stages: list[str]) -> float:
    return work(stages, "", USD_PER_S)


@app.function(image=llama_h100, gpu="H100", cpu=8, memory=65536, timeout=900, max_containers=1, scaledown_window=2, volumes=VOLUMES)
def ours_h100(stages: list[str]) -> float:
    return work(stages, "_h100", H100_USD_PER_S)


@app.local_entrypoint()
def ours(stages: str = "smoke", h100: bool = False):
    print(f"ours: PASS, {(ours_h100 if h100 else ours_gpu).remote(stages.split(',')):.0f} s")


@app.function(image=dev, timeout=900, cpu=16, memory=32768, volumes=VOLUMES)
def build_h100(times: bool = False):
    """The same for the H100, and the probe that checks its matrix products."""
    run(f"cd /src && blood pkg fetch && BC_INK=1 BC_INK_TIMES={'1' if times else ''} BC_ARCHS=90 bash tools/build_cuda.sh && blood build bcpp.main --release -o blood_cpp && cp blood_cpp /results/bin/blood_cpp{'_times' if times else ''}_h100"
        " && blood build llama_blood_server.main --release -o llama-blood-server && cp llama-blood-server /results/bin/llama-blood-server_h100"
        " && nvcc -O3 -std=c++17 -gencode arch=compute_90,code=sm_90 -Isrc/kernels/cuda/inkling tests/ink_probe.cu -o /results/bin/ink_probe_h100")
    results.commit()


@app.function(image=dev, gpu="H100", cpu=8, memory=65536, timeout=900, max_containers=1, scaledown_window=2, volumes=VOLUMES)
def memcheck_gpu(checks: list[str], cover: list[str]) -> float:
    """compute-sanitizer over every Inkling kernel. It does not support the RTX PRO 6000 (tools of CUDA 12.9.1 and 13.5).
    A check is TOOL:LIST:SECONDS, or TOOL:LIST:SECONDS:REGEX to check only the kernels with such a name."""
    t = time.monotonic()
    bad = []
    jobs = f"/tmp/blood_cpp_h100 jobs {MODEL} /results/jobs/{{}}.json /tmp/out --inkling --drafter {DRAFTER}"
    plant = "compute-sanitizer --tool memcheck --error-exitcode 9 {} /tmp/ink_probe_h100 oob 2>&1 | cut -c 1-200 | head -5; exit ${{PIPESTATUS[0]}}"
    try:
        run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader && cp /results/bin/*_h100 /tmp/ && chmod +x /tmp/*_h100 && sha256sum /tmp/blood_cpp_h100 && mkdir -p /results/sanitizer /tmp/out")
        run("/tmp/ink_probe_h100 mma", 0, '"mma_ok": true')
        # The planted fault is in read_k. A filter must find it when it names that kernel, and only then.
        run(plant.format(""), 9, "Invalid __global__ read")
        run(plant.format("--kernel-name 'regex=(ik_attn_wide|read_k)'"), 9, "Invalid __global__ read")
        run("(" + plant.format("--kernel-name 'regex=(ik_attn_wide|ik_snap)'") + "); echo unnamed: $?", 0, "unnamed: 0")
        for x in checks:
            tool, name, limit, *only = x.split(":")
            log = f"/results/sanitizer/{tool}_{name}{'_some' if only else ''}.log"
            pick = f"--kernel-name 'regex={only[0]}'" if only else ""
            try:
                run(f"rm -rf /tmp/snaps; timeout {limit} compute-sanitizer --tool {tool} --error-exitcode 9 {pick} {jobs.format(name)} > {log} 2>&1; r=$?; cut -c 1-420 {log} | (head -30; echo ...; tail -6); exit $r",
                    0, " 0 errors" if tool != "racecheck" else "0 hazards displayed (0 errors, 0 warnings)")
            except RuntimeError as e:
                bad.append(f"{x}: {e}")
        # Which kernels each list launches, from the same jobs without the tool.
        if cover: run("clang -shared -fPIC -O1 -o /tmp/k.so /src/tests/ink_kernels.c")
        known = set(re.findall(r'\{"(ik_\w+)", \d+\}', open("/src/src/cuda_bridge.c").read()))
        reached = {}
        for x in cover:
            run(f"rm -rf /tmp/snaps /tmp/k.txt; INK_KERNELS=/tmp/k.txt LD_PRELOAD=/tmp/k.so timeout 90 {jobs.format(x)} > /tmp/k.log 2>&1; r=$?; tail -1 /tmp/k.log | cut -c 1-200; exit $r")
            reached[x] = sorted(known & set(open("/tmp/k.txt").read().split()))
            print(f"{x}: {len(reached[x])} of {len(known)} kernels, not {sorted(known - set(reached[x]))}", flush=True)
        if cover: json.dump(reached, open(f"/results/sanitizer/kernels_{'_'.join(cover)}.json", "w"))
    finally:
        spent = time.monotonic() - t
        print(f"GPU seconds: {spent:.0f}, about ${spent * H100_USD_PER_S:.2f}", flush=True)
        results.commit()
    if bad:
        raise RuntimeError("\n".join(bad))
    return spent


# Every tool checks all kernels that the engine can launch. racecheck needs 6 minutes for its own list, whose steps have at most 9 rows, or
# 257 of one stream. The kernels that this list does not reach get checked alone, in the lists of memcheck.
FEW = "^(ik_attn_wide|ik_snap|ik_proj_t4|ik_wo_t4|ik_head_t8|ik_d_(fc|kv|coef)_t4|ik_d_head_t[18]|ik_d_(qkv|o|up|down)_t8)$"
CHECKS = [f"{t}:memcheck{i}:260" for t in ("memcheck", "synccheck", "initcheck") for i in (1, 2)] + ["racecheck:racecheck:400"] + [f"racecheck:memcheck{i}:120:{FEW}" for i in (1, 2)]


@app.local_entrypoint()
def memcheck(checks: str = "", cover: str = "memcheck1,memcheck2,racecheck"):
    picked = [x for x in CHECKS if not checks or any(x.startswith(c) for c in checks.split(","))]
    print(f"{picked}: PASS, {memcheck_gpu.remote(picked, [c for c in cover.split(',') if c]):.0f} s")

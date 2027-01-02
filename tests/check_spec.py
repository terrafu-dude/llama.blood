"""Exact GGUF n-gram parity. Run from the repo root after building blood_cpp:

    python3 tests/check_spec.py models/qwen3-0.6b-q4_k_m.gguf

The fixtures use Qwen3-0.6B-Instruct's greedy continuation with and without chat.
"""

import json
import re
import subprocess
import sys


def generate(model, prompt, n, *options):
    return subprocess.run(
        ["./blood_cpp", "generate", model, "--prompt", prompt, "-n", str(n), "--json", *options],
        capture_output=True, text=True, timeout=120,
    )


def tokens(run):
    if run.returncode != 0:
        raise AssertionError(f"generate exited {run.returncode}: {run.stderr}")
    data = json.loads(run.stdout)
    return data["prompt_ids"], data["tokens"]


def stats(run):
    match = re.search(
        r"speculation: (\d+) rounds, accepted (\d+)/(\d+) drafts, max verify batch (\d+)",
        run.stderr,
    )
    if match is None:
        raise AssertionError(f"generate did not report speculation: {run.stderr}")
    return tuple(map(int, match.groups()))


def main(model):
    counts = (
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty"
    )
    prompt = f"{counts}\n{counts}\none two three four"
    plain = generate(model, prompt, 32)
    expected = tokens(plain)
    assert len(expected[1]) == 32 and "speculation:" not in plain.stderr, plain.stderr

    for width in (1, 7, 8, 15):
        run = generate(model, prompt, 32, "--draft", str(width))
        assert tokens(run) == expected, f"token mismatch at draft width {width}"
        rounds, accepted, drafted, batch = stats(run)
        assert 0 < accepted <= drafted and batch == width + 1 and rounds < 32, run.stderr
        print(f"draft={width}: 32 exact tokens, {accepted}/{drafted} accepted, max batch {batch}")

    # The last step has room for only the anchor and must not draft or exceed the token limit.
    run = generate(model, prompt, 1, "--draft", "15")
    assert tokens(run) == (expected[0], expected[1][:1])
    assert stats(run) == (1, 0, 0, 1), run.stderr
    print("one-token limit: exact, max batch 1")

    # A deliberately nonexistent drafter must not even be opened with an explicit width of zero.
    run = generate(model, prompt, 1, "--draft-model", model + ".missing", "--draft", "0")
    assert tokens(run) == (expected[0], expected[1][:1]) and "speculation:" not in run.stderr
    print("explicit --draft 0 with --draft-model: plain decode")

    # A recent match has a different continuation. Its rejected KV must stay invisible.
    different = f"{counts}\n{counts}\none two three four lemon orange grape\none two three four"
    expected = tokens(generate(model, different, 24))
    run = generate(model, different, 24, "--draft", "15")
    assert tokens(run) == expected
    _, accepted, drafted, _ = stats(run)
    assert 0 < accepted < drafted, run.stderr
    print(f"rejected drafts: {len(expected[1])} exact tokens, {accepted}/{drafted} accepted")

    chat = ["--chat", "--no-think", "--temp", "0"]
    request = "Reply with exactly the word blue, with no punctuation or explanation."
    expected = tokens(generate(model, request, 32, *chat))
    assert 0 < len(expected[1]) < 32, "plain fixture did not stop at EOG"
    run = generate(model, request, 32, *chat, "--draft", "15")
    assert tokens(run) == expected
    assert stats(run)[0] > len(expected[1]), "speculative fixture did not check the stop token"
    print(f"EOG: identical stop after {len(expected[1])} token(s)")

    # Validation must happen before opening a model or the GPU.
    for flag, value in (("--draft", "16"), ("--draft-p-min", "-0.1"), ("--draft-p-min", "1.1"),
                        ("--draft-p-min", "nan")):
        run = generate(model + ".missing", prompt, 1, flag, value)
        assert run.returncode == 1 and flag in run.stderr and not run.stdout, run
    print("invalid draft widths and confidence cutoffs: rejected")
    print("PASS")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 tests/check_spec.py QWEN3_0_6B_Q4_K_M.gguf")
    main(sys.argv[1])

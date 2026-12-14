<div align="center">

# AirMind

**A local coding agent for Apple Silicon, built in Zig and Metal.**

Run Qwen4-35B-A3B in your terminal, browser, or editor. One native binary, no Python runtime or llama.cpp required.

[![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon%2014%2B-000000?logo=apple)](https://github.com/fxsjy/AirMind/releases)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white)](https://ziglang.org/)
[![Release](https://img.shields.io/github/v/release/fxsjy/AirMind?color=2ea44f)](https://github.com/fxsjy/AirMind/releases)
[![Wiki](https://img.shields.io/badge/Wiki-Performance%20Journey-1d5bff)](https://github.com/fxsjy/AirMind/wiki/Metal-Performance-041)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Quick start](#quick-start) · [Agent demo](#agent-demo) · [Local API](#local-api) · [Benchmarks](#performance) · [Build](#build-from-source)

</div>

## Quick start

On an Apple Silicon Mac with **macOS 14+ and at least 16 GiB of unified memory**, open a terminal in your project directory:

```sh
brew install fxsjy/tap/airmind
airmind
```

First launch downloads [model weights](#models-and-memory) to `~/.airmind/models`. Check the download plan first with `airmind setup --dry-run`. Inference runs on your Mac. Model downloads and optional web tools use the network.

| I want to… | Run |
| --- | --- |
| Explore a codebase and review edits | `airmind` |
| Chat in a browser or attach a screenshot | `airmind ui` |
| Ask a question without agent tools | `airmind chat -p "Explain half-open intervals."` |
| Connect an OpenAI or Anthropic client | `airmind serve --port 8080` |

## Agent demo

Two bookings meet at 10:00. The calendar reports a conflict. Can the agent fix it without changing the tests?

![AirMind reads two Python files, reproduces a failed booking test, changes both inclusive comparisons to strict ones after approval, and passes all four tests.](assets/agent-replay.gif)

*Illustrated replay of a real AirMind v0.4.1 terminal session on a small Python project. Timing and tool output are condensed.*

The agent read `booking.py` and `test_booking.py`, then ran `python3 -m unittest`. After approval, it replaced both `<=` comparisons with `<`. Now a booking can start when another ends. All four tests passed, including the cases that should still overlap.

<details>
<summary>Try the same workflow in your project</summary>

Start `airmind` in your project directory. Give it a symptom, the test command, and a boundary for the edit. Here’s the prompt from the demo:

> Back-to-back bookings conflict. Run python3 -m unittest, read booking.py and test_booking.py, fix only booking.py, then rerun the tests.

The terminal agent can list files, inspect outlines, read code and search text. It asks before writing or editing a file or running a shell command. Review the proposed operation before approving it. `--yolo` bypasses these prompts. Press `Ctrl-O` for tool details or `Ctrl-C` to interrupt.

</details>

## Terminal and browser

- **Terminal:** use `airmind --no-agent` for plain chat, `--no-think` for direct answers, or `--think` for longer reasoning. Use `airmind --help` for all options.
- **Web UI:** run `airmind ui` to open the embedded workspace. Paste a screenshot, expand a tool trace, or inspect a generated SVG or chart. File writes are off by default.
- **Vision:** paste with `Ctrl-V` in the terminal or `⌘V` in the browser. The vision encoder loads only when needed. In the terminal you can also type `/image path/to/screenshot.png What changed?`.

[Watch the terminal walkthrough](assets/demo.gif) · [Watch the Web UI render an SVG](assets/ui-demo.gif)

<details>
<summary><strong>Interactive Shortcuts & Slash Commands</strong></summary>

<br />

| Key / Command | Action |
| --- | --- |
| `Ctrl-O` / `/details` | Expand or collapse `<think>` & tool logs in-place (live or after reply) |
| `Ctrl-V` / `/paste [q]` | Attach screenshot from macOS clipboard for vision analysis |
| `/image <path> [q]` | Analyze a local image file (or drag & drop file into terminal) |
| `Ctrl-C` | Interrupt current generation without losing KV cache |
| `Shift/Opt+Enter` or `Ctrl-J` | Insert newline (multi-line paste supported via Bracketed Paste) |
| `/think` | Cycle reasoning effort (`off` / `low` / `high`) |
| `/agent` / `/yolo` | Toggle agent tools / auto-approval |
| `/compact` / `/clear` | Compact history / reset conversation (keeps cached system prompt) |
| `/stats` / `/quit` | Show speed & context stats / exit (`Ctrl-D` also exits) |

</details>

## Local API

`airmind serve` exposes the Web UI and two streaming endpoints on the same port. Both support tools and images. Inference time is shared between active sessions.

```sh
airmind serve --port 8080
```

In another terminal, send an OpenAI-compatible request:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Explain this expression: a < b"}]}'
```

<details>
<summary>Connect Pi coding agent (recommended lightweight CLI)</summary>

[Pi](https://pi.dev) keeps its system prompt compact, which makes it a much faster fit for local 35B models than heavier cloud-oriented harnesses. Add an `airmind` provider to `~/.pi/agent/models.json`:

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "airmind": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "airmind",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4-35B-A3B (AirMind Local)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 262144,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

Then start Pi pointing at your local server (or pick the model inside `/model`):

```sh
pi --provider airmind --model qwen4-35b-a3b
```

*(Adjust `contextWindow` to `24576` on 16 GiB Macs or `65536` on 24–32 GiB Macs to match `airmind serve`'s default window.)*

</details>

<details>
<summary>Connect Claude Code via Anthropic /v1/messages</summary>

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=airmind \
ANTHROPIC_API_KEY="" \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude --model qwen4-35b-a3b
```

</details>

## Models and memory

AirMind selects a preset based on unified memory. Both presets include the DFlash2 drafter and vision projector. GPU residency is not download size or total memory usage.

| Unified memory | Default model | Approx. GPU residency | Manual setup |
| --- | --- | ---: | --- |
| 16–18 GiB | `UD-IQ2_XXS` | 10.3 GiB | `airmind setup --iq2` |
| 24 GiB and up | `GSQ-RCO-IQ3_XXS` | 14.3 GiB | `airmind setup --gsq` |

Existing `UD-IQ4_XS` installations still work. Use `airmind --iq4` to select those weights or `airmind --model <path>` for a custom GGUF. Interactive context defaults range from 24K to 256K tokens depending on memory.

On Metal, single-turn `chat` and `run` size their KV and indexer buffers for the tokenized prompt plus the `-n` generation budget, rounded up to 256 tokens within the host limit. Pass `-c <ctx>` to reserve a fixed window instead, for example when comparing prefill timings at the same cache size. Interactive and server sessions keep their full configured windows.

## Performance

[**v0.4.2**](https://github.com/fxsjy/AirMind/releases/tag/v0.4.2) fixes a single-token MoE routing race and makes sparse prefill causal per query. In paired checks against v0.4.1, Python generation was nearly unchanged; 4K and 8K prefill were about 1% slower. Long prompts can produce different text. Greedy `--spec` and `--no-spec` can still disagree. [Check answer quality](#check-answer-quality).

### v0.4.1 baseline

On an **M4 Pro with 48 GiB**, the v0.4.1 engine processed a 2K prompt at **948 tok/s** and generated Python at **133 tok/s**. Copying Zig declarations reached **159 tok/s**. These are wall-clock medians with GSQ-RCO-IQ3_XXS and DFlash2, not peak GPU rates.

![Wall throughput in tokens per second, comparing ee333c3 and af07a5e. Exact results follow in the table.](assets/metal-performance.svg)

The largest gains are in predictable sequences. Greedy decoding can use a matching passage from the prompt or generated history instead of running the neural drafter. The target model still verifies every candidate. Without speculation, Python throughput was essentially unchanged.

[How the kernels and drafter changed](https://github.com/fxsjy/AirMind/wiki/Metal-Performance-041) · [Run the benchmark suite](#reproduce-the-benchmarks)

<details>
<summary>Three-build comparison · startup, throughput, memory and output differences</summary>

Apple M4 Pro (48 GiB), Zig 0.17.1 ReleaseFast, GSQ-RCO-IQ3_XXS, DFlash2, greedy `chat --no-think`. Medians of three fresh processes per build after a warm-up, rotating build order. The [fixed suite](scripts/bench_suite.py) recorded matching stdout hashes and token counts across all 90 timed runs in these ten cases. Rates are wall-clock tok/s unless labeled GPU. Results are workload-specific, not a model quality assessment.

| Case / metric | `ee333c3` | `09c5165` | `af07a5e` (v0.4.1 engine) |
| --- | ---: | ---: | ---: |
| `startup` first output byte, default context (ms) | 823.42 | 450.06 | 453.41 |
| `fixed` first output byte, 8192 context (ms) | 601.18 | 443.36 | 453.30 |
| `p2k` prefill, 2048 input tokens | 746.71 | 901.72 | 948.35 |
| `p2k` GPU prefill | 842.52 | 923.29 | 971.02 |
| `python` decode | 116.39 | 130.29 | 132.94 |
| `chinese` decode | 76.98 | 81.91 | 83.56 |
| `yaml` decode | 119.44 | 131.33 | 133.10 |
| `csv` decode | 58.51 | 139.78 | 141.83 |
| `primes` decode | 64.69 | 149.24 | 150.84 |
| `copy` decode, repeated Zig declarations | 100.53 | 138.84 | 159.37 |
| `plain` Python decode, `--no-spec` | 63.48 | 63.67 | 63.12 |

`startup` uses the CLI default (262144 allocated tokens in the original build, 256 for this request in both later builds). All other cases use `-c 8192`. Median peak RSS for `startup` fell from 3925 to 408 MiB, while `fixed` remained near 515 MiB and `p2k` grew from 871 to 1049 MiB with larger prefill chunks. RSS is not the total unified memory required by the model. These are warm-file-cache results, not cold disk startup or server throughput.

**Output compatibility.** In additional single-round checks, `mixed` (Python with Chinese comments) differed from `ee333c3` with speculative decoding, but `mixed-plain` matched. The synthetic 8192-token prompt differed from `ee333c3` both with and without speculation (`p8k`, `p8k-plain`). `09c5165` and this revision agreed on all four cases and the fixed-seed `sample` case. Differing outputs are excluded from the comparison above. Disabling speculation does not reverse changes to sparse attention or prefill chunking.

</details>

<details>
<summary>Long-context checks · 8K to 128K input tokens</summary>

Historical runs using the suite's repeated-text inputs, not cross-build speed comparisons. The machine started Cool before each case; for 32K and above macOS thermal state was sampled about every two seconds. Warm periods are included here, **not** in the Cool-only medians above. The former Auto pacing mode was enabled for these measurements.

| Input tokens | Wall prefill (tok/s) | GPU prefill (tok/s) | First byte (s) | Output tokens | Decode (tok/s) | Observed state |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8192 | 902.06 | 910.24 | 9.32 | 128 | 71.66 | Cool at endpoints |
| 32768 | 840.38 | 901.83 | 39.85 | 89 | 92.13 | Cool |
| 65536 | 842.70 | 847.47 | 78.06 | 21 | 91.33 | Cool to Warm |
| 131072 | 822.63 | 826.66 | 159.78 | 128 | 69.91 | Cool to Warm |

The 8K run used the suite's endpoint checks only. The 64K output ended after 21 tokens, so its decode rate is not a steady-state estimate. These tests check execution, not retrieval accuracy. A separate single-round comparison of the locally available `Uncensored-AD-IQ4_XS` variant matched `09c5165` on `python`, `plain`, `copy` and `p2k`. This is not a retest of UD-IQ4_XS or the 16 GiB presets.

</details>

<details>
<summary>Historical results: v0.4.0 hardware matrix and earlier IQ4 chart</summary>

These runs used other prompts, context sizes and model presets. Session restore times are not fresh-process first-byte latency.

| Hardware | Model & Context | Prefill | Decode | Repeat Startup |
| --- | --- | ---: | ---: | ---: |
| **Apple M4 Pro 48 GiB** (20-core GPU) | **`GSQ-RCO-IQ3_XXS`** (default ≥24 GiB, 14.3 GiB GPU, **256K ctx**, DFlash2) | **898 tok/s** (`M=1024`) | **108–119 tok/s** (`123.7 GPU`) | **18–60 ms** restore |
| **Apple M4 Pro 48 GiB** (`--iq4`) | `UD-IQ4_XS` (18.7 GiB GPU, **256K ctx**, DFlash2) | **875–880 tok/s** (`M=1024`) | **100–116.7 tok/s** (`122.4 GPU`) | **18–60 ms** restore |
| **Apple M4 Pro 48 GiB** (Agent REPL) | `UD-IQ4_XS` (`think=low`, DFlash2, 1K+ tok) | **712–880 tok/s** | **98.3 tok/s** | **18–60 ms** restore |
| **Apple M4 Pro 48 GiB** (54.5K Codebase) | `UD-IQ4_XS` (MMA + Split-K QSA Indexer) | **712 tok/s** (`719 GPU`) | **55.5–59.3 tok/s** (`54.8 M=1`) | **18–60 ms** restore |
| **Apple M4 Pro 48 GiB** (`--iq2`) | `UD-IQ2_XXS` (24K–256K ctx, DFlash2) | **887–902 tok/s** (`M=1024`) | **110–116.5 tok/s** (`124.1 GPU`) | **18–55 ms** restore |
| **Apple M4 16 GiB** (10-core GPU) | `UD-IQ2_XXS` (default ≤18 GiB, 24K ctx, MTP/DFlash2) | 350–366 tok/s | 40–55 tok/s | **15–55 ms** restore |
| **Apple M4 16 GiB** (`--iq4` NVMe LRU) | `UD-IQ4_XS` (zero swap on 16 GiB) | 74–120 tok/s | 15–18 tok/s | — |

<br />

<div align="center">
  <img src="assets/decode_progression.png" alt="Historical UD-IQ4_XS decode progression through v0.3.2 from 46.8 to 114.5 wall / 120.5 GPU tok/s on Apple M4 Pro" width="820" />
</div>

> The chart’s roofline and output checks refer to the earlier IQ4 experiments, not guarantees for current models. Full kernel breakdown, 16 GiB `UD-IQ2_XXS` A/B results, reverted experiments, and hardware roofline accounting → **[Performance Optimization Journey (Wiki)](https://github.com/fxsjy/AirMind/wiki/Performance-Optimization-Journey)**

</details>

## Build from source

Requires **macOS 14+ on Apple Silicon** and **Zig `0.17.1`** (`brew install zig`):

```zsh
git clone https://github.com/fxsjy/AirMind.git
cd AirMind

# Build ReleaseFast binary + download optimal model for this Mac into ./models
zig build setup
./zig-out/bin/airmind

# Other build targets
zig build setup -Dmodel=iq2      # Force 2-bit UD-IQ2_XXS
zig build setup -Dmodel=iq4      # Force 4-bit UD-IQ4_XS (hardlinks shared Shard 2)
zig build setup -Dmodel=all      # Download IQ2 + IQ4 + vision mmproj
zig build                        # Offline ReleaseFast build
zig build test                   # Run full unit test suite
```

### Reproduce the benchmarks

For a fixed regression suite on macOS (Python 3.9+, no pip packages), pass one or more binaries and the same local model directory. The example compares two builds. To test three, add a third binary before `--model`.

```zsh
python3 scripts/bench_suite.py ./airmind-baseline ./zig-out/bin/airmind \
  --model ~/.airmind/models/GSQ-RCO-IQ3_XXS --rounds 3 --rest 1 \
  --cases startup fixed python chinese yaml csv primes copy plain p2k \
  --csv results.csv
```

The suite warms each binary once, rotates launch order and requires Cool thermal state with Low Power Mode off before and after each process. A power change stops the run; rerun that case after cooling. Use a new CSV filename each time. The CSV contains the measured token counts, first-byte latency, wall/GPU prefill, wall decode, peak process RSS (not total Metal memory), history-draft cycles and SHA-256 of stdout. Cases with differing output or token counts are marked `comparable=False` and excluded from median reporting. The suite exits nonzero after completing the remaining cases. Speculative cases require the local DFlash2 weights. Use `--cases mixed mixed-plain sample p8k p8k-plain` to check output sensitivity; `--cases p8k p32k p64k p128k` selects long synthetic inputs, which can take several minutes and trigger thermal pacing. See `--help` for all cases.

Regenerate the decode chart from the table above with `python3 scripts/render_performance.py`.

<details>
<summary>Compare startup latency with two binaries</summary>

To compare startup latency, save a baseline binary before making changes, rebuild, then run:

```zsh
python3 scripts/bench_startup.py ./airmind-baseline ./zig-out/bin/airmind --rounds 7
```

This optional benchmark warms each binary once, alternates fresh processes, checks greedy output byte-for-byte, and reports median time to first output byte, wall/GPU prefill rates, and wall decode rate when available. It does not measure a cold disk cache. Pass `--model <path>` to pin the same weights and `--ctx 4096` to compare kernels with identical KV capacity. Without `--ctx`, compare first-byte latency as well as wall prefill: asynchronous weight preparation can overlap different amounts of initialization. `--check-power` samples macOS thermal state and Low Power Mode before and after each process and rejects a comparison if those readings change. It does not lock GPU clocks. Use `--rest 10` to leave ten seconds between processes.

</details>

### Check answer quality

The [paired quality suite](scripts/bench_quality.py) compares answers to known targets, not just to another build’s output. Use local weights and a new JSONL file for each run:

```sh
python3 scripts/bench_quality.py ./airmind-baseline ./zig-out/bin/airmind \
  --model ~/.airmind/models/GSQ-RCO-IQ3_XXS --short --mode both --jsonl short.jsonl

python3 scripts/bench_quality.py ./zig-out/bin/airmind \
  --model ~/.airmind/models/GSQ-RCO-IQ3_XXS --recall 8 32 64 128 --seeds 42 --jsonl recall.jsonl
```

- `--short` checks 24 math, logic, Python output and formatting prompts with greedy `--no-think` decoding. Extra explanations count as strict misses. For math, logic and Python, `value_match` separately checks recognizable final values; `null` means ungraded, not wrong. Inspect `answer`, `expected` and `at_limit` before attributing a miss to reasoning. `--mode both` flags differences between plain and speculative answers without treating every wording change as a regression.
- `--recall` asks for five random parcel numbers at 5%, 25%, 50%, 75% and 95% of a synthetic register. Results are checked in order, ignoring spaces around commas. Sizes are in multiples of 1,024 input tokens. This measures exact lookup, not general long-context reasoning.
- Build 0 is the reference. A lost reference pass or previously correct lookup position makes the comparison exit nonzero, even if other answers improve. A single-build run records misses without treating them as regressions. Each run starts Cool, samples power every two seconds and records Warm periods. Use the separate performance suite for timing comparisons.

## Inside the engine

AirMind reads GGUF weights directly. Its Metal kernels implement Gated DeltaNet, sparse attention, top-8 expert routing and four-stream hyper-connections. On macOS 26+, supported projections use Metal Performance Primitives. Earlier systems use the fallback kernels.

<details>
<summary>Metal kernel implementation and numerical diagnostics</summary>

For resident models, AirMind primes the independent GGUF weight regions on separate Metal queues during initialization. The first compute encoder waits for those reads to finish. This targets time to first output, not steady-state generation speed; it does not apply to the NVMe expert streaming path.

For prefill, use a long `--prompt` and a small generation budget (e.g. `--tokens 8`). On Macs with at least 48 GiB RAM and sufficient Metal working-set headroom, resident models can process up to 2,048 tokens per chunk. Smaller machines and streamed models use smaller chunks. macOS manages thermal throttling. AirMind reports system status (`/power` in the REPL) without adding sleeps, reducing chunk sizes or shortening thinking budgets based on temperature.

During resident-model prefill, the grouped MoE Gate+Up and Down kernels choose an 8–64 row matrix tile in steps of eight for each expert's work. This limits padding to seven rows without dropping routed tokens. Gate+Up looks up the original token for each expert slot and reads a single FP16 input row per token, reusing the HC output when available. Only the resulting expert activations are stored in expert order. `--profile` reports full and partial 64-row tiles, peak per-layer expert load and rows routed to experts with at least 128 rows in one layer. Benchmark both code and repetitive text: the mix of tile sizes depends on how the router distributes tokens across experts.

During batched verification, adjacent tokens (0/1, 2/3, …) that select the same expert can share the Gate+Up weight reads. This applies to matching IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S or IQ1_M gate and up projections on the resident path. Each token keeps its own router slot and FP32 activation. `--profile` reports adjacent-token routing overlap across **all** formats; this is an upper bound on the matches that can use this optimization, not a bandwidth measurement.

On macOS 26+ with MPP and FP16 scratch, prefill batches of at least 128 tokens can use paired HC kernels for the 2048-wide, four-stream, rank-256 layout. HC Down writes the FP16 input to HC Up directly, keeping the four injection channels in FP32. HC Up sums the gated streams in order and writes both FP32 and FP16 outputs without staging a full weighted tensor. If either kernel is unavailable, both projections use the original path.

For four-token verification with a Q8_0 HC Up projection, HC Down writes the low-rank FP32 activations in `[channel][token]` order. HC Up consumes them directly, without an extra transpose dispatch. The residual injection buffer and other batch sizes keep their token-major layout.

With DFlash2 enabled, greedy decoding can reuse a continuation when the last 24 generated tokens exactly match a span in the latest 4,096 committed tokens, including copied prompt text. If the two most recent complete matches disagree, AirMind uses the neural drafter instead. The target still verifies every candidate. Sampled decoding does not use this shortcut. `chat` reports `History drafts` on stderr when used; the verification time then includes the pending DFlash2 KV updates for those cycles.

DFlash2 uses its normal ASCII/CJK shortlist for general text. During greedy decoding, when the last 16 generated tokens consist only of recognized digits and separators with at least eight digits, the drafter searches the first 8,192 candidates. It proposes two tokens for harder numeric runs and three for predictable ones. The target still verifies over its full vocabulary. Sampling and prompt text do not trigger this shortcut.

The DFlash2 Q8 projections retry non-finite FP16 partial sums in FP32 before applying the block scale. This can change the proposed tokens and verification batches compared with older builds. The target still decides every emitted token, but floating-point rounding and the sequence of random draws can differ. For comparisons without speculative batching, use `--no-spec`. During sampled batch verification, the CPU reuses GPU block maxima to skip logits that cannot enter the pre-penalty candidate pool.

To diagnose non-finite values, run `AIRMIND_CHECK_NUMERICS=1 ./zig-out/bin/airmind chat --no-think --temp 0 -p 'Print a CSV of squares from 1 to 50.'`. On normal Metal context teardown, stderr lists dispatches and events for each exercised probe. `Q8_RETRY_*` counts groups of partial sums requiring FP32 recomputation, **not** failed tokens. `Q8_OUT_*` checks the resulting projections. `TARGET_` distinguishes main-model Q8 calls from draft calls. Other probes sample selected operations, not every tensor or fallback kernel. Counters are per context (32-bit); use short runs. Leave this option unset for timing: diagnostic shaders add atomic operations and may change GPU scheduling.

For resident models, `./zig-out/bin/airmind chat --profile --no-think -p 'Explain binary search.'` times individual GPU stages. The M=4 profile uses the verification kernels with a DFlash2 draft when available. Each stage waits for completion, and the prefill profile measures full layers rather than skipping unused final-layer rows. Use normal `chat` runs for end-to-end comparisons.

Sparse attention selects history separately for each query. During prefill, four queries share a key scan, but each ranks only its own completed blocks and attends to its own unfinished tail. The selector favors newer blocks in the cutoff score bin; this is a histogram approximation, not exact sorting. Long prompts can produce different text than v0.4.1, which shared a selection across four prefill queries. The single-token MoE router also keeps softmax broadcasts separate from reduction scratch to prevent a scheduling race. These changes do not guarantee bitwise reproducibility across devices. The benchmark tables above describe the tagged v0.4.1 engine.

</details>

<details>
<summary><strong>Architecture & Project Structure</strong></summary>

<br />

```text
src/
├── main.zig           # CLI entry, Apple Silicon hardware probe, built-in `airmind setup`
├── root.zig           # Library exports & test root
├── gguf.zig           # Zero-dependency multi-shard GGUF v3 parser + mmap
├── quant.zig          # Pure-Zig CPU dequant & SIMD dot products
├── quant_tables.zig   # IQ2 / IQ3 / IQ4_NL / IQ4_XS lookup tables
├── tokenizer.zig      # Native BPE tokenizer + Qwen4 special tokens
├── sampler.zig        # Zero-alloc SIMD sampler (min_p, top_p, repeat_penalty, Leviathan verify)
├── qwen4.zig          # Qwen4-35B-A3B CPU reference (GDN, QSA, Engram PLE, HC, MoE)
├── metal.zig          # Apple Metal GPU engine, FlashAttention-2, QSA Indexer, L1/L2 prefix cache
├── dflash2.zig        # Native Metal DFlash2 5-layer block-diffusion speculative drafter + selector
├── vision.zig         # Native Qwen4 27-layer FP16 ViT encoder + macOS clipboard/drag image support
├── qwen4.metal        # Custom Metal shaders (simdgroup_matrix, Q8_0 KV, fused GDN/QSA/MoE, ViT)
├── metal_bridge.h/.m  # Minimal Objective-C ARC Metal/AppKit/ImageIO C-ABI bridge
├── expert_cache.zig   # O(1) 2-slab GPU Hot-Expert LRU Cache + 8-thread F_NOCACHE NVMe streamer
├── agent.zig          # Built-in 10-tool local coding, outline, web search/fetch & chart agent
├── server.zig         # In-process Agent REPL + OpenAI/Anthropic HTTP server + /api/agent SSE
└── web/index.html     # Zero-dependency embedded Web UI (`airmind ui` / `GET /`)
```

</details>

---

## License

[MIT](LICENSE)

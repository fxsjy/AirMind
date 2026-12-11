<div align="center">

# AirMind

**Zero-dependency Zig + Apple Metal inference engine, local coding agent, and embedded Web UI for Qwen4-35B-A3B.**

Runs natively on Apple Silicon — from a **16 GiB MacBook Air** to **48 GiB+ MacBook Pro** — in a single 2.7 MB binary with no Python, no llama.cpp, and no external runtime.

[![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon%2014%2B-000000?logo=apple)](https://github.com/fxsjy/AirMind/releases)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white)](https://ziglang.org/)
[![Release](https://img.shields.io/github/v/release/fxsjy/AirMind?color=2ea44f)](https://github.com/fxsjy/AirMind/releases)
[![Wiki](https://img.shields.io/badge/Wiki-Performance%20Journey-1d5bff)](https://github.com/fxsjy/AirMind/wiki/Performance-Optimization-Journey)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br />

<img src="assets/ui-demo.gif" alt="AirMind Local Web UI on Apple M4 Pro" width="860" />

</div>

---

## Quick Start

```zsh
brew install fxsjy/tap/airmind
airmind ui      # Launch the local Web UI in your browser (zero-dep embedded HTML)
airmind         # Or drop straight into the terminal coding agent
```

On first launch, `airmind` detects your Mac's unified memory and downloads only the optimal Qwen4-35B-A3B shards into `~/.airmind/models`:

- **≤ 18 GiB RAM** → `UD-IQ2_XXS` (2-bit, 10.3 GiB GPU resident) + vision `mmproj` + `DFlash2`
- **≥ 24 GiB RAM** → `ISTA-DASLab GSQ-RCO-IQ3_XXS` (3.25 bpw, 14.3 GiB GPU resident, **100.2% BF16 recovery**) + vision `mmproj` + `DFlash2` (existing `UD-IQ4_XS` installs continue working seamlessly with zero re-download)

> Need a mirror or manual selection? Run `HF_ENDPOINT=https://hf-mirror.com airmind setup` or `airmind setup --gsq | --iq4 | --iq2 | --mmproj | --dflash2`.

---

## Why AirMind

- **Single 2.7 MB Native Binary**: Written from scratch in Zig + custom Apple Metal shaders covering **18 GGML quant formats** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`), isolated MSL 4.0 Apple `MPP matmul2d` on macOS 26+ with MSL 3.1 fallback, flat-tile vectorized MoE SGM, FlashAttention-2, MMA & Split-K GPU QSA Lightning Indexer, and Q8_0 KV cache — 1 second to install, ~0.5 second cold start.
- **Zero-Dependency Embedded Web UI (`airmind ui`)**: Single-file `@embedFile` workspace served directly from `GET /` (Silver Aluminum & Space Black themes, live Metal `tok/s` sparkline, drag/paste vision thumbnails, collapsible `<think>` + tool traces, inline SVG/HTML & native SVG bar/line chart rendering, adaptive `Power · Auto / Max` thermal pacing, and safe read-only default with one-click `Write · On`).
- **Concurrent Multi-Session Streaming (`ui` + `serve`)**: Fair FIFO quantum time-slicing (~250 ms decode slices) + 10 MiB lossless DFlash2 state checkpoints + tool-I/O GPU lock release let multiple browser tabs and parallel Claude Code subagents stream simultaneously (short queries cut in within ~0.2–0.6 s with <3% swap overhead and 0% single-session overhead).
- **Built-In Coding & Web Agent**: Bare `airmind` drops straight into an in-process agent with 10 tools (`read_outline`, `read_file`, `grep_files`, `list_files`, `web_search`, `web_fetch`, `plot_chart`, plus approval-gated `write_file`, `edit_file`, `run_shell`).
- **Native Vision (`⌘V` / `Ctrl-V` / Drag & Drop / HTTP)**: Built-in 27-layer Metal ViT encoder (`mmproj-F16.gguf`) — paste screenshots or drag images in the Web UI or terminal REPL, or send Anthropic `image` / OpenAI `image_url` payloads to `airmind serve` (including from Claude Code), lazy-loaded with zero RAM cost for text-only sessions.
- **Fast, Long-Context & Lossless by Default**: Auto-tunes context (**24K / 64K / 128K / 256K**) with an **8-slot multi-agent LRU KV/GDN snapshot pool** for parallel Claude Code subagents, plus lossless native Metal **DFlash2** block-diffusion speculative decoding (145K ASCII+CJK shortlist + fused draft kernels, ~35 fewer dispatches/cycle), reaching **~84% of real M4 Pro Prefill roofline (`898–902 tok/s`) and ~91% of Decode roofline (`116–124 tok/s`)**.

---

## Performance (Qwen4-35B-A3B · `v0.4.0`)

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
  <img src="assets/decode_progression.png" alt="AirMind Decode Throughput Progression from 46.8 to 114.5 wall / 120.5 GPU tok/s on Apple M4 Pro" width="820" />
</div>

> Full kernel breakdown, 16 GiB `UD-IQ2_XXS` A/B results, reverted experiments, and hardware roofline accounting → **[Performance Optimization Journey (Wiki)](https://github.com/fxsjy/AirMind/wiki/Performance-Optimization-Journey)**

---

## Use with Claude Code / OpenAI Clients

`airmind serve` natively implements both **Anthropic `/v1/messages`** and **OpenAI `/v1/chat/completions`** (SSE streaming, tools, `tool_choice`, thinking blocks, and disk-cached static prefixes) — no proxy required:

```zsh
# Terminal 1
airmind serve --port 8080

# Terminal 2 (Claude Code)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=airmind \
ANTHROPIC_API_KEY="" \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude --model qwen4-35b-a3b
```

---

## Common Usage

```zsh
airmind                     # Interactive terminal coding agent (default)
airmind ui                  # Local Web UI in browser (embedded single-file HTML)
airmind serve --port 8080   # OpenAI & Anthropic (/v1/messages) server + Web UI on /
airmind --yolo              # Auto-approve write_file / edit_file / run_shell
airmind --low-think         # Balanced low-effort <think> reasoning (default in resident mode)
airmind --think             # Full unbounded <think> reasoning
airmind --no-think          # Instant non-thinking replies
airmind --gsq / --iq4 / --iq2 # Switch GSQ-RCO-IQ3_XXS (default >=24 GiB), UD-IQ4_XS, or UD-IQ2_XXS (default <=18 GiB)
airmind --model <dir|path>  # Load a custom model subdir under models/, directory path, or .gguf shard (-m)
airmind --no-agent          # Plain chat REPL without tools
airmind chat -p "Hello"     # Single-turn CLI chat
airmind --help              # All flags
```

<details>
<summary><strong>Terminal CLI Agent Demo (GIF)</strong></summary>

<br />

<div align="center">
  <img src="assets/demo.gif" alt="AirMind Terminal Coding Agent Demo on Apple M4" width="840" />
</div>

</details>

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

<details>
<summary><strong>Build from Source (Zig 0.17.1)</strong></summary>

<br />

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

</details>

<details>
<summary><strong>Architecture & Project Structure</strong></summary>

<br />

```text
src/
├── main.zig           # CLI entry, Apple Silicon hardware probe, built-in `airmind setup`
├── root.zig           # Library exports & test root
├── gguf.zig           # Zero-dependency multi-shard GGUF v3 parser + mmap
├── quant.zig          # Pure-Zig CPU dequant & SIMD dot products (15 GGML formats)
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

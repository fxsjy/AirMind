# AirMind

**Zero-dependency Zig + Apple Metal GPU inference engine and built-in local coding agent for Qwen4-35B-A3B — engineered to run fast on a 16 GiB MacBook.**

<p align="center">
  <img src="assets/demo.gif" alt="AirMind Local Coding Agent Demo on Apple M4 16 GiB" width="880" />
</p>

AirMind compiles to a single native binary with **zero external runtime dependencies** (no Python runtime required for inference, no llama.cpp, no PyTorch, no HTTP hop between the agent and the model). Just run `./zig-out/bin/airmind` to launch a resident in-process coding & web agent powered by custom Metal shaders.

---

## Highlights

- **From-Scratch Zig 0.17.1 + Native Apple Metal GPU**
  - Custom `simdgroup_matrix` hardware GEMM prefill, 0-barrier warp QSA attention, 128-TG in-register GDN recurrence, and adaptive expert-grouped MoE.
  - Full 13-format GGML quantization support (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`), bit-exact against `libggml`.
- **Built-In In-Process Coding & Web Agent (Default Mode)**
  - Bare `./zig-out/bin/airmind` launches directly into an interactive coding agent with **zero HTTP overhead** between the agent loop and the GPU engine.
  - **10 built-in tools**:
    - Auto-run read-only: `list_files`, `read_outline` (fast multi-language codebase map), `read_file`, `grep_files`, `web_search` (no API key), `web_fetch`, `plot_chart` (Unicode sparkline + bar chart).
    - Interactive approval (`[y]es / [n]o / [a]lways` or `--yolo`): `write_file`, `edit_file`, `run_shell`.
  - **UTF-8 / CJK-aware terminal line editor**: full Left/Right/Home/End cursor navigation, mid-line insert/delete across wrapped Chinese + English text, Up/Down history, `Ctrl-C` live reply interrupt without exiting the REPL, 256-color Tokyo Night theme, and automatic two-stage context compaction.
- **Long-Context Q8_0 KV Cache, FlashAttention & Instant Startup**
  - **Q8_0 quantized KV cache** (`10.6 MiB / 1K` ctx, 47% smaller than FP16) + **GPU QSA Lightning Indexer (`top_k=2048`)** + **FlashAttention-2** prefill + **16-split FlashDecoding** — adaptive defaults of **24K** (16 GiB), **32K** (24–32 GiB), and **128K** (≥36 GiB).
  - **Disk-persisted KV+GDN prefix cache** (`/tmp/airmind_prefix_*.zqs`): restores 1,300+ system + tool tokens in **~15–55 ms** on repeat launches (~1s cold boot to ready).
  - **Zero-RAM Stochastic N-gram Speculative Decoding**: exact Leviathan rejection sampling compatible with `temperature`, `min_p`, and `repeat_penalty` — accepts up to **~40% free tokens** when generating code & unit tests with **0 MiB** extra weights.
- **Fits 16 GiB to 48+ GiB Apple Silicon Without Swap**
  - **IQ2 Resident Mode (default on ≤18 GiB Macs)**: 10.6 GiB `UD-IQ2_XXS` fully resident in unified memory (`250–324 tok/s` prefill, `25–36 tok/s` decode).
  - **4-Bit Mode (`--iq4`, default on ≥24 GiB Macs)**: 100% resident zero-copy on ≥24 GiB Macs, or explicit 2-slab GPU Hot-Expert LRU Cache + 8-thread `F_NOCACHE` NVMe streaming on 16 GiB RAM (`14–18 tok/s` decode, zero desktop lag).
- **OpenAI-Compatible HTTP Server (`airmind serve`)**
  - Full SSE streaming, OpenAI `tools` / `delta.tool_calls` / `role: "tool"`, and multi-conversation KV+GDN state snapshotting.

---

## Requirements

- **macOS on Apple Silicon** (M1/M2/M3/M4, 16 GiB+ Unified Memory recommended; pure-Zig CPU fallback included)
- **Zig `0.17.1`** (`brew install zig`)

---

## Quick Start

```zsh
# One command: builds ReleaseFast binary + auto-downloads optimal model for your Mac's RAM
# (<=18 GiB RAM -> IQ2_XXS; >=24 GiB RAM -> 4-bit IQ4_XS)
zig build setup

# Launch AirMind Local Coding Agent (zero flags needed!)
./zig-out/bin/airmind
```

Other build & setup options:

```zsh
zig build setup -Dmodel=iq2      # Force 2-bit full-resident model
zig build setup -Dmodel=iq4      # Force 4-bit UD-IQ4_XS (hardlinks Shard 2 if IQ2 exists)
zig build setup -Dmodel=all      # Download both IQ2 and IQ4 (hardlinks identical Shard 2)
zig build                        # Offline build only (defaults to ReleaseFast)
zig build test                   # Run full unit test suite (Debug safety checks)
```

---

## Usage & Presets

```zsh
# Default: Built-in Local Coding Agent (auto-detects Apple Silicon RAM/cores & local models)
./zig-out/bin/airmind

# Common presets
./zig-out/bin/airmind --deep             # Enable 320-token bounded <think> reasoning chain
./zig-out/bin/airmind --iq4              # Force true 4-bit UD-IQ4_XS (resident on >=24 GiB, NVMe LRU on 16 GiB)
./zig-out/bin/airmind --iq2              # Force 2-bit full-resident UD-IQ2_XXS
./zig-out/bin/airmind --yolo             # Auto-approve write_file / edit_file / run_shell
./zig-out/bin/airmind --no-agent         # Plain interactive chat REPL without tools

# OpenAI-compatible HTTP Server (SSE + tool calling + multi-slot KV/GDN cache)
./zig-out/bin/airmind serve --port 8080 -c 16384

# Single-turn CLI chat / raw completion
./zig-out/bin/airmind chat -p "Explain Fermat's Little Theorem briefly"
./zig-out/bin/airmind --help
```

### Interactive Slash Commands

| Command | Action |
| --- | --- |
| `/agent` | Toggle built-in agent tools ON / OFF |
| `/yolo` | Toggle auto-approval for `write_file`, `edit_file`, `run_shell` |
| `/think` | Toggle Qwen4 `<think>` reasoning mode |
| `/compact` | Compact older tool outputs / conversation history |
| `/clear` | Clear conversation & instantly restore disk-cached system prompt |
| `/stats` | Show context usage and last-turn speed |
| `/quit` | Exit |

---

## Benchmarks (Qwen4-35B-A3B)

### Apple M4 Pro 48 GiB (14-core CPU / 20-core GPU, `ctx=131072`)

| Mode | Memory Strategy | Prefill | Decode | Notes |
| --- | --- | ---: | ---: | --- |
| `UD-IQ4_XS` (default ≥36 GiB, MTP on, 1K–16K ctx) | 19.2 GiB RAM resident (+`blk.40` MTP) | 650–790 tok/s | 61–78 tok/s | Native `blk.40` MTP (`k=2`, lossless Leviathan verify; 55–61 tok/s `--no-spec`) |
| `UD-IQ4_XS` (46.5K long-context NIAH) | 19.2 GiB RAM resident | 646–652 tok/s | 46–55 tok/s | Native GPU QSA Lightning Indexer (`top_k=2048`), exact needle recall |
| `UD-IQ2_XXS --iq2` (48 GiB) | 10.6 GiB RAM resident | 718–734 tok/s | 62–65 tok/s | 100% resident zero-copy; 4K–24K flat prefill |
| Claude Code / Agent repeat startup | L1+L2 disk KV+GDN+QSA snapshot | **18–60 ms** restore | — | Restores ~1,500 (Agent) to ~11,100 (Claude Code) static+repo tokens from disk instantly |

### Apple M4 16 GiB (10-core GPU, `ctx=24576`)

| Mode | Memory Strategy | Prefill | Decode | Notes |
| --- | --- | ---: | ---: | --- |
| `UD-IQ2_XXS` (default 16 GiB) | 10.6 GiB RAM resident | 230–324 tok/s | 28–36 tok/s | Q8_0 KV + GPU QSA Indexer + FlashAttention-2; ~40% free tokens via 0-MiB N-gram spec |
| `UD-IQ4_XS --iq4` (16 GiB) | 1.96 GiB dense + GPU LRU cache | 74–120 tok/s | 15–18 tok/s | Soft-threshold 4-bit streaming, zero swap on 16 GiB |
| Repeat agent startup | Disk KV+GDN+QSA snapshot | **15–55 ms** restore | — | Cold boot to interactive `Agent> ` in ~1s |

---

## Project Structure

```text
src/
├── main.zig           # CLI entry, Apple Silicon hardware probe, auto-config presets
├── root.zig           # Library module exports & test root
├── gguf.zig           # Zero-dependency multi-shard GGUF v3 parser + mmap
├── quant.zig          # Pure-Zig CPU dequant & SIMD dot products (13 GGML formats)
├── quant_tables.zig   # IQ2 / IQ3 / IQ4_NL / IQ4_XS lookup tables
├── tokenizer.zig      # Native BPE tokenizer + Qwen4 special tokens
├── sampler.zig        # 8-wide SIMD sampler (min_p, top_p, repeat_penalty, Leviathan spec verify)
├── qwen4.zig          # Qwen4-35B-A3B architecture (GDN, QSA, Engram PLE, HC, MoE) CPU reference
├── metal.zig          # Apple Metal GPU engine, FlashAttention-2, FlashDecoding, state snapshots
├── vision.zig         # Native Qwen4 27-layer FP16 ViT vision encoder + macOS clipboard/drag image support
├── qwen4.metal        # Custom Metal compute shaders (simdgroup_matrix, Q8_0 KV, fused GDN/QSA/MoE, ViT)
├── metal_bridge.h/.m  # Minimal Objective-C ARC Metal C-ABI bridge
├── expert_cache.zig   # O(1) 2-slab GPU Hot-Expert LRU Cache + 8-thread F_NOCACHE NVMe streamer
├── agent.zig          # Built-in 10-tool local coding, outline, web search/fetch & chart agent
└── server.zig         # In-process Agent REPL (UTF-8/CJK editor, Ctrl-C interrupt) + OpenAI HTTP server
```

---

## License

[MIT](LICENSE)

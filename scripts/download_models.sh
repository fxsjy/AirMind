#!/usr/bin/env bash
set -euo pipefail

# Download Qwen4-35B-A3B GGUF shards + Loop4-HC v3.0 sidecar for AirMind.
# Usage:
#   ./scripts/download_models.sh auto   # Auto-pick for host RAM (<=18 GiB: iq2 + loop; >=24 GiB: iq4 + loop)
#   ./scripts/download_models.sh iq2    # 2-bit UD-IQ2_XXS (10.6 GiB RAM resident, best for 16 GiB Macs)
#   ./scripts/download_models.sh iq4    # 4-bit UD-IQ4_XS (19.1 GiB shard 1 + shared shard 2)
#   ./scripts/download_models.sh loop   # 34.8 MB Loop4-HC v3.0 zero-LoRA sidecar (for --smart / --deep)
#   ./scripts/download_models.sh all    # Download iq2 + iq4 (hardlinked shard 2) + loop
# Env:
#   AIRMIND_DRY_RUN=1                   # Print download plan without downloading

MODE="${1:-auto}"
DRY_RUN="${AIRMIND_DRY_RUN:-0}"

detect_ram_gib() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    local bytes
    bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)"
    echo $(( bytes / 1024 / 1024 / 1024 ))
  else
    awk '/MemTotal/ { printf "%d\n", $2 / 1024 / 1024 }' /proc/meminfo 2>/dev/null || echo 16
  fi
}

fetch() {
  local url="$1"
  local dst="$2"
  local expected_min_bytes="${3:-1024}"

  if [[ -f "$dst" && ! -f "${dst}.aria2" ]]; then
    local sz
    sz=$(wc -c < "$dst" | tr -d ' ')
    if (( sz >= expected_min_bytes )); then
      echo "[AirMind] Already present, skipping: $dst ($(( sz / 1024 / 1024 )) MiB)"
      return 0
    fi
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[AirMind] [dry-run] Would download: $dst <- $url"
    return 0
  fi

  mkdir -p "$(dirname "$dst")"
  echo "[AirMind] Downloading: $dst"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -c -x 16 -s 16 -k 16M --summary-interval=5 -d "$(dirname "$dst")" -o "$(basename "$dst")" "$url"
  else
    curl -fL -C - --progress-bar -o "$dst" "$url"
  fi
}

download_iq2() {
  fetch \
    "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
    "models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
    10000000000
  fetch \
    "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf" \
    "models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf" \
    10000000000
}

download_iq4() {
  fetch \
    "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    "models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    18000000000
  local s2_iq2="models/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
  local s2_iq4="models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
  if [[ -f "$s2_iq2" && ! -f "${s2_iq2}.aria2" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "[AirMind] [dry-run] Would hardlink identical Shard 2: $s2_iq4 -> $s2_iq2"
    else
      mkdir -p "$(dirname "$s2_iq4")"
      ln -f "$s2_iq2" "$s2_iq4"
      echo "[AirMind] Hardlinked identical Shard 2 (Engram PLE table): $s2_iq4"
    fi
  else
    fetch \
      "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
      "$s2_iq4" \
      10000000000
  fi
}

download_loop() {
  fetch \
    "https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B/resolve/main/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors" \
    "models/Loop4-HC-v3.0-Qwen4-35B-A3B/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors" \
    30000000
}

case "$MODE" in
  auto)
    RAM_GIB="$(detect_ram_gib)"
    if (( RAM_GIB <= 18 )); then
      echo "[AirMind] Detected ${RAM_GIB} GiB RAM -> installing IQ2_XXS (full-resident) + Loop4-HC v3.0 sidecar..."
      download_iq2
      download_loop
    else
      echo "[AirMind] Detected ${RAM_GIB} GiB RAM -> installing 4-bit IQ4_XS + Loop4-HC v3.0 sidecar..."
      download_iq4
      download_loop
    fi
    ;;
  iq2)
    download_iq2
    download_loop
    ;;
  iq4)
    download_iq4
    download_loop
    ;;
  loop)
    download_loop
    ;;
  all)
    download_iq2
    download_iq4
    download_loop
    ;;
  *)
    echo "Usage: $0 {auto|iq2|iq4|loop|all}"
    exit 1
    ;;
esac

echo "[AirMind] Setup complete! Launch with: ./zig-out/bin/airmind"

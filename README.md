<h1 align="center">Qwen3.8-Flash-Next (FITQ 3.90 bpw) on 2× CMP 170HX (128 GB)</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a> · <code>2× 64 GB</code> CMP 170HX (<code>sm_80</code>, <code>--tp 2 --vision</code>) · TensorFold 1.3.7</sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="https://github.com/Morrowmake/fitq" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/FITQ%20Format-Spec%20%26%20Vectors-D97706?style=for-the-badge" alt="FITQ Format Specification" height="28" /></a>
</p>

<p align="center">
  <img src=".github/sparkdash-qwen38-3p90bpw-2x170hx.webp" alt="Qwen3.8-Flash-Next 3.90 bpw sparkDash Benchmark on 2× CMP 170HX (180 W)" width="100%" />
</p>

Dockerized serving recipe for **[`Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake)** (`114.090 GB`) with the standalone **[`Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake)** drafter (`611.7 MB`) across `2× 64 GB` CMP 170HX (or `2× A100 80 GB`) GPUs using `--tp 2 --vision` and **TensorFold 1.3.7** (`420bd93fbe` + [`patches/`](patches/)).

> **Hardware status:** Hardware testing and tuning cover **NVIDIA Ampere (`sm_80` / `sm_86`)** only. Newer NVIDIA GPUs (`sm_89` / `sm_120` / `sm_121`) and Apple Silicon (`Metal`) are not yet hardware-tested or tuned.

---

## Quick Start

```bash
git clone https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold.git
cd Qwen3.8-Flash-Next-2x170HX-TensorFold
./start.sh
```

On the first run, `./start.sh` automatically runs `./scripts/prepare.sh` to:
1. Build `tensorfold-fitq-vision:420bd93-sm80` from pinned upstream TensorFold (`420bd93fbec9b019e5c3b3f3b317e9169892e963`) + `patches/0001`–`0010` using pinned Zig `0.17.0`, embedded `tp_mailbox.fatbin`, `libtfgrammar.so` (`xgrammar v0.2.8`), and native vision codecs (`libjpeg-turbo 3.1.4.1` + `libwebp 1.6.0`).
2. Download the model and DFlash2 drafter into `$HOME/models/hf/` via resumable `curl` (`HF_TOKEN` is sent if set) and verify `FITQ` magic bytes and pinned SHA-256 checksums.
3. Validate serving flags, launch both `--tp 2` ranks inside one container on `GPU_IDS=0,1` (`256K` window, `16` concurrent slots, dynamic per-request KV ledger, `--vision`, `8 GiB` prompt cache, DFlash2), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

Stop both ranks cleanly with `./stop.sh`. Preview the Docker command without launching via `DRY_RUN=1 ./start.sh`.

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen38-flash-next",
  "messages": [{"role": "user", "content": "Write a Python quicksort in 10 lines."}],
  "max_tokens": 512
}'
```

---

## Requirements

- Linux host with Docker and the NVIDIA Container Toolkit (`--gpus`)
- `2× 64 GB` NVIDIA GPUs (`CMP 170HX` / `A100` / `sm_80`)
- `>= 64 GB` free host RAM for the host-resident 8-bit n-gram table
- `>= 18 GB` free disk under Docker root for the image build + `~115 GB` for checkpoints

---

## Checkpoints, Dynamic KV Ledger & Presets

| Artifact | Size on Disk | GPU VRAM (Weights) | Notes |
|---|---:|---:|---|
| `Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake.fitq` | `114.090 GB` (`106.255 GiB`) | `57.52 GiB` total (`~28.8 GiB` / card) | `3.90 bpw` quantized main-model matrices · `3.94 bpw` all GPU weights · `5.15 bpw` total file (`51.2B`-param 8-bit n-gram table stays in host RAM) |
| `Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake.fitq` | `611.7 MB` | `0.48 GiB` | Standalone `6.00 bpw` drafter (works across all FITQ quant sizes of `Qwen3.8-Flash-Next`) |

- **Dynamic per-request KV ledger (`--tp 2 --vision`):** Uses `~38.2 GiB / card` for weights, runtime, vision tower, and DFlash2, leaving `22.34–23.13 GiB / card` on `64 GB` cards (`~1.53M` total tokens across up to `16` concurrent requests) and automatically expanding to **`39.05 GiB / card`** (`+69%` KV capacity, zero config changes) on `80 GB` unlocked CMP 170HX / A100 cards.
- **No-NCCL `--tp 2` vision (`VISION=1` default):** Rank 0 encodes images with the `int8row` vision tower and sends `BF16` visual embeddings to rank 1 over the TP link without NCCL.

| Preset | Command | Notes |
|---|---|---|
| **Default (`--tp 2 --vision`, `16 × 256K`)** | `./start.sh` | Dynamic KV ledger, `8 GiB` prompt cache, DFlash2 |
| **High-RAM concurrent long-context** | `PROMPT_CACHE_GIB=auto ./start.sh restart` | Scales host prompt cache from available RAM (`8–128 GiB`) to avoid evictions under concurrent `100K+` sessions |
| **Cold-prefill benchmarking** | `PROMPT_CACHE_GIB=0 ./start.sh restart` | Disables host-RAM prompt-cache copies during prefill |
| **Text-only (`VISION=0`)** | `VISION=0 ./start.sh restart` | Skips vision tower |
| **Drafting OFF (`DRAFTS=0`)** | `DRAFTS=0 ./start.sh restart` | Passes `--no-drafts` |

---

## Performance (`2× CMP 170HX --tp 2`, `180 W`, TensorFold 1.3.7)

Benchmarked on `2× CMP 170HX` (`64 GB` HBM2e each) power-capped at `180 W` TDP per card over PCIe Gen2×16 P2P with embedded `tp_mailbox.fatbin`.

### `sparkDash DecodeBench` (`--tp 2 --vision --context 262144 --parallel 16 --no-thinking`, `BF16` KV, `temp=0.7`, `top_k=20`, `400` tokens/stream, DFlash2)
3-run median across `279 / 279` streams OK (`0` failures; `0` reasoning tokens, `100%` direct output, `78.17%` median DFlash2 accept):

| Concurrency | Prose — Aggregate *(Mean / user)* | Code — Aggregate *(Mean / user)* | Structured — Aggregate *(Mean / user)* |
|---:|---:|---:|---:|
| `1` | `240.1 tok/s` *(240.1)* | `345.5 tok/s` *(345.5)* | `445.4 tok/s` *(445.4)* |
| `2` | `333.7 tok/s` *(174.7)* | `506.5 tok/s` *(263.0)* | `705.0 tok/s` *(361.2)* |
| `4` | `459.2 tok/s` *(126.1)* | `629.5 tok/s` *(176.0)* | `1,002.8 tok/s` *(257.6)* |
| `8` | `630.0 tok/s` *(88.9)* | `778.1 tok/s` *(118.0)* | `1,371.6 tok/s` *(179.8)* |
| `16` | `754.8 tok/s` *(55.3)* | `868.8 tok/s` *(67.7)* | `1,524.5 tok/s` *(102.1)* |

### `sparkDash PrefillBench` (`--context 262144 --parallel 1 --prompt-cache-gib 0`, `1u`)

| Context | Actual Prompt Tokens | Prefill Speed (tok/s) | Median TTFT |
|---|---:|---:|---:|
| `4K` | `4,135` | `7,178.2` | `0.63 s` |
| `8K` | `8,225` | `7,002.2` | `1.23 s` |
| `16K` | `16,423` | `7,152.4` | `2.35 s` |
| `32K` | `32,808` | `7,114.0` | `4.67 s` |
| `64K` | `65,573` | `7,000.2` | `9.42 s` |
| `128K` | `131,109` | `6,792.8` | `19.36 s` |

### Additional Concurrent Prefill & Drafting-OFF Baselines (`2K / 16K / 32K / 128K`)

| Prompt Length | `1u` Prefill (tok/s) | `1u` TTFT | `4u` Aggregate (tok/s) | `8u` Aggregate (tok/s) | `16u` Aggregate (tok/s) |
|---|---:|---:|---:|---:|---:|
| `2K` | `4,660` | `0.41 s` | `6,560` | `6,633` | `6,796` |
| `16K` | `6,696` | `2.45 s` | `6,908` | `6,853` | `6,818` |
| `32K` | `6,651` | `4.997 s` | `6,968` *(peak `6,981`)* | `6,943` | `6,942` |
| `128K` | `6,625` | `19.33 s` | — | — | — |

| Mode (`2× CMP 170HX --tp 2`, `180 W`, P2P ON) | `1u` Decode (tok/s) | `4u` Decode (tok/s) | `8u` Decode (tok/s) | `16u` Decode (tok/s) |
|---|---:|---:|---:|---:|
| Drafting OFF (`--no-drafts`) | `107.7` *(cli `107.2`)* | `333.3` *(cli `331.8`)* | `527.0` *(cli `522.0`)* | `764.3` *(cli `759.7`)* |
| DFlash2 (`6.00 bpw`, `0.48 GiB` VRAM) | `252.1` *(cli `251.0`)* | `499.4` *(cli `394.2`)* | `720.7` *(cli `538.6`)* | `1,062.2` *(cli `797.9`)* |

### Checks & Verification
- **Parity:** `23 / 23` `--tp 2` parity tests PASS (`164 / 164` greedy replies bit-identical across drafting OFF vs DFlash2, solo vs concurrent, and `2K / 16K / 32K / 128K`; planted control caught).
- **Long-context (`100K / 150K / 200K`):** `100%` needle recall at all three lengths; cached multi-turn TTFT speedups of `15.1×` (`100K`), `7.4×` (`150K`), and `13.1×` (`200K`); `85.9 tok/s` (OFF) / `91.5 tok/s` (cached DFlash2) at `200K`; peak VRAM `41.21 GiB / 64 GiB` per card.
- **Vision on `--tp 2` (`--vision`):** Verified on real PNG inputs without NCCL (`38.18 GiB` peak VRAM on rank 0 with DFlash2, `100%` bit-identical replies OFF vs DFlash2).
- **Shutdown:** `10 / 10` clean `SIGTERM` exits (`rc=0`).

<details>
<summary><b>Community Measurements: FF-Unlocked CMP 170HX (<code>64 GiB</code> 8-FBP &amp; <code>80 GiB</code> 10-FBP, <code>122–128 SM</code>, PCIe Gen3×16 PIX, <code>180 W</code> &amp; <code>250 W</code>)</b></summary>

Measured with `DFlash2` ON, `T=0`, `enable_thinking=false`, `400`-tok cap (`PROMPT_CACHE_GIB=0` for cold prefill) over single-switch PCIe Gen3×16 `PIX` direct P2P (`tp_mailbox.fatbin` verified byte-for-byte):
- **`2× 64 GiB` (8-FBP):** `128 SM + 126 SM` (`254` live SMs, `23.13 GiB/card` auto KV ledger)
- **`2× 80 GiB` (10-FBP):** `122 SM + 124 SM` (`246` live SMs, `39.05 GiB/card` auto KV ledger)

| Workload | `2×64G` `180 W` | `2×64G` `250 W` | `2×80G` `180 W` | `2×80G` `250 W` |
|---|---:|---:|---:|---:|
| **Decode `1u`** · struct / code / prose (agg tok/s) | `465 / 403 / 255` | `499 / 415 / 257` | **`534 / 442 / 275`** | **`534 / 444 / 276`** |
| **Decode `8u`** · struct / code / prose (agg tok/s) | `1,605 / 1,023 / 846` | `1,638 / 1,028 / 849` | `1,689 / 1,065 / 885` | **`1,729 / 1,105 / 901`** |
| **Decode `16u`** · struct / code / prose (agg tok/s) | `2,019 / 1,381 / 1,175` | `2,065 / 1,382 / 1,190` | `2,110 / 1,415 / 1,228` | **`2,165 / 1,482 / 1,268`** |
| **Cold prefill `1u`** · `4K → 128K` (tok/s) | `8,966 → 8,836` | `9,816 → 10,237` | `8,571 → 8,678` | **`9,992 → 10,519`** (`12.45 s` @ 128K) |
| **Cold prefill `32K`** · `2u / 4u / 8u` (agg tok/s) | `9,245 / 9,067 / 9,340` | `11,000 / 10,946 / 10,930` | `9,119 / 9,106 / 9,114` | **`11,260 / 11,199 / 11,223`** |

- **HBM2e FBP scaling:** `2× 80 GiB` (10-FBP, `+25%` HBM2e bandwidth) at `180 W` beats `2× 64 GiB` (8-FBP) at `250 W` on every decode concurrency while drawing `140 W` less.
- **Mixed-SM TP2 note:** Pair cards with matched FBP counts and similar sustained `SM × clock` at your power cap, and keep `CUDA_DEVICE_ORDER=PCI_BUS_ID` (default in `start.sh`) so `GPU_IDS` matches `nvidia-smi`.
- **Verification on `2× 64 GiB` (`180 W`):** `15 / 15` needle recall (`8K–200K` × `10/50/90%`), `2 / 2` `--tp 2 --vision` PNG checks, `T=0` determinism & streaming parity PASS, `0` invalid tool calls across `1,281` agent tool invocations.

</details>

---

## Configuration & Environment Overrides

All settings live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `GPU_IDS` | `0,1` | Two comma-separated host GPU indices for `--tp 2` |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | Passed into container so `GPU_IDS` matches `nvidia-smi` on mixed-SM unlocked rigs |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `MASTER_PORT` | `29551` | Internal loopback TCP port for rank 0 ↔ rank 1 coordination |
| `CONTEXT` / `PARALLEL` | `262144` / `16` | Window length and concurrent stream slots |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `VISION` / `VISION_URLS` | `1` / `0` | Enable vision tower (`--vision`, `--vision-urls`) |
| `PROMPT_CACHE_GIB` | `8` | Host-RAM prompt cache budget in GiB (`0` disables, `auto` scales `8–128 GiB` from host RAM) |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | Per-GPU VRAM reserve in GiB |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — `0001`–`0007` bit-exact upstream patches + `0008`–`0010` FITQ, `--kv-cache int8`, and gated kernel patches
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).

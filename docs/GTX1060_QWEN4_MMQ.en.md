[Русский](GTX1060_QWEN4_MMQ.md) · **English**

# Qwen4-35B-A3B on a GTX 1060 6 GB (`sm_61`): 2× Faster Prefill & Setup Guide

A short write-up on running the 35B MoE model **Qwen4-35B-A3B (`AD-IQ2_XXS`, 128K context)** on an old **GTX 1060 6 GB** paired with an **Intel Xeon E5649 (SSE4.2 only, no AVX/AVX2)** and **17 GiB RAM**, reaching **up to 380 tok/s prefill** and **27–29 tok/s warm decode** (and **42–45 tok/s** on incremental turns at 80K–90K context).

---

## Part 1. What sped it up and why (short article)

### Hardware & baseline bottleneck
- **GPU:** NVIDIA GeForce GTX 1060 6 GB (`6144 MiB`, Pascal `sm_61`, driver `580.196.11`, CUDA `12.9`). No Tensor Cores, but hardware integer **`__dp4a`** is supported.
- **PCIe:** `3.2 GB/s` H2D bandwidth (`x8` link width on an `x16`-capable card).
- **CPU:** Intel Xeon E5649 @ 2.53 GHz (6 cores / 12 threads, **SSE4.2 only** — no AVX/AVX2/FMA).
- **RAM:** 17 GiB.
- **Model:** `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS` (`--max-context 131072`). Less than half of the routed experts fit in 6 GB VRAM (**3,978 / 10,496** stock); the rest stay in pinned RAM.

With the stock `strata-poly` binary, prompt ingestion capped at **191.5 tok/s** around 9K tokens and dropped to **83–90 tok/s** on short prompts (`<1K` tokens).

Three things caused this:
1. **The `by_blas()` path on Pascal without MMQ.** Prebuilt `strata-poly` binaries are compiled without `STRATA_POLY_MMQ`. On `sm_61` (no Tensor Cores), `by_blas()` dequantizes matrices to FP16 per layer and dispatches them individually via `cublasGemmEx`.
2. **Short prefills spilling to the old CPU.** Without `--cpu-share 0`, short prompts sent cold experts to the Xeon E5649 (`dot_generic` SSE4.2 scalar path).
3. **Tight 6 GB VRAM budget for experts.** Only 38% of experts (`3,978 / 10,496`) fit on the GPU by default.

### What we tested and measured

All benchmarks used the exact same deterministic prompt (finding `ALERT_CODE=DELTA-7492-XK9` in a 180-line log, `8,993` tokens, `reused=0`, `temperature=0`, `seed=42`, `reasoning_effort=none`, streaming):

| Config | Load time | Experts in VRAM | Prefill ~570 tok | Prefill ~9K tok | Prefill ~25K tok | Decode (warm) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline** (stock + `--basinkv`) | ~69 s | 3,978 | *(~83–90)* | **191.5 tok/s** (`46.96 s`) | *(~155–162)* | 16.4 tok/s (1st run) |
| **A1** (stock + `--stage-ring 1 --stage-next 1 --stage-ahead 512 --cpu-share 0`) | 42 s | 3,979 | — | **192.0 tok/s** | — | 11.0 tok/s |
| **A2** (stock + `--kv q4_0 --dense-requant q4_k`, no `basinkv`) | 148 s | 4,318 | — | **191.8 tok/s** | — | 12.0 tok/s |
| **B1** (`MMQ=ON` + baseline flags) | 28 s | 3,998 | — | **369.8 tok/s** | — | 10.9 tok/s (1st run) |
| **B3** (`MMQ=ON` + `--kv q4_0 --kv-block-cache 2048 --stage-ring 1`) | 25 s | 3,818 | — | **339.1 tok/s** | — | 7.2 tok/s (1st run) |
| **B4** (`MMQ=ON` + `--basinkv --stage-ring 1 --stage-ahead 512 --cpu-share 0`) | 35 s | 3,998 | **198.6 tok/s** | **339.8–347.8 tok/s** | — | **23.4 tok/s** |
| **B5** (`MMQ=ON` + `--basinkv --stage-ahead 512 --cpu-share 0`) | 30–62 s | 3,997 | **177.2 tok/s** | **356.5 tok/s** | **315.5 tok/s** *(+91 append: 42.9)* | **26.7–27.6 tok/s** |
| **B6** (`MMQ=ON` + `--basinkv --dense-requant q4_k --stage-ahead 512 --cpu-share 0`) | 146–152 s | **4,459** | **187.6 tok/s** | **378.3–380.0 tok/s** (`23.66 s`) | — | **29.2 tok/s** (`hit 0.960`) |

> In real multi-turn chat logs at **83K–91K context** (with **B6**, `+53..63` new prompt tokens per turn), decode sustains **42.4–45.1 tok/s** (`146/147` draft tokens accepted).

### Key takeaways
1. **Building with `-DSTRATA_POLY_MMQ=ON`** enables Pascal `DP4A` MMQ kernels (`ggml_cuda_mmq_get_config_pascal_dp4a`) and delivers an immediate **~2× prefill speedup** (`191.5 → 369.8–380.0 tok/s`). Without rebuilding, flag tweaks alone could not move prefill past ~192 tok/s (A1 and A2).
2. **`--stage-ahead 512 --cpu-share 0`** keeps cold experts off the slow SSE4.2 CPU on short prompts (`<1K` tokens), raising short prefill from ~83–90 to **177–199 tok/s**.
3. **`--dense-requant q4_k`** requantizes dense weights on startup, freeing **386.8 MiB VRAM** and fitting **+461 more experts** on GPU (`3,998 → 4,459 / 10,496`). That pushes prefill to **380.0 tok/s** and warm decode to **29.2 tok/s**, at the cost of a longer startup (~146–152 s vs ~30–60 s).
4. **What did NOT help on 6 GB VRAM:** `--stage-ring 1` / `--stage-next 1` (extra staging buffer eats VRAM and hurts `hit_rate`) and replacing `--basinkv` with `--kv q4_0 --kv-block-cache 2048` (fewer experts in VRAM and slower decode).
5. **Which profile to pick:**
   - **B6** — maximum runtime speed (best when running persistently as a `systemd` service).
   - **B5** (omit `--dense-requant q4_k`) — fast startup (~30–60 s) with slightly lower throughput (`356.5 tok/s` prefill, `27.6 tok/s` decode).
   - If the GPU sits in a PCIe x8 slot (`3.2 GB/s` here), moving it to a full **x16** slot leaves further headroom for cold expert streaming.

---

## Part 2. Step-by-step setup (reproducing this exact setup)

### 1. Prerequisites
- Linux (tested on Debian 12, `gcc 12.2`, `cmake 3.25.1`).
- **CUDA Toolkit 12.x** (`12.9` at `/usr/local/cuda-12.9` was used here). CUDA 13 **cannot** compile for `sm_61`.
- Cloned repo with `terminal/.venv` set up (via `./setup.sh`), plus your downloaded GGUF pack and `expert-profile.txt`.

### 2. Build `strata-poly` with MMQ/DP4A for `sm_61`

Use the included [`tools/build_sm61_mmq.sh`](../tools/build_sm61_mmq.sh) script:

```bash
git clone https://github.com/belka3388/PolyStrata.git
cd PolyStrata

# Build with -DSTRATA_POLY_MMQ=ON and install to terminal/engine-poly/strata-poly
# (backs up the previous binary to strata-poly.orig automatically)
./tools/build_sm61_mmq.sh --install
```

If CUDA is in a custom location, pass `--nvcc /path/to/nvcc`. Omit `--install` if you only want to compile into `/tmp/poly-build-mmq` without replacing the active binary.

### 3. Configure the launch JSON (B6 profile)

Copy the template [`terminal/examples/strata-qwen4-gtx1060-b6.json`](../terminal/examples/strata-qwen4-gtx1060-b6.json) into `terminal/`:

```bash
cp terminal/examples/strata-qwen4-gtx1060-b6.json terminal/strata-qwen4-ud-iq2_xs.json
```

Edit `terminal/strata-qwen4-ud-iq2_xs.json` with your actual paths:
- `"exe"`: path to `terminal/engine-poly/strata-poly`
- `--model`: path to the first GGUF shard (`...-00001-of-00002.gguf`)
- `--expert-profile`: path to `expert-profile.txt`
- `"tokenizer"`, `"cwd"`, `"log"`
- `"lib_dirs"`: `bin` and `lib64` of your CUDA 12.x install
- `"host"`: keep `"127.0.0.1"` (only expose `"0.0.0.0"` on a trusted LAN with `--api-key`)

Key **B6** flags already included in the template:
- `--max-context 131072 --tail-skip 4`
- `--basinkv --basinkv-kv-quant wht_int4 --basinkv-index sphere`
- `--dense-requant q4_k` *(remove this flag for faster **B5** startup)*
- `--vram-pool --vram-reserve-mib 256 --ple-direct`
- `--threads 10 --window 4` *(adjust `--threads` for your CPU)*
- `--stage-ahead 512 --cpu-share 0`

### 4. Launch script & `systemd` unit

Create `terminal/run-qwen4-ud-iq2_xs.sh`:

```sh
#!/bin/sh
cd "/root/PolyStrata/terminal"
exec "/root/PolyStrata/terminal/.venv/bin/python" "/root/PolyStrata/terminal/serve/server.py" \
  "--engine" "strata" \
  "--config" "/root/PolyStrata/terminal/strata-qwen4-ud-iq2_xs.json" \
  "--port" "8888"
```

```bash
chmod +x /root/PolyStrata/terminal/run-qwen4-ud-iq2_xs.sh
```

Create `/etc/systemd/system/qwen4.service`:

```ini
[Unit]
Description=Qwen4 Startup Script
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=/root/PolyStrata/terminal
ExecStart=/root/PolyStrata/terminal/run-qwen4-ud-iq2_xs.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and start it:

```bash
systemctl daemon-reload
systemctl enable --now qwen4.service
```

### 5. Verify after startup

Startup with `--dense-requant q4_k` takes ~2.5 minutes (`~146–152 s`). Check readiness:

```bash
curl -s http://127.0.0.1:8888/health
```

Confirm `"loaded": true`, and check your engine log for:
- `dense requant (q4_k): 382 tensors requantized, saved 386.8 MiB VRAM`
- `loaded in ... s; 4459 of 10496 routed experts in VRAM`
- `ready for requests (context 131072)`

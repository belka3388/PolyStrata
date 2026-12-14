[Русский](README.md) · **English**

# PolyStrata — Running Qwen4-35B-A3B on a GTX 1060 6 GB (`sm_61`)

Fork of [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) with a build script, config template, and setup guide for older **NVIDIA Pascal (`sm_61`)** cards, measured on a **GTX 1060 6 GB**.

On a single **GTX 1060 6 GB** + an old **Xeon E5649 (SSE4.2 only, no AVX/AVX2)** + **17 GiB RAM**, **Qwen4-35B-A3B (`AD-IQ2_XXS`, 128K context)** runs at:
- **Prefill:** **~380 tok/s** at ~9K tokens (`23.7 s` vs `47.0 s` stock — **2× faster**), **315 tok/s** at ~25K, **187 tok/s** on short ~570-token prompts
- **Decode:** **27–29 tok/s** warm, and **42–45 tok/s** on incremental turns at **80K–90K context**
- **VRAM expert cache:** **4,459 / 10,496** routed experts in 6 GB (`--dense-requant q4_k` frees `386.8 MiB`)

> Why this works: stock releases ship without `STRATA_POLY_MMQ`, so on `sm_61` prefill falls back to `by_blas()` (FP16 dequantization + `cublasGemmEx`). Building with `-DSTRATA_POLY_MMQ=ON` on CUDA 12.x enables Pascal hardware `DP4A` kernels, while `--stage-ahead 512 --cpu-share 0` and `--dense-requant q4_k` avoid offloading to the slow SSE4.2 CPU and fit more experts into 6 GB VRAM.

---

## Quick start (GTX 1060 setup)

1. **Build `strata-poly` with MMQ/DP4A** (requires CUDA 12.x; CUDA 13 dropped `sm_61`):
   ```bash
   ./tools/build_sm61_mmq.sh --install
   ```
2. **Copy the B6 config template** from [`terminal/examples/strata-qwen4-gtx1060-b6.json`](terminal/examples/strata-qwen4-gtx1060-b6.json) and fill in your paths to the GGUF, tokenizer, and `expert-profile.txt`.
3. **Start the server** (directly via `terminal/serve/server.py` or as a `systemd` service).

---

## Files in this fork

- **Case study, benchmarks & full step-by-step guide (including `systemd`):** [`docs/GTX1060_QWEN4_MMQ.en.md`](docs/GTX1060_QWEN4_MMQ.en.md)
- **Build script (`sm_61` + `STRATA_POLY_MMQ=ON`):** [`tools/build_sm61_mmq.sh`](tools/build_sm61_mmq.sh)
- **Working config template (B6 profile):** [`terminal/examples/strata-qwen4-gtx1060-b6.json`](terminal/examples/strata-qwen4-gtx1060-b6.json)
- **Upstream PolyStrata docs:** [`docs/OLDER_GPUS.md`](docs/OLDER_GPUS.md), [`docs/INSTALL.md`](docs/INSTALL.md), [`docs/models/qwen4.md`](docs/models/qwen4.md)

# TretiStrata (`sm_61` Pascal + Non-AVX `SSE4.2` Edition)

**TretiStrata** is a community-tuned fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) specifically built and benchmarked for **older NVIDIA Pascal GPUs (8 GB VRAM, `sm_61`) paired with legacy non-AVX / SSE4.2 CPUs (e.g., Intel Xeon Westmere X5670 / Nehalem / Ivy Bridge without AVX2)** and **Windows WSL2 / WDDM Docker**.

## Who Benefits Most?

- **NVIDIA Pascal GPUs (`sm_61`):** GTX 1080 (8 GB), GTX 1080 Ti (11 GB), GTX 1070 (8 GB), GTX 1060 (6 GB), Tesla P40 (24 GB).
- **Non-AVX / SSE4.2 CPUs:** Intel Xeon X5670/X5690 (Westmere), Core i7-9xx (Nehalem), older Pentiums/Xeons where AVX2-compiled engines crash with `SIGILL` and CPU MoE execution runs at only `~0.2 GB/s`.
- **Windows WSL2 / WDDM CUDA Users:** Systems where NVIDIA's WDDM virtual GPU driver caps total `cudaHostRegister` pinned memory at ~1 GiB (causing upstream Strata's 2 GiB step-down loop to pin `0.00 GiB` and fall back 100% to slow CPU MoE execution).

## Key Patches & Upgrades in TretiStrata

1. **Opt-in Pageable PCIe Expert Streaming (`STRATA_PCIE_PAGEABLE=1|2`) + Sub-2 GiB WDDM Pin Step-Down** (`engine/include/strata/core/expert_source.hpp`, `engine/src/core/expert_source.cpp`):
   - **Default (`0`):** 100% identical to upstream Strata — zero impact on modern AVX2 / native Linux / Ampere / Ada / Blackwell hardware.
   - **`STRATA_PCIE_PAGEABLE=1`:** Allows RAM-resident (`FileExpertSource`) experts to stream over PCIe DMA (`--pcie-mode dma`, `cudaMemcpyAsync`) even when WSL2/WDDM refuses multi-GiB `cudaHostRegister`, keeping WDDM's ~1 GiB pin pool free for verifier mapped staging.
   - **`STRATA_PCIE_PAGEABLE=2`:** Streams **all** decode misses (RAM-resident + file-tier) over PCIe DMA to the GPU (`0.01–0.02` CPU experts/layer instead of `6.5+`), completely bypassing `0.2 GB/s` SSE4.2 CPU MoE bottlenecks.
   - **Sub-2 GiB Pin Step-Down:** When `STRATA_PCIE_PAGEABLE=0`, steps down from `2 GiB` to `512 MiB` instead of giving up immediately at `0.00 GiB`.
2. **Pascal `sm_61`-Only Linker Fix** (`engine/src/kernels/cuda/dense_i8_tc.cu:6755`, matching upstream PR `#10678`):
   - Removes the host/device pass mismatch on `#if !defined(__HIPCC__) && STRATA_DENSE_I8_SM80` so `sm_61`-only builds link cleanly.
3. **Pure Non-AVX `SSE4.2` + `sm_61` Docker Build & Zero-Copy Qwen4 Prep** (`tools/docker/Dockerfile.tretistrata-sm61-sse42`, `tools/docker/tretistrata-prepare-qwen4.sh`):
   - Compiles with `-DCMAKE_CUDA_ARCHITECTURES=61-real;61-virtual -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_ISA_FLOOR=none -DSTRATA_OWN_CPU_QUANT=OFF -DSTRATA_GEOMETRY=q4_lite -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'`.
   - Zero weight duplication (`~76.9 MB` pack map) + compact `q4_0` MTP drafter (`-400 MB` VRAM, `544 MiB` total).

## Same-Day ABBA Benchmarks (GTX 1080 8 GB + Xeon X5670 SSE4.2, WSL2 CUDA 12.9)

Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.7 GB PLE), `--kv k8v4`, `--max-context 32768`, `--mtp /data/direct/mtp-q4`, `--spec 3`, `--pcie-mode dma`, `--pcie-frac 1.0`, `--resident-experts`, native ext4 Docker volume on Fanxiang S880 NVMe (WSL2 cap `12 GB RAM`, `4 vCPU`).

### 1. Full ABBA Run (Default 4 GiB RAM Headroom -> ~4.2 GiB RAM Experts)

| Arm | `STRATA_PCIE_PAGEABLE` | Decode (tok/s) | Speedup | Prefill (tok/s) | Verify Pool (ms/round) | PCIe Experts/Layer | CPU Experts/Layer |
|---|---|---|---|---|---|---|---|
| **A1 (Baseline)** | `0` | 2.19 | 1.00× | 4.06 | 1,077.2 | 0.00 | 6.52 |
| **B1 (RAM Pageable)** | `1` | 3.19 | **+45.0%** | 4.61 | 733.6 | 4.23 | 2.58 |
| **B2 (All Pageable)** | `2` | **3.60** | **+63.6%** | 4.53 | **615.2** | **6.79** | **0.02** |
| **B3 (All + `IO_PF=1`)** | `2` | 3.35 | +52.3% | **18.96 (+4.4×)** | 624.8 | 6.60 | 0.01 |
| **A2 (Baseline Repeat)** | `0` | 2.21 | 1.00× | 4.60 | 1,072.3 | 0.00 | 6.51 |

### 2. Low-Headroom RAM-Complement A/B (`STRATA_RESIDENT_HEADROOM_GIB=1.2` -> ~7.2 GiB RAM Experts)

| Arm | `STRATA_PCIE_PAGEABLE` | Decode (tok/s) | Speedup | Prefill (tok/s) | Verify Pool (ms/round) | MTP Accept |
|---|---|---|---|---|---|---|
| **Baseline (`p=0`)** | `0` | 2.71 | 1.00× | 12.59 | 865.9 | 81.9% |
| **TretiStrata (`p=2`)** | `2` | **4.45** | **+64.2%** | **18.08 (+43.6%)** | **287.6 (3.01× faster!)** | **92.6%** |

> **Honest Tradeoff / Native vs. WSL2 Note:** Inside WSL2 Docker (`12 GB` RAM cap), ~1.8 GiB of experts still spill to file reads (`~180 ms/round`). On native Linux or with a `16+ GB` WSL2 memory cap (so all 9.0 GiB experts fit in RAM with zero file reads), the measured `~107 ms/round` PCIe+GPU time translates to **~12–16 tok/s**. On Windows native without Docker, `llama.cpp --moe-cache-fit` (16.87 tok/s) and Ollama `0.40.25` + `LLAMA_ARG_MOE_CACHE_FIT=1` (13.00 tok/s) avoid WDDM/WSL2 virtualization overhead entirely, while **TretiStrata** shines for **32K–64K context**, **Strata `.strata` packs**, **MTP-3 (92.6% accept)**, and **Linux/WSL2 Pascal + non-AVX systems**.

## Quick Build & Run

```bash
# 1. Build Pascal sm_61 + non-AVX SSE4.2 Docker image
docker build -t tretistrata:sm61-sse42 \
  -f tools/docker/Dockerfile.tretistrata-sm61-sse42 .

# 2. Prepare zero-copy Qwen4 pack (~77 MB) + compact q4_0 MTP (-400 MB VRAM)
docker run --rm \
  -v /path/to/Qwen4-35B-A3B-GSQ-RCO:/models:ro \
  -v /path/to/tretistrata-data:/data \
  tretistrata:sm61-sse42 /opt/strata/tretistrata-prepare-qwen4.sh /models /data/direct

# 3. Run OpenAI-compatible server on :8080 (with STRATA_PCIE_PAGEABLE=2 for WSL2/non-AVX)
# See tools/docker/ and ANLEITUNG_TRETISTRATA.md for full flags.
```

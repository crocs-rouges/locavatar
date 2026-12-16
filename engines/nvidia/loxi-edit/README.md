# Loxi-Edit Pure C++/CUDA Native Engine (Real-Time Video Character Swap)

Standalone pure **C++20 / CUDA 12.8** native streaming video character-replacement engine for [`Soul-AILab/Loxi-Edit`](https://github.com/Soul-AILab/Loxi-Edit) — zero Python, zero PyTorch/LibTorch, zero vLLM, and zero `lightx2v_kernel` at inference time.

## Architecture Highlights

- **Dual-Stage 1.3B FP8 E4M3 DiT (`high_noise_model` + `low_noise_model`)**:
  - 360 FP8 E4M3 `cuBLASLt` GEMMs across both stages with fused QKV, precomputed 4-step timestep embeddings, and exact lossless compressed cross-attention K/V caches (`28` unique tokens + `1` weighted pad token with `+ln(484)` softmax logit bias — `52.1 dB` / 1-ULP exact vs full 512 tokens, fused with `RMSNorm(ca_q)` + FP8 `absmax`, zero text encoder needed at runtime).
  - Auto-fallback `cuBLASLt` epilogue (`sm_120` RTX 5090 & `sm_89` RTX 4090 compatible).
  - Register-resident single-pass `uint4` (128-bit / 8-BF16) fused LayerNorm/RMSNorm/Modulation/RoPE/bias kernels.
- **Zero-Transpose Pure C++ SageAttention INT8**:
  - Reuses the shared NHD `[S, H, 128]` INT8 SageAttention CUDA kernels from `engines/nvidia/vidu-s3/third_party/sage-attention/` paired with a custom 100%-coalesced `uint4` shared-memory-tiled `quant_v_int8_nhd` kernel (with `--no-sage` BF16 FlashAttention-2 fallback).
- **Stage-Local Shared KV Cache + Fused Zero-Double-Copy Steady Shift & RoPE**:
  - Exploits Loxi-Edit's Stage-Local Forcing structure (steps 0↔1 and 2↔3 share tail frames while preserving separate 2-frame initial sinks), saving **~3.3 GiB VRAM** and fusing steady-state K/V shift + sink select + RoPE into a single concurrent 2-branch `uint4` kernel (captured into steady-state `cudaGraph` for `cid >= 5`).
- **Native cuDNN 9 NDHWC Causal Wan2.1 3D VAE (`Wan21Vae`)**:
  - Auto-detects full 96-channel (`wan21_vae_bf16.safetensors`) or 24-channel pruned (`lightvaew2_1_bf16.safetensors`) weights per encoder/decoder.
  - Default **`LightEnc (24-ch) + FullDec (96-ch)`** hybrid mode preserves razor-sharp facial/glasses/detail fidelity identical to full BF16 while cutting encode latency from `63.8 ms → 12.7 ms`.
- **2-Stream Async Pipeline Overlap**:
  - High-priority `dit_stream` overlaps with `vae_stream` using pre-uploaded GPU noise buffers and `cudaHostRegister` pinned input frames.

## Measured Performance (Single RTX 5090, 125 frames / 5.2s video)

| Engine / Config | Resolution | VAE `(Enc, Dec)` | Steady FPS | E2E FPS | 4f Chunk | Peak VRAM | Parity vs BF16 |
|---|---|---:|---:|---:|---:|---:|---|
| Official PyTorch BF16 (1 GPU) | `480×832` | `(96, 96)` | `4.77 fps` | `4.77 fps` | `838.4 ms` | `22.61 GiB` | Reference |
| **Native C++/CUDA FP8 + Sage INT8** | **`480×832`** | `(96, 96)` | **`13.32 fps`** | `12.47 fps` | `300.3 ms` | **`16.69 GiB`** | `DiT SNR 17.0–18.1 dB` / `PSNR 24.4–26.1 dB` |
| **Native C++/CUDA FP8 + Sage INT8** | **`480×832` / `832×480`** | `(24, 96)` | **`15.3–16.3 fps`** | `14.7–14.8 fps` | `246–261 ms` | **`15.99 GiB`** | Visually identical (#1 Full 96-ch Dec fidelity) |
| **Native C++/CUDA FP8 + Sage INT8** | **`480×832`** | `(24, 24)` | **`20.66 fps`** | `19.79 fps` | `193.6 ms` | **`12.18 GiB`** | Native 480p fast mode (Light 24-ch Dec) |
| **Native C++/CUDA FP8 + Sage INT8 (Route A)** | **`480×832` (`384×672`→`480×832` CAS)** | `(24, 96)` | **`24.58 fps`** | **`23.88 fps`** | **`162.7 ms`** | **`11.51 GiB`** | **Real-time `>24 FPS` 480p (Full 96-ch Dec + CUDA Graph + GPU Bicubic+CAS; preserves fine occluders)** |
| **Native C++/CUDA FP8 + Sage INT8** | **`384×672`** | `(24, 96)` | **`23.27 fps`** | `22.67 fps` | `171.9 ms` | **`11.35 GiB`** | Native 384p HD (Full 96-ch Dec) |
| **Native C++/CUDA FP8 + Sage INT8** | **`320×576`** | `(24, 96)` | **`33.88 fps`** | `32.83 fps` | `118.1 ms` | **`9.62 GiB`** | Ultra-fast `>33 FPS` real-time (Full 96-ch Dec) |

> **Quantization note (why FP8 E4M3 is preferred over W4A4 NVFP4 on Loxi-Edit 1.3B)**: Calibrated mixed-precision SM120 NVFP4 (`H16 + Four-Over-Six + SVDQuant-r32`) was evaluated on `self_attn.qkv`, `ffn.0`, and `ffn.2` (262k calibrated tokens/layer). On this compact `dim=1536` 1.3B DiT, FP8 GEMMs are already fast enough that W4A4+SVDQuant-r32 only saved `5.5 ms/chunk` (`+3%`) while 4-bit activation quantization dropped parity SNR by `~6.7 dB` (`17.4→10.7 dB`) and introduced visible ghosting/bleaching on high-contrast 2D anime and `LightDec`. The lossless Full-FP8 optimizations above (`quant_v_int8_nhd` + exact 29-token Cross-Attention + fused KV shift/RoPE) achieve a larger speedup (`-6.0 ms/chunk`) with **zero quality loss** on both RTX 5090 and RTX 4090.

## 1. Export Pre-Quantized FP8 + Pure Safetensors Pack (`2.83 GiB`)

Download upstream weights from [`Soul-AILab/Loxi-Edit`](https://huggingface.co/Soul-AILab/Loxi-Edit) and optional fast encoder [`lightvaew2_1.safetensors`](https://huggingface.co/lightx2v/Autoencoders), then run:

```bash
python engines/nvidia/loxi-edit/export_fp8.py \
  --loxi-dir /path/to/Loxi-Edit-weights \
  --replace-npz /path/to/Loxi-Edit/replace.npz \
  --light-vae /path/to/lightvaew2_1.safetensors \
  --out-dir /path/to/Loxi-Edit-FP8
```

This writes 4 standalone `.safetensors` files:
- `loxi_high_fp8_e4m3.safetensors` (`1.29 GiB`)
- `loxi_low_fp8_e4m3.safetensors` (`1.29 GiB`)
- `wan21_vae_bf16.safetensors` (`242 MB`, 96-ch full Wan2.1 causal 3D VAE)
- `lightvaew2_1_bf16.safetensors` (`15 MB`, 24-ch fast causal 3D VAE encoder)

## 2. Build Native Binary

For **RTX 5090 (`sm_120`)** (or pass `-DCMAKE_CUDA_ARCHITECTURES=89` for **RTX 4090 (`sm_89`)**):

```bash
cmake -S engines/nvidia/loxi-edit/native -B build-loxi-sm120 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-loxi-sm120 --target loxi_native -j "$(nproc)"
```

## 3. CLI Usage

```bash
./build-loxi-sm120/bin/loxi_native \
  --high /path/to/Loxi-Edit-FP8/loxi_high_fp8_e4m3.safetensors \
  --low  /path/to/Loxi-Edit-FP8/loxi_low_fp8_e4m3.safetensors \
  --vae-enc /path/to/Loxi-Edit-FP8/lightvaew2_1_bf16.safetensors \
  --vae-dec /path/to/Loxi-Edit-FP8/wan21_vae_bf16.safetensors \
  --input-video driving.mp4 \
  --ref-image target_person.png \
  --width 384 --height 672 --max-frames 125 \
  --out-mp4 swapped.mp4
```

Key flags:
- `--vae <path>`: use the same VAE for both encoder and decoder (e.g. `wan21_vae_bf16.safetensors`).
- `--vae-enc <path> --vae-dec <path>`: hybrid VAE mode (`lightvaew2_1` encoder + full `wan21` 96-ch decoder).
- `--width W --height H`: latent inference resolution (multiples of 16).
- `--out-width W --out-height H --cas <0..1>`: optional GPU Catmull-Rom Bicubic upscale + AMD FidelityFX CAS sharpening (`< 0.25 ms` on `vae_stream`), e.g. `--width 384 --height 672 --out-width 480 --out-height 832 --cas 0.38` for `~24 FPS` real-time `480×832` output with Full 96-ch decoding (note: keep latent inference resolution `>= 384` short-side so dark foreground occluders such as microphones remain intact).
- `--no-sage`: switch self-attention from SageAttention INT8 to BF16 FlashAttention-2.
- `--no-graph`: disable steady-state CUDA Graph capture/replay (`cid >= 5`).
- `--active-segments <s0:e0,...>`: optional Person Presence Gate frame intervals (generated automatically by `engines/nvidia/loxi-edit/person_gate.py` or `apps/web/server/loxi_live.py`); empty opening/gap frames pass through cleanly at zero DiT cost without polluting the initial KV Attention Sink.
- `--no-overlap`: run serial per-chunk timing (`enc` / `dit` / `dec` breakdown).
- `--verify-parity <parity_ref.safetensors>`: verify bit-deterministic DiT SNR & decoded PSNR against PyTorch BF16 reference.

## 4. LocAvatar Web Demo (`实时换人 · Loxi-Edit`)

```bash
LOXI_FP8_DIR=/path/to/Loxi-Edit-FP8 \
LOXI_PRESETS_DIR=/path/to/presets \
PORT=8894 ./apps/web/run-loxi-demo.sh
```

Then open `http://localhost:8894/?mode=swap` (or switch tabs in the top bar between **Voice Avatar**, **Live Try-On · WearAct**, and **Live Swap · Loxi-Edit**).

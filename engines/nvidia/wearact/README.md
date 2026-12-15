# WearAct-480p Single-GPU Real-Time Engine (Pure C++/CUDA + PyTorch/Triton)

Single-GPU real-time streaming engines for [**TaobaoTmall-AlgorithmProducts/WearAct-480p**](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p) (causal streaming 480p video virtual try-on based on `Wan2.2-TI2V-5B`):

1. **Pure C++20 / CUDA 12.8 Native Engine (`native/`)** — **ZERO Python, ZERO LibTorch** at inference time (`cuBLASLt FP8 E4M3 + FlashAttention-2 hdim=128 + cuDNN 9 NDHWC Causal 3D VAE + CUDA Graphs + Async 2-Stream Overlap`): **`35.86 fps` steady / `33.72 fps` end-to-end** on a single RTX 5090 (`10.72 GiB` VRAM, `2.24 s` warmup).
2. **PyTorch + Custom Triton Runtime (`wearact_fast.py`)** — **`31.16 fps` steady / `28.53 fps` end-to-end** (`10.20 GiB` VRAM, `36.93–37.17 dB PSNR` vs official BF16).

## Single-GPU Benchmark (RTX 5090 32 GB, 480×832, 125 frames / 16 chunks)

| Engine / Mode | Steady FPS | E2E FPS | 8-Frame Chunk Breakdown | Warmup | VRAM |
|---|---:|---:|---|---:|---:|
| Official PyTorch BF16 Eager Baseline | 7.63 fps | 6.46 fps | `1,049 ms` (Enc 180 + DiT 308 + Dec 485) | — | 28.40 GiB |
| PyTorch/Triton BF16 (no DiT quant) + LightVAE + CG + Async | 23.81 fps | 21.69 fps | `336.0 ms` (`39.02 dB` PSNR) | 34.3 s | 14.21 GiB |
| PyTorch/Triton FP8 + LightVAE + CG + Async | 31.16 fps | 28.53 fps | `256.7 ms` (`36.93–37.17 dB` PSNR) | 33.9 s | 10.20 GiB |
| **Pure C++/CUDA Native FP8 + cuDNN 9 (Serial)** | **31.97 fps** | **31.02 fps** | **`250.2 ms` (Enc 84.5 + DiT 132.3 + Dec 32.5)** | **2.26 s** | **10.72 GiB** |
| **Pure C++/CUDA Native FP8 + cuDNN 9 (Async 2-Stream)** | **35.86 fps** | **33.72 fps** | **`223.1 ms` (4.70× faster than official)** | **2.24 s** | **10.72 GiB** |

## Pre-Quantized HuggingFace Pack
Download the ready-to-run safetensors pack from [**`locraftapp/wearact-480p-fp8`**](https://huggingface.co/locraftapp/wearact-480p-fp8):
- `wearact-480p-fp8-e4m3.safetensors` (`5.27 GiB`): pre-quantized FP8 E4M3 DiT (fused QKV)
- `lightvae_wan22_64ch_decoder.safetensors` (`267 MB`): drop-in 64-ch Wan2.2 causal VAE decoder (`58.3 dB` parity, `31.6 ms / 8f` in pure cuDNN 9)
- `wan22_vae_encoder_bf16.safetensors` (`286 MB`): pure BF16 safetensors Wan2.2 causal VAE encoder (zero `.pth` pickle dependency)

## 1. Pure C++/CUDA Native Engine (`native/`)

### Build (CUDA 12.8 + cuDNN 9, zero LibTorch)
```bash
cmake -S engines/nvidia/wearact/native -B build-wearact \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DLOCAVATAR_CUDNN_ROOT=/path/to/cudnn9
cmake --build build-wearact -j
```
*(Use `-DCMAKE_CUDA_ARCHITECTURES=89` for RTX 4090.)*

### Encode Prompt Once (Optional, 4 MB output)
```bash
python engines/nvidia/wearact/encode_prompt.py \
  --base-dir /path/to/Wan2.2-TI2V-5B \
  --prompt "Replace the person's top with the jacket in [image1], preserving identity, pose, and background." \
  --out prompt_embeds.safetensors
```

### Run Pure C++/CUDA Real-Time Streaming (35.86 FPS on RTX 5090)
```bash
./build-wearact/bin/wearact_native \
  --dit /path/to/wearact-480p-fp8-e4m3.safetensors \
  --vae-enc /path/to/wan22_vae_encoder_bf16.safetensors \
  --vae-dec /path/to/lightvae_wan22_64ch_decoder.safetensors \
  --cond prompt_embeds.safetensors \
  --input-video /path/to/input.mp4 \
  --ref-image /path/to/garment.png \
  --out-mp4 output.mp4
```

## 2. PyTorch + Custom Triton Runtime (`wearact_fast.py`)
```bash
python engines/nvidia/wearact/wearact_fast.py \
  --base-dir /path/to/Wan2.2-TI2V-5B \
  --ckpt /path/to/wearact-480p-fp8-e4m3.safetensors \
  --lightvae /path/to/lightvae_wan22_64ch_decoder.safetensors \
  --input-video /path/to/input.mp4 \
  --reference-image /path/to/garment.png \
  --prompt "Replace the person's top with the jacket in [image1], preserving identity, pose, and background." \
  --out-mp4 output.mp4
```

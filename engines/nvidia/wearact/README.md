# WearAct-480p Fast Single-GPU Engine (PyTorch + Custom Triton + FP8 + CUDA Graphs)

Lean single-GPU real-time streaming engine for [**TaobaoTmall-AlgorithmProducts/WearAct-480p**](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p) (causal streaming 480p video virtual try-on based on `Wan2.2-TI2V-5B`).

> **Architecture note**: This engine is implemented in **PyTorch + custom Triton kernels + Blackwell `torch._scaled_mm` FP8 E4M3 + CUDA Graphs + LightVAE 64-ch Decoder** (same lean Python/Triton architecture as `engines/nvidia/flashhead/`), rather than a standalone C++/CUDA binary.

## Single-GPU Benchmark (RTX 5090 32 GB, 480×832, 125 frames / 16 chunks)

| Configuration | Steady FPS | E2E FPS | 8-Frame Chunk | Peak VRAM (Alloc / Resv) | PSNR vs Official BF16 |
|---|---:|---:|---:|---:|---:|
| Official BF16 Eager Baseline | 7.63 fps | 6.46 fps | 1,049.1 ms | 28.40 / 30.68 GiB | ref |
| Fast BF16 (no DiT quant) + LightVAE + CUDA Graph + Async | 23.81 fps | 21.69 fps | 336.0 ms | 14.21 / 16.20 GiB | **39.02 dB** |
| **Fast FP8 E4M3 + Triton + LightVAE + CUDA Graph (Serial)** | **27.31 fps** | **26.37 fps** | 292.9 ms | **10.17 / 11.92 GiB** | **37.17 dB** |
| **Fast FP8 E4M3 + Triton + LightVAE + CUDA Graph + Async** | **31.03–31.13 fps** | **28.44–28.52 fps** | **257.0 ms** | **10.17 / 12.34 GiB** | **37.17 dB** |

## Key Optimizations
1. **LightVAE 64-ch Drop-In Wan2.2 Decoder** (`45.05 dB PSNR`, 220/220 exact keys): cuts 8-frame causal VAE decode from `485 ms → 40.5 ms` (~12× faster).
2. **T5 CPU Offload**: encodes prompt once and frees `10.58 GiB` VRAM (steady peak only `10.17 GiB`).
3. **Fused Triton Real-RoPE + `F.rms_norm` + Fused QKV + Fused Triton BF16→FP8+Pad+Scale**: eliminates `float64` RoPE, 90/chunk GPU→CPU syncs, and intermediate FP32 quantization buffers.
4. **Tight Sliding KV Cache + Per-Chunk Cached-K RoPE Reuse + 3-Graph Steady CUDA Graphs**: eliminates Python/kernel launch overhead on steady chunks (`chunk >= 3`).
5. **Async 2-Stream Overlap**: overlaps `vae_stream` (encode chunk `k+1` & decode chunk `k-1`) with high-priority `dit_stream` CUDA graph replay.

## Required Model Weights
1. **Wan2.2-TI2V-5B** base VAE + T5 encoder: [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
   - Only `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, and `google/` tokenizer are required (base DiT shards are NOT needed).
2. **WearAct-480p DiT**:
   - Either official BF16 [`TaobaoTmall-AlgorithmProducts/WearAct-480p`](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p) (`model.safetensors`, quantized online to FP8 in `<1s`),
   - Or pre-quantized FP8 E4M3 (`wearact-480p-fp8-e4m3.safetensors`, exported via `export_fp8.py`).
3. **LightVAE 64-ch Wan2.2 Decoder** (optional, strongly recommended for >=24 FPS):
   - Apache-2.0 pruned 64-ch Wan2.2-TI2V-5B decoder (`lightvae_wan22_64ch_decoder.safetensors` / `vidu_s3_lightvae_decoder_pruned.safetensors`).

## Quickstart

### 1. Run Real-Time Streaming Inference (31 FPS on RTX 5090)
```bash
python engines/nvidia/wearact/wearact_fast.py \
  --weights-dir /path/to/WearAct_weights \
  --lightvae /path/to/lightvae_wan22_64ch_decoder.safetensors \
  --input-video /path/to/input.mp4 \
  --reference-image /path/to/garment.png \
  --prompt "Replace the person's top with the jacket in [image1], preserving identity, pose, and background." \
  --out-mp4 output.mp4
```

### 2. Export Pre-Quantized FP8 E4M3 Checkpoint (Optional)
```bash
python engines/nvidia/wearact/export_fp8.py \
  --src /path/to/WearAct-480p/model.safetensors \
  --dst /path/to/wearact-480p-fp8-e4m3.safetensors
```
`wearact_fast.py` automatically detects pre-quantized FP8 checkpoints via `--ckpt` (or `<weights-dir>/WearAct-480p/wearact-480p-fp8-e4m3.safetensors`).

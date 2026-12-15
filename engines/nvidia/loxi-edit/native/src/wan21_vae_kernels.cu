#include "wan21_vae.h"

#include <cmath>

namespace loxi {

namespace {

__global__ void u8_to_ndhwc_kernel(const uint8_t* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = __float2bfloat16(static_cast<float>(in[i]) * (2.0f / 255.0f) - 1.0f);
    }
}

__global__ void ndhwc_to_u8_kernel(const __nv_bfloat16* __restrict__ in, uint8_t* __restrict__ out, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        float v = __bfloat162float(in[i]);
        v = fminf(fmaxf(v, -1.0f), 1.0f);
        int iv = static_cast<int>((v + 1.0f) * 127.5f + 0.5f);
        out[i] = static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    }
}

// Wan2.1 RMS_norm: F.normalize(x, dim=-1) * sqrt(C) * gamma
// 1-pass register-resident bfloat162 (128-byte cache-line coalesced per warp, zero second DRAM read!)
__global__ void rms_norm_ndhwc_vec2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out, int N_pix, int C, bool apply_silu) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int p = blockIdx.x * warps_per_block + warp_in_block;
    if (p >= N_pix) return;

    const int C2 = C >> 1;
    const __nv_bfloat162* xr2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(p) * C);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(gamma);
    __nv_bfloat162* or2 = reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(p) * C);

    float2 vals[6];  // up to C = 384 (C2 = 192 -> 6 iterations per lane)
    float sum_sq = 0.0f;
    int idx = 0;
    for (int c = lane; c < C2; c += 32, ++idx) {
        const float2 v = __bfloat1622float2(xr2[c]);
        vals[idx] = v;
        sum_sq += v.x * v.x + v.y * v.y;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);

    const float inv_rms = sqrtf(static_cast<float>(C)) * rsqrtf(fmaxf(sum_sq, 1e-24f));
    idx = 0;
    for (int c = lane; c < C2; c += 32, ++idx) {
        const float2 gv = __bfloat1622float2(g2[c]);
        float vx = vals[idx].x * inv_rms * gv.x;
        float vy = vals[idx].y * inv_rms * gv.y;
        if (apply_silu) {
            vx = vx / (1.0f + expf(-vx));
            vy = vy / (1.0f + expf(-vy));
        }
        or2[c] = __floats2bfloat162_rn(vx, vy);
    }
}

__global__ void rms_norm_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out, int N_pix, int C, bool apply_silu) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int p = blockIdx.x * warps_per_block + warp_in_block;
    if (p >= N_pix) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(p) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(p) * C;

    float sum_sq = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float v = __bfloat162float(xr[c]);
        sum_sq += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);

    const float inv_rms = sqrtf(static_cast<float>(C)) * rsqrtf(fmaxf(sum_sq, 1e-24f));
    for (int c = lane; c < C; c += 32) {
        float v = __bfloat162float(xr[c]) * inv_rms * __bfloat162float(gamma[c]);
        if (apply_silu) v = v / (1.0f + expf(-v));
        orow[c] = __float2bfloat16(v);
    }
}

__global__ void add_inplace_bf16_vec8_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t vec_n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < vec_n) {
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4 dv = d8[i];
        const uint4 sv = s8[i];
        __nv_bfloat162* db = reinterpret_cast<__nv_bfloat162*>(&dv);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __bfloat1622float2(db[k]);
            const float2 b = __bfloat1622float2(sb[k]);
            db[k] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
        }
        d8[i] = dv;
    }
}

__global__ void add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void add_bias_ndhwc_vec8_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int N_pix, int C_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N_pix) * C_vec;
    if (idx < total) {
        uint4* x8 = reinterpret_cast<uint4*>(x);
        const uint4* b8 = reinterpret_cast<const uint4*>(bias);
        uint4 xv = x8[idx];
        const uint4 bv = b8[idx % C_vec];
        __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&xv);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __bfloat1622float2(xb[k]);
            const float2 b = __bfloat1622float2(bb[k]);
            xb[k] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
        }
        x8[idx] = xv;
    }
}

__global__ void add_bias_ndhwc_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int N_pix, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N_pix) * C;
    if (idx < total) x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[idx % C]));
}

__global__ void pad_spatial_0101_vec8_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int T, int H, int W, int C_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int Hp = H + 1, Wp = W + 1;
    const int64_t total = static_cast<int64_t>(T) * Hp * Wp * C_vec;
    if (idx >= total) return;
    int64_t rem = idx;
    const int cv = static_cast<int>(rem % C_vec); rem /= C_vec;
    const int x = static_cast<int>(rem % Wp); rem /= Wp;
    const int y = static_cast<int>(rem % Hp); rem /= Hp;
    const int t = static_cast<int>(rem);
    uint4* o8 = reinterpret_cast<uint4*>(out);
    if (y < H && x < W) {
        const uint4* i8 = reinterpret_cast<const uint4*>(in);
        o8[idx] = i8[(((static_cast<int64_t>(t) * H + y) * W) + x) * C_vec + cv];
    } else {
        o8[idx] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__global__ void pad_spatial_0101_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int T, int H, int W, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int Hp = H + 1, Wp = W + 1;
    const int64_t total = static_cast<int64_t>(T) * Hp * Wp * C;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % C); rem /= C;
    const int x = static_cast<int>(rem % Wp); rem /= Wp;
    const int y = static_cast<int>(rem % Hp); rem /= Hp;
    const int t = static_cast<int>(rem);
    if (y < H && x < W) {
        out[idx] = in[(((static_cast<int64_t>(t) * H + y) * W) + x) * C + c];
    } else {
        out[idx] = __float2bfloat16(0.0f);
    }
}

__global__ void upsample_nearest2d_vec8_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int T, int H, int W, int C_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int H2 = H * 2, W2 = W * 2;
    const int64_t total = static_cast<int64_t>(T) * H2 * W2 * C_vec;
    if (idx >= total) return;
    int64_t rem = idx;
    const int cv = static_cast<int>(rem % C_vec); rem /= C_vec;
    const int x = static_cast<int>(rem % W2); rem /= W2;
    const int y = static_cast<int>(rem % H2); rem /= H2;
    const int t = static_cast<int>(rem);
    reinterpret_cast<uint4*>(out)[idx] =
        reinterpret_cast<const uint4*>(in)[(((static_cast<int64_t>(t) * H + (y >> 1)) * W) + (x >> 1)) * C_vec + cv];
}

__global__ void upsample_nearest2d_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int T, int H, int W, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int H2 = H * 2, W2 = W * 2;
    const int64_t total = static_cast<int64_t>(T) * H2 * W2 * C;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % C); rem /= C;
    const int x = static_cast<int>(rem % W2); rem /= W2;
    const int y = static_cast<int>(rem % H2); rem /= H2;
    const int t = static_cast<int>(rem);
    out[idx] = in[(((static_cast<int64_t>(t) * H + (y >> 1)) * W) + (x >> 1)) * C + c];
}

__global__ void temporal_unpack_vec8_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int T, int H, int W, int C_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(2 * T) * H * W * C_vec;
    if (idx >= total) return;
    int64_t rem = idx;
    const int cv = static_cast<int>(rem % C_vec); rem /= C_vec;
    const int x = static_cast<int>(rem % W); rem /= W;
    const int y = static_cast<int>(rem % H); rem /= H;
    const int t2 = static_cast<int>(rem);
    const int t = t2 >> 1;
    const int parity = t2 & 1;
    reinterpret_cast<uint4*>(out)[idx] =
        reinterpret_cast<const uint4*>(in)[(((static_cast<int64_t>(t) * H + y) * W) + x) * (2 * C_vec) + parity * C_vec + cv];
}

// in: [T, H, W, 2*C] (first C = even sub-frame 0, second C = odd sub-frame 1) -> out: [2*T, H, W, C]
__global__ void temporal_unpack_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int T, int H, int W, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(2 * T) * H * W * C;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % C); rem /= C;
    const int x = static_cast<int>(rem % W); rem /= W;
    const int y = static_cast<int>(rem % H); rem /= H;
    const int t2 = static_cast<int>(rem);
    const int t = t2 >> 1;
    const int parity = t2 & 1;
    out[idx] = in[(((static_cast<int64_t>(t) * H + y) * W) + x) * (2 * C) + parity * C + c];
}

// in: [T, H, W, 32] (mu is channels 0..15) -> out: [16, T, H, W] normalized
__global__ void norm_mu_ndhwc_to_cfhw_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ mean16, const float* __restrict__ inv_std16, int T, int H, int W) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(16) * T * H * W;
    if (idx >= total) return;
    int64_t rem = idx;
    const int x = static_cast<int>(rem % W); rem /= W;
    const int y = static_cast<int>(rem % H); rem /= H;
    const int t = static_cast<int>(rem % T); rem /= T;
    const int c = static_cast<int>(rem);
    const float v = __bfloat162float(in[(((static_cast<int64_t>(t) * H + y) * W) + x) * 32 + c]);
    out[idx] = __float2bfloat16((v - mean16[c]) * inv_std16[c]);
}

// in: [16, T, H, W] normalized -> out: [T, H, W, 16] unnormalized
__global__ void unnorm_cfhw_to_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ mean16, const float* __restrict__ inv_std16, int T, int H, int W) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * H * W * 16;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % 16); rem /= 16;
    const int x = static_cast<int>(rem % W); rem /= W;
    const int y = static_cast<int>(rem % H); rem /= H;
    const int t = static_cast<int>(rem);
    const float v = __bfloat162float(in[(((static_cast<int64_t>(c) * T + t) * H + y) * W) + x]);
    out[idx] = __float2bfloat16(v / inv_std16[c] + mean16[c]);
}

__global__ void softmax_rows_f32_kernel(float* __restrict__ s, int rows, int cols, float scale) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* row = s + static_cast<int64_t>(r) * cols;
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    float mx = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = row[c] * scale;
        row[c] = v;
        mx = fmaxf(mx, v);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    mx = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : -1e30f;
    if (wid == 0) {
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (threadIdx.x == 0) smem[0] = mx;
    }
    __syncthreads();
    mx = smem[0];

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = expf(row[c] - mx);
        row[c] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    sum = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (threadIdx.x == 0) smem[0] = sum;
    }
    __syncthreads();
    const float inv = 1.0f / fmaxf(smem[0], 1e-12f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] *= inv;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) out[i] = __float2bfloat16(in[i]);
}

}  // namespace

void vae21_u8_to_ndhwc(const uint8_t* rgb_u8, __nv_bfloat16* out_ndhwc, int T, int H, int W, cudaStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * H * W * 3;
    u8_to_ndhwc_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(rgb_u8, out_ndhwc, n);
}

void vae21_ndhwc_to_u8(const __nv_bfloat16* in_ndhwc, uint8_t* rgb_u8, int T, int H, int W, cudaStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * H * W * 3;
    ndhwc_to_u8_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in_ndhwc, rgb_u8, n);
}

void vae21_rms_norm_ndhwc(const __nv_bfloat16* x, const __nv_bfloat16* gamma, __nv_bfloat16* out,
                          int N_pix, int C, bool apply_silu, cudaStream_t stream) {
    // 8 warps (256 threads) per block -> 8 pixels per block, 100% coalesced along C!
    const int blocks = (N_pix + 7) / 8;
    if ((C & 1) == 0 && C <= 384) {
        rms_norm_ndhwc_vec2_kernel<<<blocks, 256, 0, stream>>>(x, gamma, out, N_pix, C, apply_silu);
    } else {
        rms_norm_ndhwc_kernel<<<blocks, 256, 0, stream>>>(x, gamma, out, N_pix, C, apply_silu);
    }
}

void vae21_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    if ((numel & 7) == 0) {
        const int64_t vec_n = numel >> 3;
        add_inplace_bf16_vec8_kernel<<<static_cast<int>((vec_n + 255) / 256), 256, 0, stream>>>(dst, src, vec_n);
    } else {
        add_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(dst, src, numel);
    }
}

void vae21_add_bias_ndhwc(__nv_bfloat16* x, const __nv_bfloat16* bias, int N_pix, int C, cudaStream_t stream) {
    if ((C & 7) == 0) {
        const int C_vec = C >> 3;
        const int64_t n = static_cast<int64_t>(N_pix) * C_vec;
        add_bias_ndhwc_vec8_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, bias, N_pix, C_vec);
    } else {
        const int64_t n = static_cast<int64_t>(N_pix) * C;
        add_bias_ndhwc_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, bias, N_pix, C);
    }
}

void vae21_pad_spatial_0101_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream) {
    if ((C & 7) == 0) {
        const int C_vec = C >> 3;
        const int64_t n = static_cast<int64_t>(T) * (H + 1) * (W + 1) * C_vec;
        pad_spatial_0101_vec8_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C_vec);
    } else {
        const int64_t n = static_cast<int64_t>(T) * (H + 1) * (W + 1) * C;
        pad_spatial_0101_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
    }
}

void vae21_upsample_nearest2d_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream) {
    if ((C & 7) == 0) {
        const int C_vec = C >> 3;
        const int64_t n = static_cast<int64_t>(T) * (H * 2) * (W * 2) * C_vec;
        upsample_nearest2d_vec8_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C_vec);
    } else {
        const int64_t n = static_cast<int64_t>(T) * (H * 2) * (W * 2) * C;
        upsample_nearest2d_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
    }
}

void vae21_temporal_unpack_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream) {
    if ((C & 7) == 0) {
        const int C_vec = C >> 3;
        const int64_t n = static_cast<int64_t>(2 * T) * H * W * C_vec;
        temporal_unpack_vec8_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C_vec);
    } else {
        const int64_t n = static_cast<int64_t>(2 * T) * H * W * C;
        temporal_unpack_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
    }
}

void vae21_norm_mu_ndhwc_to_cfhw(const __nv_bfloat16* in_32ch_ndhwc, __nv_bfloat16* out_16ch_cfhw,
                                 const float* mean16, const float* inv_std16, int T, int H, int W, cudaStream_t stream) {
    const int64_t n = static_cast<int64_t>(16) * T * H * W;
    norm_mu_ndhwc_to_cfhw_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        in_32ch_ndhwc, out_16ch_cfhw, mean16, inv_std16, T, H, W);
}

void vae21_unnorm_cfhw_to_ndhwc(const __nv_bfloat16* in_16ch_cfhw, __nv_bfloat16* out_16ch_ndhwc,
                                const float* mean16, const float* inv_std16, int T, int H, int W, cudaStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * H * W * 16;
    unnorm_cfhw_to_ndhwc_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        in_16ch_cfhw, out_16ch_ndhwc, mean16, inv_std16, T, H, W);
}

void vae21_softmax_inplace_f32(float* scores, int rows, int cols, float scale, cudaStream_t stream) {
    softmax_rows_f32_kernel<<<rows, 256, 0, stream>>>(scores, rows, cols, scale);
}

void vae21_f32_to_bf16(const float* in, __nv_bfloat16* out, int64_t numel, cudaStream_t stream) {
    f32_to_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(in, out, numel);
}

}  // namespace loxi

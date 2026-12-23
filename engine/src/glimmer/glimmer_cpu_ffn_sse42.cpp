// engine/src/glimmer/glimmer_cpu_ffn_sse42.cpp
// SSSE3 + SSE4.1 + SSE4.2 cleanroom quantized dot-product & activation quantization kernels
// for legacy non-AVX / non-AVX2 x86-64 CPUs (Nehalem, Westmere Xeon X56xx, Sandy/Ivy Bridge, etc.).
// STRICTLY NO AVX, AVX2, FMA, F16C, OR AVX-512 INSTRUCTIONS. NO STATIC INITIALIZERS.

#include "glimmer_cpu_ffn.hpp"
#include "nc_iq_tables.hpp"

#if defined(__SSE4_2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))

#include <nmmintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::detail {
namespace {

using strata::nemochonk::iq::iq1s_grid;
using strata::nemochonk::iq::iq2s_grid;
using strata::nemochonk::iq::iq2xs_grid;
using strata::nemochonk::iq::iq2xxs_grid;
using strata::nemochonk::iq::iq3s_grid;
using strata::nemochonk::iq::iq3xxs_grid;
using strata::nemochonk::iq::ksigns_iq2xs;
using strata::nemochonk::iq::kvalues_iq4nl;
using strata::nemochonk::iq::kvalues_mxfp4x2;

constexpr float kIq1Delta = 0.125f;

inline float fp16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            const float v = static_cast<float>(mant) * (1.0f / static_cast<float>(1u << 24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float load_fp16(const uint8_t* p) noexcept {
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return fp16_to_f32_scalar(h);
}

inline uint16_t load_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t load_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline float e8m0_half_to_f32(uint8_t e) noexcept {
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float ue4m3_half_to_f32(uint8_t x) noexcept {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                                 : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    return raw * 0.5f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline float hsum_f32_sse(__m128 v) noexcept {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

inline float hmax_f32_sse(__m128 v) noexcept {
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    v = _mm_max_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

inline int32_t hsum_i32_128(__m128i s) noexcept {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Unsigned uint8 x signed int8 dot over 16 bytes -> 4x int32 partial sums.
inline __m128i dot_u8_i8x16_vec(__m128i u, __m128i a) noexcept {
    return _mm_madd_epi16(_mm_maddubs_epi16(u, a), _mm_set1_epi16(1));
}

inline int32_t dot_u8_i8x16_sse(__m128i u, __m128i a) noexcept {
    return hsum_i32_128(dot_u8_i8x16_vec(u, a));
}

// Signed int8 x int8 dot over 16 bytes -> 4x int32 partial sums.
inline __m128i dot_i8x16_vec(__m128i abs_w, __m128i w, __m128i a) noexcept {
    return _mm_madd_epi16(_mm_maddubs_epi16(abs_w, _mm_sign_epi8(a, w)), _mm_set1_epi16(1));
}

// Expand two 8-bit sign masks (s0 for bytes 0..7, s1 for bytes 8..15) into -1 (0xFF) / +1 (0x01) bytes.
inline __m128i make_sign_mult16(uint8_t s0, uint8_t s1, __m128i bm, __m128i dup8, __m128i ones8) noexcept {
    const __m128i s01 = _mm_cvtsi32_si128(static_cast<int>(s0) | (static_cast<int>(s1) << 8));
    const __m128i sbits = _mm_shuffle_epi8(s01, dup8);
    return _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(sbits, bm), bm), ones8);
}

// Unpack 4 bytes of 2-bit Q2_0 values (4 elems/byte, LSB-first) -> 16 uint8s in [0..3].
inline __m128i unpack_q2_0_4bytes_sse(const uint8_t* p4, __m128i rep4) noexcept {
    const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(load_u32(p4)));
    const __m128i rep = _mm_shuffle_epi8(raw, rep4);
    const __m128i v0 = _mm_and_si128(rep, _mm_set1_epi32(0x00000003));
    const __m128i v1 = _mm_and_si128(_mm_srli_epi32(rep, 2), _mm_set1_epi32(0x00000300));
    const __m128i v2 = _mm_and_si128(_mm_srli_epi32(rep, 4), _mm_set1_epi32(0x00030000));
    const __m128i v3 = _mm_and_si128(_mm_srli_epi32(rep, 6), _mm_set1_epi32(0x03000000));
    return _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
}

// --- Multi-token tiled SSE4.2 dot helpers ---

template <int NT>
inline void dot_row_f32_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                          float* out, int out_stride, int r) noexcept {
    const auto* wf = reinterpret_cast<const float*>(w);
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
    int i = 0;
    for (; i + 4 <= K; i += 4) {
        const __m128 wv = _mm_loadu_ps(wf + i);
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(wv, _mm_loadu_ps(xt)));
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = hsum_f32_sse(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) s += wf[j] * xt[j];
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_f16_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                          float* out, int out_stride, int r) noexcept {
    const auto* wh = reinterpret_cast<const uint16_t*>(w);
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
    int i = 0;
    for (; i + 4 <= K; i += 4) {
        const __m128 wv = _mm_setr_ps(fp16_to_f32_scalar(wh[i + 0]), fp16_to_f32_scalar(wh[i + 1]),
                                      fp16_to_f32_scalar(wh[i + 2]), fp16_to_f32_scalar(wh[i + 3]));
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(wv, _mm_loadu_ps(xt)));
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = hsum_f32_sse(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) s += fp16_to_f32_scalar(wh[j]) * xt[j];
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_bf16_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const auto* wb = reinterpret_cast<const uint16_t*>(w);
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
    int i = 0;
    for (; i + 4 <= K; i += 4) {
        const __m128i bv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + i));
        const __m128 wv = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(bv), 16));
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(wv, _mm_loadu_ps(xt)));
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = hsum_f32_sse(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) {
            const uint32_t u = static_cast<uint32_t>(wb[j]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            s += f * xt[j];
        }
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_q8_0_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 34;
        const float d = load_fp16(blk);
        const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
        const __m128i aw0 = _mm_sign_epi8(w0, w0);
        const __m128i aw1 = _mm_sign_epi8(w1, w1);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + 16));
            const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_i8x16_vec(aw0, w0, a0),
                                                            dot_i8x16_vec(aw1, w1, a1)));
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q4_0_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo = _mm_and_si128(raw, mask4);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + 16));
            const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(lo, a0),
                                                            dot_u8_i8x16_vec(hi, a1))) - 8 * ab.s;
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q4_1_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 20;
        const float d = load_fp16(blk);
        const float m = load_fp16(blk + 2);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
        const __m128i lo = _mm_and_si128(raw, mask4);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + 16));
            const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(lo, a0),
                                                            dot_u8_i8x16_vec(hi, a1)));
            acc[t] += (d * static_cast<float>(isum) + m * static_cast<float>(ab.s)) * ab.d;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_0_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(0x10);
    const __m128i bmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    const __m128i dup01 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i dup23 = _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 22;
        const float d = load_fp16(blk);
        const __m128i qhv = _mm_cvtsi32_si128(static_cast<int>(load_u32(blk + 2)));
        const __m128i h0 = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, dup01), bmask), _mm_setzero_si128()), bit16);
        const __m128i h1 = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, dup23), bmask), _mm_setzero_si128()), bit16);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m128i lo = _mm_or_si128(_mm_and_si128(raw, mask4), h0);
        const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask4), h1);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + 16));
            const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(lo, a0),
                                                            dot_u8_i8x16_vec(hi, a1))) - 16 * ab.s;
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_1_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(0x10);
    const __m128i bmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    const __m128i dup01 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i dup23 = _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 24;
        const float d = load_fp16(blk);
        const float m = load_fp16(blk + 2);
        const __m128i qhv = _mm_cvtsi32_si128(static_cast<int>(load_u32(blk + 4)));
        const __m128i h0 = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, dup01), bmask), _mm_setzero_si128()), bit16);
        const __m128i h1 = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, dup23), bmask), _mm_setzero_si128()), bit16);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
        const __m128i lo = _mm_or_si128(_mm_and_si128(raw, mask4), h0);
        const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask4), h1);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + 16));
            const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(lo, a0),
                                                            dot_u8_i8x16_vec(hi, a1)));
            acc[t] += (d * static_cast<float>(isum) + m * static_cast<float>(ab.s)) * ab.d;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q2_0_t(const uint8_t* w, int nblk64, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i rep4 = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const int nb32 = nblk64 * 2;
    float acc[NT] = {};
    for (int b = 0; b < nblk64; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const __m128i w0 = unpack_q2_0_4bytes_sse(blk + 2, rep4);
        const __m128i w1 = unpack_q2_0_4bytes_sse(blk + 6, rep4);
        const __m128i w2 = unpack_q2_0_4bytes_sse(blk + 10, rep4);
        const __m128i w3 = unpack_q2_0_4bytes_sse(blk + 14, rep4);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block* ab = &act.q80[static_cast<size_t>(t0 + t) * nb32 + b * 2];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[0].qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[0].qs + 16));
            const __m128i a2 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[1].qs));
            const __m128i a3 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[1].qs + 16));
            const int32_t s0 = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(w0, a0),
                                                          dot_u8_i8x16_vec(w1, a1))) - ab[0].s;
            const int32_t s1 = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(w2, a2),
                                                          dot_u8_i8x16_vec(w3, a3))) - ab[1].s;
            acc[t] += d * (ab[0].d * static_cast<float>(s0) + ab[1].d * static_cast<float>(s1));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_mxfp4_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4x2));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 17;
        const float d = e8m0_half_to_f32(blk[0]);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m128i w0 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4));
        const __m128i w1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4));
        const __m128i aw0 = _mm_sign_epi8(w0, w0);
        const __m128i aw1 = _mm_sign_epi8(w1, w1);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + 16));
            const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_i8x16_vec(aw0, w0, a0),
                                                            dot_i8x16_vec(aw1, w1, a1)));
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_nvfp4_t(const uint8_t* w, int nblk64, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4x2));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const int nb32 = nblk64 * 2;
    float acc[NT] = {};
    for (int b = 0; b < nblk64; ++b) {
        const uint8_t* blk = w + b * 36;
        const float d0 = ue4m3_half_to_f32(blk[0]);
        const float d1 = ue4m3_half_to_f32(blk[1]);
        const float d2 = ue4m3_half_to_f32(blk[2]);
        const float d3 = ue4m3_half_to_f32(blk[3]);
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 20));
        const __m128i w0_l = _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask4));
        const __m128i w0_h = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask4));
        const __m128i s0 = _mm_unpacklo_epi64(w0_l, w0_h);
        const __m128i s1 = _mm_unpackhi_epi64(w0_l, w0_h);
        const __m128i w1_l = _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask4));
        const __m128i w1_h = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask4));
        const __m128i s2 = _mm_unpacklo_epi64(w1_l, w1_h);
        const __m128i s3 = _mm_unpackhi_epi64(w1_l, w1_h);
        const __m128i as0 = _mm_sign_epi8(s0, s0), as1 = _mm_sign_epi8(s1, s1);
        const __m128i as2 = _mm_sign_epi8(s2, s2), as3 = _mm_sign_epi8(s3, s3);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block* ab = &act.q80[static_cast<size_t>(t0 + t) * nb32 + b * 2];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[0].qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[0].qs + 16));
            const __m128i a2 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[1].qs));
            const __m128i a3 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[1].qs + 16));
            const int32_t i0 = dot_u8_i8x16_sse(as0, _mm_sign_epi8(a0, s0));
            const int32_t i1 = dot_u8_i8x16_sse(as1, _mm_sign_epi8(a1, s1));
            const int32_t i2 = dot_u8_i8x16_sse(as2, _mm_sign_epi8(a2, s2));
            const int32_t i3 = dot_u8_i8x16_sse(as3, _mm_sign_epi8(a3, s3));
            acc[t] += ab[0].d * (d0 * static_cast<float>(i0) + d1 * static_cast<float>(i1)) +
                      ab[1].d * (d2 * static_cast<float>(i2) + d3 * static_cast<float>(i3));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq4_nl_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                             float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i w0 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4));
        const __m128i w1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4));
        const __m128i aw0 = _mm_sign_epi8(w0, w0);
        const __m128i aw1 = _mm_sign_epi8(w1, w1);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + 16));
            const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_i8x16_vec(aw0, w0, a0),
                                                            dot_i8x16_vec(aw1, w1, a1)));
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q2_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask2 = _mm_set1_epi8(0x03);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 84;
        const uint8_t* scales = blk;
        const uint8_t* q = blk + 16;
        const float d = load_fp16(blk + 80);
        const float dmin = load_fp16(blk + 82);
        __m128i wu[16];
        for (int g = 0; g < 2; ++g) {
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + g * 32));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + g * 32 + 16));
            wu[g * 8 + 0] = _mm_and_si128(r0, mask2);
            wu[g * 8 + 1] = _mm_and_si128(r1, mask2);
            wu[g * 8 + 2] = _mm_and_si128(_mm_srli_epi16(r0, 2), mask2);
            wu[g * 8 + 3] = _mm_and_si128(_mm_srli_epi16(r1, 2), mask2);
            wu[g * 8 + 4] = _mm_and_si128(_mm_srli_epi16(r0, 4), mask2);
            wu[g * 8 + 5] = _mm_and_si128(_mm_srli_epi16(r1, 4), mask2);
            wu[g * 8 + 6] = _mm_and_si128(_mm_srli_epi16(r0, 6), mask2);
            wu[g * 8 + 7] = _mm_and_si128(_mm_srli_epi16(r1, 6), mask2);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_ds = 0, sum_ms = 0;
            for (int k = 0; k < 16; ++k) {
                const uint8_t sc = scales[k];
                const __m128i aq = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + k * 16));
                sum_ds += static_cast<int32_t>(sc & 0xFu) * dot_u8_i8x16_sse(wu[k], aq);
                sum_ms += static_cast<int32_t>(sc >> 4) * ab.bsums[k];
            }
            acc[t] += ab.d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q3_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const __m128i mask2 = _mm_set1_epi8(0x03);
    const __m128i bit4 = _mm_set1_epi8(0x04);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 110;
        const __m128i hm0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
        const __m128i hm1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
        const uint8_t* q = blk + 32;
        uint32_t aux[4];
        std::memcpy(aux, blk + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const auto* scales = reinterpret_cast<const int8_t*>(aux);
        const float d_all = load_fp16(blk + 108);
        __m128i wu[16];
        uint8_t m = 1;
        for (int g = 0; g < 2; ++g) {
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + g * 32));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + g * 32 + 16));
            for (int j = 0; j < 4; ++j) {
                const __m128i mv = _mm_set1_epi8(static_cast<char>(m));
                const __m128i h0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hm0, mv), _mm_setzero_si128()), bit4);
                const __m128i h1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hm1, mv), _mm_setzero_si128()), bit4);
                wu[(g * 4 + j) * 2 + 0] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r0, j * 2), mask2), h0);
                wu[(g * 4 + j) * 2 + 1] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r1, j * 2), mask2), h1);
                m = static_cast<uint8_t>(m << 1);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int k = 0; k < 16; ++k) {
                const __m128i aq = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + k * 16));
                const int32_t iv = dot_u8_i8x16_sse(wu[k], aq) - 4 * ab.bsums[k];
                sum_i += (static_cast<int32_t>(scales[k]) - 32) * iv;
            }
            acc[t] += ab.d * d_all * static_cast<float>(sum_i);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q4_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 144;
        const float d = load_fp16(blk);
        const float dmin = load_fp16(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        uint8_t sv[8], mv[8];
        for (int is = 0; is < 8; ++is) get_scale_min_k4(is, sc, sv[is], mv[is]);
        __m128i wu[16];
        for (int j = 0; j < 4; ++j) {
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + j * 32));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + j * 32 + 16));
            wu[j * 4 + 0] = _mm_and_si128(r0, mask4);
            wu[j * 4 + 1] = _mm_and_si128(r1, mask4);
            wu[j * 4 + 2] = _mm_and_si128(_mm_srli_epi16(r0, 4), mask4);
            wu[j * 4 + 3] = _mm_and_si128(_mm_srli_epi16(r1, 4), mask4);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_ds = 0, sum_ms = 0;
            for (int is = 0; is < 8; ++is) {
                const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + is * 32));
                const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + is * 32 + 16));
                const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(wu[is * 2 + 0], a0),
                                                                dot_u8_i8x16_vec(wu[is * 2 + 1], a1)));
                sum_ds += static_cast<int32_t>(sv[is]) * isum;
                sum_ms += static_cast<int32_t>(mv[is]) * (ab.bsums[is * 2 + 0] + ab.bsums[is * 2 + 1]);
            }
            acc[t] += ab.d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(0x10);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 176;
        const float d = load_fp16(blk);
        const float dmin = load_fp16(blk + 2);
        const uint8_t* sc = blk + 4;
        const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
        const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32));
        const uint8_t* ql = blk + 48;
        uint8_t sv[8], mv[8];
        for (int is = 0; is < 8; ++is) get_scale_min_k4(is, sc, sv[is], mv[is]);
        __m128i wu[16];
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + j * 32));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + j * 32 + 16));
            const __m128i v1 = _mm_set1_epi8(static_cast<char>(u1));
            const __m128i v2 = _mm_set1_epi8(static_cast<char>(u2));
            const __m128i h1_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, v1), _mm_setzero_si128()), bit16);
            const __m128i h1_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, v1), _mm_setzero_si128()), bit16);
            const __m128i h2_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, v2), _mm_setzero_si128()), bit16);
            const __m128i h2_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, v2), _mm_setzero_si128()), bit16);
            wu[j * 4 + 0] = _mm_or_si128(_mm_and_si128(r0, mask4), h1_0);
            wu[j * 4 + 1] = _mm_or_si128(_mm_and_si128(r1, mask4), h1_1);
            wu[j * 4 + 2] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r0, 4), mask4), h2_0);
            wu[j * 4 + 3] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r1, 4), mask4), h2_1);
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_ds = 0, sum_ms = 0;
            for (int is = 0; is < 8; ++is) {
                const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + is * 32));
                const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + is * 32 + 16));
                const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(wu[is * 2 + 0], a0),
                                                                dot_u8_i8x16_vec(wu[is * 2 + 1], a1)));
                sum_ds += static_cast<int32_t>(sv[is]) * isum;
                sum_ms += static_cast<int32_t>(mv[is]) * (ab.bsums[is * 2 + 0] + ab.bsums[is * 2 + 1]);
            }
            acc[t] += ab.d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q6_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m128i mask2 = _mm_set1_epi8(0x03);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = load_fp16(blk + 208);
        __m128i wu[16];
        for (int n = 0; n < 2; ++n) {
            for (int h = 0; h < 2; ++h) {
                const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + n * 64 + h * 16));
                const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + n * 64 + 32 + h * 16));
                const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + n * 32 + h * 16));
                wu[n * 8 + 0 + h] = _mm_or_si128(_mm_and_si128(ql0, mask4),
                                                 _mm_slli_epi16(_mm_and_si128(qhv, mask2), 4));
                wu[n * 8 + 2 + h] = _mm_or_si128(_mm_and_si128(ql1, mask4),
                                                 _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), mask2), 4));
                wu[n * 8 + 4 + h] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask4),
                                                 _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), mask2), 4));
                wu[n * 8 + 6 + h] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask4),
                                                 _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), mask2), 4));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int k = 0; k < 16; ++k) {
                const __m128i aq = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + k * 16));
                const int32_t iv = dot_u8_i8x16_sse(wu[k], aq) - 32 * ab.bsums[k];
                sum_i += static_cast<int32_t>(sc[k]) * iv;
            }
            acc[t] += ab.d * d * static_cast<float>(sum_i);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq4_xs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                             float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 136;
        const float d = load_fp16(blk);
        const uint16_t sh = load_u16(blk + 2);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        int ls[8];
        __m128i w0[8], w1[8], aw0[8], aw1[8];
        for (int ib = 0; ib < 8; ++ib) {
            ls[ib] = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0xFu) |
                                      (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
            w0[ib] = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4));
            w1[ib] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4));
            aw0[ib] = _mm_sign_epi8(w0[ib], w0[ib]);
            aw1[ib] = _mm_sign_epi8(w1[ib], w1[ib]);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32));
                const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16));
                const int32_t iv = hsum_i32_128(_mm_add_epi32(dot_i8x16_vec(aw0[ib], w0[ib], a0),
                                                              dot_i8x16_vec(aw1[ib], w1[ib], a1)));
                sum_i += ls[ib] * iv;
            }
            acc[t] += ab.d * d * static_cast<float>(sum_i);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq2_xxs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                              float* out, int out_stride, int r) noexcept {
    const __m128i bm = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                     1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    const __m128i dup8 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i ones8 = _mm_set1_epi8(1);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 66;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux[2];
            std::memcpy(aux, qs + ib * 8, 8);
            const auto* aux8 = reinterpret_cast<const uint8_t*>(aux);
            const float db = d * (0.5f + static_cast<float>(aux[1] >> 28)) * 0.25f;
            const __m128i g01 = _mm_set_epi64x(static_cast<long long>(iq2xxs_grid[aux8[1]]),
                                               static_cast<long long>(iq2xxs_grid[aux8[0]]));
            const __m128i g23 = _mm_set_epi64x(static_cast<long long>(iq2xxs_grid[aux8[3]]),
                                               static_cast<long long>(iq2xxs_grid[aux8[2]]));
            const __m128i m01 = make_sign_mult16(ksigns_iq2xs[(aux[1] >> 0) & 127u],
                                                 ksigns_iq2xs[(aux[1] >> 7) & 127u], bm, dup8, ones8);
            const __m128i m23 = make_sign_mult16(ksigns_iq2xs[(aux[1] >> 14) & 127u],
                                                 ksigns_iq2xs[(aux[1] >> 21) & 127u], bm, dup8, ones8);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m128i a01 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32)), m01);
                const __m128i a23 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16)), m23);
                const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(g01, a01),
                                                                dot_u8_i8x16_vec(g23, a23)));
                acc[t] += ab.d * db * static_cast<float>(isum);
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq2_xs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                             float* out, int out_stride, int r) noexcept {
    const __m128i bm = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                     1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    const __m128i dup8 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i ones8 = _mm_set1_epi8(1);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 74;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* sc = blk + 66;
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0xFu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            const uint16_t q0 = load_u16(qs + (4 * ib + 0) * 2);
            const uint16_t q1 = load_u16(qs + (4 * ib + 1) * 2);
            const uint16_t q2 = load_u16(qs + (4 * ib + 2) * 2);
            const uint16_t q3 = load_u16(qs + (4 * ib + 3) * 2);
            const __m128i g01 = _mm_set_epi64x(static_cast<long long>(iq2xs_grid[q1 & 511u]),
                                               static_cast<long long>(iq2xs_grid[q0 & 511u]));
            const __m128i g23 = _mm_set_epi64x(static_cast<long long>(iq2xs_grid[q3 & 511u]),
                                               static_cast<long long>(iq2xs_grid[q2 & 511u]));
            const __m128i m01 = make_sign_mult16(ksigns_iq2xs[q0 >> 9], ksigns_iq2xs[q1 >> 9], bm, dup8, ones8);
            const __m128i m23 = make_sign_mult16(ksigns_iq2xs[q2 >> 9], ksigns_iq2xs[q3 >> 9], bm, dup8, ones8);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m128i a01 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32)), m01);
                const __m128i a23 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16)), m23);
                const int32_t i0 = dot_u8_i8x16_sse(g01, a01);
                const int32_t i1 = dot_u8_i8x16_sse(g23, a23);
                acc[t] += ab.d * (db0 * static_cast<float>(i0) + db1 * static_cast<float>(i1));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq2_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i bm = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                     1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    const __m128i dup8 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i ones8 = _mm_set1_epi8(1);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 82;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* signs = blk + 34;
        const uint8_t* qh = blk + 66;
        const uint8_t* sc = blk + 74;
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0xFu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            const uint32_t qhb = qh[ib];
            const __m128i g01 = _mm_set_epi64x(
                static_cast<long long>(iq2s_grid[qs[1] | ((qhb << 6) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[0] | ((qhb << 8) & 0x300u)]));
            const __m128i g23 = _mm_set_epi64x(
                static_cast<long long>(iq2s_grid[qs[3] | ((qhb << 2) & 0x300u)]),
                static_cast<long long>(iq2s_grid[qs[2] | ((qhb << 4) & 0x300u)]));
            const __m128i m01 = make_sign_mult16(signs[0], signs[1], bm, dup8, ones8);
            const __m128i m23 = make_sign_mult16(signs[2], signs[3], bm, dup8, ones8);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m128i a01 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32)), m01);
                const __m128i a23 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16)), m23);
                const int32_t i0 = dot_u8_i8x16_sse(g01, a01);
                const int32_t i1 = dot_u8_i8x16_sse(g23, a23);
                acc[t] += ab.d * (db0 * static_cast<float>(i0) + db1 * static_cast<float>(i1));
            }
            qs += 4; signs += 4;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq3_xxs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                              float* out, int out_stride, int r) noexcept {
    const __m128i bm = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                     1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    const __m128i dup8 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i ones8 = _mm_set1_epi8(1);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 98;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = load_u32(ss + 4 * ib);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const __m128i g01 = _mm_setr_epi32(
                static_cast<int>(iq3xxs_grid[qs[0]]), static_cast<int>(iq3xxs_grid[qs[1]]),
                static_cast<int>(iq3xxs_grid[qs[2]]), static_cast<int>(iq3xxs_grid[qs[3]]));
            const __m128i g23 = _mm_setr_epi32(
                static_cast<int>(iq3xxs_grid[qs[4]]), static_cast<int>(iq3xxs_grid[qs[5]]),
                static_cast<int>(iq3xxs_grid[qs[6]]), static_cast<int>(iq3xxs_grid[qs[7]]));
            const __m128i m01 = make_sign_mult16(ksigns_iq2xs[(aux >> 0) & 127u],
                                                 ksigns_iq2xs[(aux >> 7) & 127u], bm, dup8, ones8);
            const __m128i m23 = make_sign_mult16(ksigns_iq2xs[(aux >> 14) & 127u],
                                                 ksigns_iq2xs[(aux >> 21) & 127u], bm, dup8, ones8);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m128i a01 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32)), m01);
                const __m128i a23 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16)), m23);
                const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(g01, a01),
                                                                dot_u8_i8x16_vec(g23, a23)));
                acc[t] += ab.d * db * static_cast<float>(isum);
            }
            qs += 8;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq3_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i bm = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                     1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    const __m128i dup8 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i ones8 = _mm_set1_epi8(1);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 110;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* sc = blk + 106;
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sbyte = sc[ib / 2];
            const float db = d * static_cast<float>(1 + 2 * ((ib & 1) ? (sbyte >> 4) : (sbyte & 0xFu)));
            const uint32_t qhb = qh[ib];
            const __m128i g01 = _mm_setr_epi32(
                static_cast<int>(iq3s_grid[qs[0] | ((qhb << 8) & 256u)]),
                static_cast<int>(iq3s_grid[qs[1] | ((qhb << 7) & 256u)]),
                static_cast<int>(iq3s_grid[qs[2] | ((qhb << 6) & 256u)]),
                static_cast<int>(iq3s_grid[qs[3] | ((qhb << 5) & 256u)]));
            const __m128i g23 = _mm_setr_epi32(
                static_cast<int>(iq3s_grid[qs[4] | ((qhb << 4) & 256u)]),
                static_cast<int>(iq3s_grid[qs[5] | ((qhb << 3) & 256u)]),
                static_cast<int>(iq3s_grid[qs[6] | ((qhb << 2) & 256u)]),
                static_cast<int>(iq3s_grid[qs[7] | ((qhb << 1) & 256u)]));
            const __m128i m01 = make_sign_mult16(signs[0], signs[1], bm, dup8, ones8);
            const __m128i m23 = make_sign_mult16(signs[2], signs[3], bm, dup8, ones8);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m128i a01 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32)), m01);
                const __m128i a23 = _mm_sign_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16)), m23);
                const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_u8_i8x16_vec(g01, a01),
                                                                dot_u8_i8x16_vec(g23, a23)));
                acc[t] += ab.d * db * static_cast<float>(isum);
            }
            qs += 8; signs += 4;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq1_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 50;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qhp = blk + 34;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qhv = load_u16(qhp + ib * 2);
            const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
            const float delta = (qhv & 0x8000u) ? -kIq1Delta : kIq1Delta;
            const __m128i gw0 = _mm_set_epi64x(
                static_cast<long long>(iq1s_grid[qs[1] | (((qhv >> 3) & 7u) << 8)]),
                static_cast<long long>(iq1s_grid[qs[0] | (((qhv >> 0) & 7u) << 8)]));
            const __m128i gw1 = _mm_set_epi64x(
                static_cast<long long>(iq1s_grid[qs[3] | (((qhv >> 9) & 7u) << 8)]),
                static_cast<long long>(iq1s_grid[qs[2] | (((qhv >> 6) & 7u) << 8)]));
            const __m128i aw0 = _mm_sign_epi8(gw0, gw0);
            const __m128i aw1 = _mm_sign_epi8(gw1, gw1);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32));
                const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16));
                const int32_t isum = hsum_i32_128(_mm_add_epi32(dot_i8x16_vec(aw0, gw0, a0),
                                                                dot_i8x16_vec(aw1, gw1, a1)));
                const int32_t asum = ab.bsums[ib * 2 + 0] + ab.bsums[ib * 2 + 1];
                acc[t] += ab.d * dl * (static_cast<float>(isum) + delta * static_cast<float>(asum));
            }
            qs += 4;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq1_m_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 56;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        uint16_t sc[4];
        for (int k = 0; k < 4; ++k) sc[k] = load_u16(blk + 48 + k * 2);
        const uint16_t d_bits = static_cast<uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = fp16_to_f32_scalar(d_bits);
        for (int ib = 0; ib < 8; ++ib) {
            const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7u) + 1);
            const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7u) + 1);
            const __m128i gw0 = _mm_set_epi64x(
                static_cast<long long>(iq1s_grid[qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u)]),
                static_cast<long long>(iq1s_grid[qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u)]));
            const __m128i gw1 = _mm_set_epi64x(
                static_cast<long long>(iq1s_grid[qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u)]),
                static_cast<long long>(iq1s_grid[qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u)]));
            const __m128i aw0 = _mm_sign_epi8(gw0, gw0);
            const __m128i aw1 = _mm_sign_epi8(gw1, gw1);
            const float del[4] = {
                (qh[0] & 0x08u) ? -kIq1Delta : kIq1Delta,
                (qh[0] & 0x80u) ? -kIq1Delta : kIq1Delta,
                (qh[1] & 0x08u) ? -kIq1Delta : kIq1Delta,
                (qh[1] & 0x80u) ? -kIq1Delta : kIq1Delta,
            };
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32));
                const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab.qs + ib * 32 + 16));
                const int32_t i0 = hsum_i32_128(dot_i8x16_vec(aw0, gw0, a0));
                const int32_t i1 = hsum_i32_128(dot_i8x16_vec(aw1, gw1, a1));
                const __m128i s01 = _mm_hadd_epi32(_mm_madd_epi16(_mm_maddubs_epi16(ones8, a0), ones16),
                                                   _mm_madd_epi16(_mm_maddubs_epi16(ones8, a1), ones16));
                const int32_t as0 = _mm_cvtsi128_si32(s01);
                const int32_t as1 = _mm_extract_epi32(s01, 1);
                const int32_t as2 = _mm_extract_epi32(s01, 2);
                const int32_t as3 = _mm_extract_epi32(s01, 3);
                acc[t] += ab.d * (dl1 * (static_cast<float>(i0) + del[0] * as0 + del[1] * as1) +
                                  dl2 * (static_cast<float>(i1) + del[2] * as2 + del[3] * as3));
            }
            qs += 4; qh += 2;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
void dispatch_rows_nt(int qtype, const uint8_t* wb, size_t rb, int n_in, int r0, int r1,
                      const CpuFfnActBuf& act, int t0, float* out, int out_stride) noexcept {
    const int nb32 = n_in / 32;
    const int nb64 = n_in / 64;
    const int nsb  = n_in / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = wb + static_cast<size_t>(r) * rb;
        switch (qtype) {
            case kQTypeF32:     dot_row_f32_t<NT>(wr, n_in, act, t0, out, out_stride, r); break;
            case kQTypeF16:     dot_row_f16_t<NT>(wr, n_in, act, t0, out, out_stride, r); break;
            case kQTypeBF16:    dot_row_bf16_t<NT>(wr, n_in, act, t0, out, out_stride, r); break;
            case kQTypeQ8_0:    dot_row_q8_0_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ4_0:    dot_row_q4_0_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ4_1:    dot_row_q4_1_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ5_0:    dot_row_q5_0_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ5_1:    dot_row_q5_1_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ2_0:    dot_row_q2_0_t<NT>(wr, nb64, act, t0, out, out_stride, r); break;
            case kQTypeMXFP4:   dot_row_mxfp4_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeNVFP4:   dot_row_nvfp4_t<NT>(wr, nb64, act, t0, out, out_stride, r); break;
            case kQTypeIQ4_NL:  dot_row_iq4_nl_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ2_K:    dot_row_q2_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ3_K:    dot_row_q3_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ4_K:    dot_row_q4_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ5_K:    dot_row_q5_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ6_K:    dot_row_q6_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ2_XXS: dot_row_iq2_xxs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ2_XS:  dot_row_iq2_xs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ2_S:   dot_row_iq2_s_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ3_XXS: dot_row_iq3_xxs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ3_S:   dot_row_iq3_s_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ1_S:   dot_row_iq1_s_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ1_M:   dot_row_iq1_m_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ4_XS:  dot_row_iq4_xs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            default: break;
        }
    }
}

} // namespace

bool quantize_acts_sse42(const float* x_f32, int T, int K,
                         bool need_q80, bool need_q8k, CpuFfnActBuf& out) {
    out.T = T;
    out.K = K;
    out.f32 = x_f32;
    out.has_q80 = need_q80 && (K % 32 == 0);
    out.has_q8k = need_q8k && (K % 256 == 0);
    const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 c_lo = _mm_set1_ps(-127.0f);
    const __m128 c_hi = _mm_set1_ps(127.0f);

    if (out.has_q80) {
        const int nb = K / 32;
        out.q80.resize(static_cast<size_t>(T) * nb);
        for (int t = 0; t < T; ++t) {
            const float* xt = x_f32 + static_cast<size_t>(t) * K;
            ActQ8_0Block* dst = out.q80.data() + static_cast<size_t>(t) * nb;
            for (int b = 0; b < nb; ++b) {
                const float* xb = xt + b * 32;
                __m128 vm = _mm_setzero_ps();
                for (int j = 0; j < 32; j += 4) {
                    vm = _mm_max_ps(vm, _mm_and_ps(_mm_loadu_ps(xb + j), abs_mask));
                }
                const float amax = hmax_f32_sse(vm);
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const __m128 vid = _mm_set1_ps(id);
                __m128i qi[8];
                for (int j = 0; j < 8; ++j) {
                    __m128 v = _mm_mul_ps(_mm_loadu_ps(xb + j * 4), vid);
                    v = _mm_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    v = _mm_min_ps(_mm_max_ps(v, c_lo), c_hi);
                    qi[j] = _mm_cvtps_epi32(v);
                }
                const __m128i p0 = _mm_packs_epi16(_mm_packs_epi32(qi[0], qi[1]),
                                                   _mm_packs_epi32(qi[2], qi[3]));
                const __m128i p1 = _mm_packs_epi16(_mm_packs_epi32(qi[4], qi[5]),
                                                   _mm_packs_epi32(qi[6], qi[7]));
                _mm_store_si128(reinterpret_cast<__m128i*>(dst[b].qs), p0);
                _mm_store_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), p1);
                const int32_t s0 = hsum_i32_128(_mm_add_epi32(_mm_add_epi32(qi[0], qi[1]),
                                                              _mm_add_epi32(qi[2], qi[3])));
                const int32_t s1 = hsum_i32_128(_mm_add_epi32(_mm_add_epi32(qi[4], qi[5]),
                                                              _mm_add_epi32(qi[6], qi[7])));
                dst[b].d = d;
                dst[b].s16[0] = static_cast<int16_t>(s0);
                dst[b].s16[1] = static_cast<int16_t>(s1);
                dst[b].s = s0 + s1;
            }
        }
    }
    if (out.has_q8k) {
        const int nsb = K / 256;
        out.q8k.resize(static_cast<size_t>(T) * nsb);
        for (int t = 0; t < T; ++t) {
            const float* xt = x_f32 + static_cast<size_t>(t) * K;
            ActQ8_KBlock* dst = out.q8k.data() + static_cast<size_t>(t) * nsb;
            for (int sb = 0; sb < nsb; ++sb) {
                const float* xb = xt + sb * 256;
                __m128 vm = _mm_setzero_ps();
                for (int j = 0; j < 256; j += 4) {
                    vm = _mm_max_ps(vm, _mm_and_ps(_mm_loadu_ps(xb + j), abs_mask));
                }
                const float amax = hmax_f32_sse(vm);
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const __m128 vid = _mm_set1_ps(id);
                dst[sb].d = d;
                for (int g = 0; g < 16; ++g) {
                    const float* xg = xb + g * 16;
                    __m128i qi[4];
                    for (int j = 0; j < 4; ++j) {
                        __m128 v = _mm_mul_ps(_mm_loadu_ps(xg + j * 4), vid);
                        v = _mm_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                        v = _mm_min_ps(_mm_max_ps(v, c_lo), c_hi);
                        qi[j] = _mm_cvtps_epi32(v);
                    }
                    const __m128i p8 = _mm_packs_epi16(_mm_packs_epi32(qi[0], qi[1]),
                                                       _mm_packs_epi32(qi[2], qi[3]));
                    _mm_store_si128(reinterpret_cast<__m128i*>(dst[sb].qs + g * 16), p8);
                    dst[sb].bsums[g] = static_cast<int16_t>(
                        hsum_i32_128(_mm_add_epi32(_mm_add_epi32(qi[0], qi[1]),
                                                   _mm_add_epi32(qi[2], qi[3]))));
                }
            }
        }
    }
    return true;
}

bool dot_rows_tile_sse42(int qtype, const void* w_data, size_t w_row_bytes,
                         int n_in, int r0, int r1,
                         const CpuFfnActBuf& act, int t0, int nt,
                         float* out, int out_stride) {
    if (!cpu_ffn_supported_qtype(qtype)) return false;
    const auto* wb = static_cast<const uint8_t*>(w_data);
    int ti = 0;
    while (ti < nt) {
        const int rem = nt - ti;
        float* o_ptr = out + static_cast<size_t>(ti) * out_stride;
        if (rem >= 8) {
            dispatch_rows_nt<8>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 8;
        } else if (rem >= 4) {
            dispatch_rows_nt<4>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 4;
        } else if (rem >= 2) {
            dispatch_rows_nt<2>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 2;
        } else {
            dispatch_rows_nt<1>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 1;
        }
    }
    return true;
}

} // namespace strata::glimmer::detail

#else

namespace strata::glimmer::detail {

bool quantize_acts_sse42(const float*, int, int, bool, bool, CpuFfnActBuf&) { return false; }
bool dot_rows_tile_sse42(int, const void*, size_t, int, int, int,
                         const CpuFfnActBuf&, int, int, float*, int) { return false; }

} // namespace strata::glimmer::detail

#endif

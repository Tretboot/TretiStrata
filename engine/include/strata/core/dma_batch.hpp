#pragma once
// dma_batch.hpp - independent host-to-device blob copies as one submission: copy_blobs.
//
// The batched path is midhatn's (PR #807, MIT-compatible contribution): cudaMemcpyBatchAsync for independent
// pinned expert uploads on CUDA 13+, with the Windows alias lookup it found necessary.  eddoursul's fork (F12) uses
// the same call for the adaptive tier's and the prefetch's copies: under WDDM a copy submitted alone raises an
// interrupt when it lands, on the processor its GPU's interrupts go to; a batch raises one.
//
// Modes (STRATA_DMA_BATCH, read once; `dma_batch_mode()`):
//   0  one cudaMemcpyAsync per blob: exactly the loop the engine always ran
//   1  cudaMemcpyBatchAsync (CUDA 13+, groups of 2..128), the copies in any order, the batch in the stream's
//   2  as 1, plus CUDA 13.4's cudaMemcpyFlagPreferOverlapWithCompute (a hint)
// Every other build (HIP, CUDA before 13) and every single copy or group over 128 takes the loop.  A batch the
// runtime refuses is redone as the loop (with one warning), never dropped: readiness is signalled only for
// uploads that were submitted.
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::core {

/// The mode: STRATA_DMA_BATCH (0, 1, 2); unset = the engine's default (`default_mode`, set at the call site's first
/// use; 0 until a measured win makes it 1).
inline int dma_batch_mode(int default_mode = 0) {
    static const int mode = [default_mode] {
        const char* e = std::getenv("STRATA_DMA_BATCH");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : default_mode;
    }();
    return mode;
}

/// TretiStrata: opt-in pinned host staging ring for pageable expert DMA (STRATA_DMA_BOUNCE=<MiB>, default 0 = off).
/// On WSL2/WDDM where the driver caps cudaHostRegister at ~1 GiB (STRATA_PCIE_PAGEABLE=1|2), direct cudaMemcpyAsync
/// from pageable host memory serializes inside the CUDA driver.  A small pinned write-combined ring (e.g. 32-48 MiB)
/// fits well under the WDDM pin cap and pipelines host memcpy with true async PCIe DMA per blob.
inline size_t dma_bounce_bytes() {
    static const size_t cap = [] {
        const char* e = std::getenv("STRATA_DMA_BOUNCE");
        if (e == nullptr || e[0] == '\0') return size_t(0);
        const int v = std::atoi(e);
        if (v <= 0) return size_t(0);
        const int mib = v == 1 ? 48 : (v < 4 ? 4 : (v > 256 ? 256 : v));
        return static_cast<size_t>(mib) << 20;
    }();
    return cap;
}

namespace detail {

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
class BounceRing {
public:
    static constexpr size_t kSlots = 128;
    static constexpr size_t kAlign = 4096;

    static BounceRing* for_current_device() {
        const size_t cap = dma_bounce_bytes();
        if (cap == 0) return nullptr;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return nullptr;
        static std::mutex reg_mu;
        static BounceRing* rings[8] = {};
        std::lock_guard<std::mutex> lk(reg_mu);
        if (rings[dev] == nullptr) {
            // Intentionally immortal singleton: avoids cudaFreeHost/cudaEventDestroy during CUDA driver teardown.
            rings[dev] = new BounceRing(cap);
        }
        return rings[dev]->base_ != nullptr ? rings[dev] : nullptr;
    }

    cudaError_t copy_many(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                          cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        const int kick = kick_stride();
        for (size_t i = 0; i < n; ++i) {
            const cudaError_t e = copy_one_locked(dst[i], src[i], bytes[i], stream);
            if (e != cudaSuccess) return e;
            if (kick > 0 && (i == 0 || ((i + 1) % static_cast<size_t>(kick)) == 0)) (void) cudaStreamQuery(stream);
        }
        return cudaSuccess;
    }

    cudaError_t copy_expert_many(uint8_t* dst, const uint8_t* const* src, int n, size_t bytes,
                                 cudaStream_t stream, const unsigned long long* dst2) {
        std::lock_guard<std::mutex> lk(mu_);
        const int kick = kick_stride();
        for (int i = 0; i < n; ++i) {
            void* d_i = (dst2 != nullptr && dst2[i] != 0)
                            ? reinterpret_cast<void*>(static_cast<uintptr_t>(dst2[i]))
                            : static_cast<void*>(dst != nullptr ? (dst + static_cast<size_t>(i) * bytes) : nullptr);
            const cudaError_t e = copy_one_locked(d_i, src[i], bytes, stream);
            if (e != cudaSuccess) return e;
            if (kick > 0 && (i == 0 || ((i + 1) % kick) == 0)) (void) cudaStreamQuery(stream);
        }
        return cudaSuccess;
    }

private:
    struct Slot {
        size_t begin = 0;
        size_t end = 0;
        cudaEvent_t ev = nullptr;
    };

    static int kick_stride() {
        static const int k = [] {
            const char* e = std::getenv("STRATA_DMA_BOUNCE_KICK");
            return e != nullptr && e[0] != '\0' ? std::atoi(e) : 4;
        }();
        return k;
    }

    explicit BounceRing(size_t cap) : cap_(cap) {
        static const bool use_wc = [] {
            const char* e = std::getenv("STRATA_DMA_BOUNCE_WC");
            return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
        }();
        void* mem = nullptr;
        bool wc_ok = false;
        if (use_wc) {
            if (cudaHostAlloc(&mem, cap_, cudaHostAllocWriteCombined) == cudaSuccess && mem != nullptr) {
                wc_ok = true;
            } else {
                (void) cudaGetLastError();
                mem = nullptr;
            }
        }
        if (mem == nullptr) {
            if (cudaHostAlloc(&mem, cap_, cudaHostAllocDefault) != cudaSuccess || mem == nullptr) {
                (void) cudaGetLastError();
                std::fprintf(stderr, "strata DMA: STRATA_DMA_BOUNCE=%zu MiB allocation failed; falling back to direct copies\n",
                             cap_ >> 20);
                return;
            }
        }
        for (size_t i = 0; i < kSlots; ++i) {
            if (cudaEventCreateWithFlags(&slots_[i].ev, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                for (size_t j = 0; j < i; ++j) (void) cudaEventDestroy(slots_[j].ev);
                (void) cudaFreeHost(mem);
                return;
            }
        }
        base_ = static_cast<uint8_t*>(mem);
        std::fprintf(stderr, "strata DMA: pinned bounce ring ON (%zu MiB, %s, kick=%d)\n",
                     cap_ >> 20, wc_ok ? "write-combined" : "default", kick_stride());
    }

    void drain_ready_locked() {
        while (head_ < tail_) {
            const cudaError_t q = cudaEventQuery(slots_[head_ % kSlots].ev);
            if (q == cudaSuccess) {
                ++head_;
            } else {
                if (q != cudaErrorNotReady) (void) cudaGetLastError();
                break;
            }
        }
    }

    bool range_overlaps_locked(size_t pos, size_t end_pos) const {
        for (size_t i = head_; i < tail_; ++i) {
            const Slot& s = slots_[i % kSlots];
            if (s.begin < end_pos && pos < s.end) return true;
        }
        return false;
    }

    cudaError_t copy_one_locked(void* dst_i, const void* src_i, size_t len, cudaStream_t stream) {
        if (len == 0) return cudaSuccess;
        const size_t aligned = (len + kAlign - 1) & ~(kAlign - 1);
        if (aligned > cap_ / 2) {
            return cudaMemcpyAsync(dst_i, src_i, len, cudaMemcpyHostToDevice, stream);
        }
        if (write_pos_ + aligned > cap_) write_pos_ = 0;
        const size_t pos = write_pos_;
        const size_t end_pos = pos + aligned;
        drain_ready_locked();
        while (head_ < tail_ && ((tail_ - head_) >= kSlots || range_overlaps_locked(pos, end_pos))) {
            const cudaError_t we = cudaEventSynchronize(slots_[head_ % kSlots].ev);
            ++head_;
            if (we != cudaSuccess) return we;
        }
        std::memcpy(base_ + pos, src_i, len);
        const cudaError_t ce = cudaMemcpyAsync(dst_i, base_ + pos, len, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) return ce;
        Slot& slot = slots_[tail_ % kSlots];
        const cudaError_t re = cudaEventRecord(slot.ev, stream);
        if (re != cudaSuccess) return re;
        slot.begin = pos;
        slot.end = end_pos;
        ++tail_;
        write_pos_ = end_pos;
        return cudaSuccess;
    }

    std::mutex mu_;
    uint8_t* base_ = nullptr;
    size_t cap_ = 0;
    size_t write_pos_ = 0;
    size_t head_ = 0;
    size_t tail_ = 0;
    Slot slots_[kSlots]{};
};
#endif

// A registered Windows host pointer may differ from its device-visible alias; the batch API needs the alias
// (cudaMemcpyAsync(kind=HostToDevice) resolves it itself).  The experts' blobs are fixed, so each is looked up once.
inline cudaError_t host_alias(const void* p, const void** out) {
    static std::mutex mu;
    static std::unordered_map<const void*, const void*> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = cache.find(p);
        if (it != cache.end()) { *out = it->second; return cudaSuccess; }
    }
    void* alias = nullptr;
    const cudaError_t e = cudaHostGetDevicePointer(&alias, const_cast<void*>(p), 0);
    if (e != cudaSuccess) return e;
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(p, alias);
    *out = alias;
    return cudaSuccess;
}

}  // namespace detail

/// `n` independent copies, dst[i] <- src[i] (bytes[i] each), on `stream`.  The sources are immutable pinned host
/// blobs and the destinations disjoint; the caller keeps them alive until the stream completes.  Ordering with
/// earlier and later work on the stream is that of the copies one by one.  Returns the first error (the loop
/// continues past none: the first failing copy ends it).
inline cudaError_t copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                              cudaStream_t stream, int batch_mode) {
    if (n == 0) return cudaSuccess;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    constexpr size_t cap = 128;
    if (batch_mode != 0 && n > 1 && n <= cap) {
        std::array<const void*, cap> srcs{};
        bool aliased = true;
        for (size_t i = 0; i < n; ++i)
            if (detail::host_alias(src[i], &srcs[i]) != cudaSuccess) { aliased = false; break; }
        if (aliased) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
            if (batch_mode == 2) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
            size_t first = 0;
            std::array<void*, cap> dsts{};
            std::array<size_t, cap> sizes{};
            for (size_t i = 0; i < n; ++i) { dsts[i] = dst[i]; sizes[i] = bytes[i]; }
            const cudaError_t e = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n, &attr, &first, 1, stream);
            if (e == cudaSuccess) return cudaSuccess;
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "strata: cudaMemcpyBatchAsync failed (%s); the uploads go one copy at a time\n",
                             cudaGetErrorString(e));
            }
            (void) cudaGetLastError();
        }
    }
#else
    (void) batch_mode;
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (auto* ring = detail::BounceRing::for_current_device()) {
        return ring->copy_many(dst, src, bytes, n, stream);
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        const cudaError_t e = cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

/// The verifier's form: `n` blobs of `bytes` each into consecutive slots of `dst`
/// (or per-blob `dst2[i]` when `dst2 != nullptr && dst2[i] != 0`).
inline cudaError_t copy_expert_blobs(uint8_t* dst, const uint8_t* const* src, int n, size_t bytes,
                                     cudaStream_t stream, int batch_mode,
                                     const unsigned long long* dst2 = nullptr) {
    if (n <= 0) return cudaSuccess;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (auto* ring = detail::BounceRing::for_current_device()) {
        return ring->copy_expert_many(dst, src, n, bytes, stream, dst2);
    }
#endif
    constexpr size_t cap = 128;
    if (batch_mode == 0 || (size_t) n > cap) {   // the old loop, with no staging of its own
        for (int i = 0; i < n; ++i) {
            uint8_t* d_i = (dst2 != nullptr && dst2[i] != 0)
                               ? reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst2[i]))
                               : (dst != nullptr ? (dst + (size_t) i * bytes) : nullptr);
            const cudaError_t e = cudaMemcpyAsync(d_i, src[i], bytes, cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    void* d[cap] = {};   // plain arrays: nvcc on Linux (13.0, g++) rejects std::array<T, cap> here ("template argument 2 is invalid")
    const void* s[cap] = {};
    size_t b[cap] = {};
    for (int i = 0; i < n; ++i) {
        d[i] = (dst2 != nullptr && dst2[i] != 0)
                   ? reinterpret_cast<void*>(static_cast<uintptr_t>(dst2[i]))
                   : static_cast<void*>(dst != nullptr ? (dst + (size_t) i * bytes) : nullptr);
        s[i] = src[i];
        b[i] = bytes;
    }
    return copy_blobs(d, s, b, (size_t) n, stream, batch_mode);
}

}  // namespace strata::core

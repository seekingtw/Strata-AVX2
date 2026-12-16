#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "strata/kprof.hpp"
#include "strata/core/geometry.hpp"
namespace strata::prefill::bmg_gdn_residual {
constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc;
// 1 work-group of 8 ESIMD threads per token: reads bo once, updates r[HC],
// reduces all HC channels with a single barrier, and writes hi/lo via block_store.
inline void write_norm(sycl::queue &q, float *r, const float *bo, const float *inj, int stride, const float *weight,
                       float eps, float *rs, uint16_t *hi, uint16_t *lo, int rows, int image_stride) {
    if (rows <= 0) return;
    constexpr int NT = 8;
    constexpr int CHUNK = N / NT;
    static_assert(N == NT * CHUNK && CHUNK == 256);
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
        cgh.parallel_for(sycl::nd_range<1>{size_t(rows) * NT, NT}, props,
                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                             using namespace sycl::ext::intel::esimd;
                             slm_init<HC * NT * 16>();
                             const int t = (int) it.get_group(0);
                             const int tid = (int) it.get_local_id(0);
                             const int d0 = tid * CHUNK;
                             simd<float, CHUNK> b = block_load<float, CHUNK>(bo + size_t(t) * N + d0);
                             simd<float, CHUNK> xs[HC];
#pragma unroll
                             for (int c = 0; c < HC; ++c) {
                                 const float e_arg = (-inj[size_t(t) * stride + c] / float(HC)) * 1.4426950408889634f;
                                 const float sc = 2.f / (1.f + exp2(simd<float, 1>(e_arg))[0]);
                                 const size_t row_off = (size_t(t) * HC + c) * N + d0;
                                 simd<float, CHUNK> rv = block_load<float, CHUNK>(r + row_off);
                                 simd<float, CHUNK> x = b * sc + rv;
                                 block_store<float, CHUNK>(r + row_off, x);
                                 xs[c] = x;
                                 const float part = reduce<float>(x * x, std::plus<>());
                                 simd<float, 4> sv_part = 0.f;
                                 sv_part[0] = part;
                                 slm_block_store<float, 4>(uint32_t((c * NT + tid) * 16), sv_part);
                             }
                             barrier();
#pragma unroll
                             for (int c = 0; c < HC; ++c) {
                                 simd<float, 32> sv = slm_block_load<float, 32>(uint32_t(c * NT * 16));
                                 float sum = sv[0] + sv[4] + sv[8] + sv[12] + sv[16] + sv[20] + sv[24] + sv[28];
                                 const float inv = rsqrt(simd<float, 1>(sum / float(N) + eps))[0];
                                 if (tid == 0) rs[size_t(t) * HC + c] = inv;
                                 simd<float, CHUNK> w = block_load<float, CHUNK>(weight + size_t(c) * N + d0);
                                 simd<float, CHUNK> y = xs[c] * (inv * w);
                                 simd<uint32_t, CHUNK> u = y.template bit_cast_view<uint32_t>();
                                 simd<uint16_t, CHUNK> upper = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
                                 const size_t o = size_t(t) * image_stride + c * N + d0;
                                 block_store<uint16_t, CHUNK>(hi + o, upper);
                                 if (lo) {
                                     simd<uint32_t, CHUNK> uf_u = simd<uint32_t, CHUNK>(upper) << 16;
                                     simd<float, CHUNK> uf = uf_u.template bit_cast_view<float>();
                                     simd<float, CHUNK> diff = y - uf;
                                     simd<uint32_t, CHUNK> u2 = diff.template bit_cast_view<uint32_t>();
                                     simd<uint16_t, CHUNK> lower = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                                     block_store<uint16_t, CHUNK>(lo + o, lower);
                                 }
                             }
                         });
    });
}
} // namespace strata::prefill::bmg_gdn_residual

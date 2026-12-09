#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <type_traits>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_fp16.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_fp16.h>
#endif

// Precision policy, stage 0 (compile time): picks the storage types of hydro::FiniteVolume<D, Exec, Riemann, P> (finite_volume.hpp).
// Chosen by --precision in hydro_sedov / hydro_wave3d (run_precision, main); Precision<> is all double.
namespace hydro {

// Tag for the Gradient slot of Precision: FP16 storage of float gradients.
// Used by: Precision (half, gradient_store), FiniteVolume::Sweep (stores), FiniteVolume::FaceFlux (loads).
struct Half {};

// The precision policy P of FiniteVolume; Q, volumes, centroids, W and the sums of the face fluxes are double in every policy.
//   Geometry  face rows the hydro reads (area vector, centroid, owner, neighbour): double, or float rows of the mesh
//   Gradient  gradients, limiter and face-state change: double, float, or Half (float arithmetic, FP16 storage with one
//             power-of-two exponent per group rho, v, P)
//   Flux      the stored face fluxes (per-face loop): double or float, summed in double
//   Riemann   the Riemann solve: double, or float in the frame of the face (flux back to the lab frame in double)
// Used by: FiniteVolume (typedefs Mesh, G, GStore, FluxStore), hydro_sedov run<P, R>, hydro_wave3d run<P>.
template <class Geometry = double, class Gradient = double, class Flux = double, class Riemann = double>
struct Precision {
    static_assert(std::is_same_v<Geometry, double> || std::is_same_v<Geometry, float>, "geometry: double or float");
    static_assert(std::is_same_v<Gradient, double> || std::is_same_v<Gradient, float> || std::is_same_v<Gradient, Half>,
                  "gradient: double, float or Half");
    static_assert(std::is_same_v<Flux, double> || std::is_same_v<Flux, float>, "flux: double or float");
    static_assert(std::is_same_v<Riemann, double> || std::is_same_v<Riemann, float>, "riemann: double or float");
    using geometry = Geometry;
    using gradient = std::conditional_t<std::is_same_v<Gradient, Half>, float, Gradient>;
    using gradient_store = std::conditional_t<std::is_same_v<Gradient, Half>, std::uint16_t, gradient>;
    static constexpr bool half = std::is_same_v<Gradient, Half>;
    using flux = Flux;
    using riemann = Riemann;
};

// The gradients, limiter and face-state change in float, the rest double (`--precision=grad32`; the 3D default until 2026-11-19).
// Used by: DefaultPrecision<2>, run_precision (hydro_sedov, hydro_kh2d), main (hydro_wave3d).
using Grad32 = Precision<double, float>;

// Grad32 with the gradient rows stored as FP16 (one power-of-two exponent per group rho, v, P), float arithmetic (`--precision=grad16`).
// Used by: DefaultPrecision<3>, run_precision (hydro_sedov, hydro_kh2d), main (hydro_wave3d).
using Grad16 = Precision<double, Half>;

// The default P of FiniteVolume (the owner, 2026-11-19): Grad16 in 3D (rows of 32 B instead of Grad32's 64); Grad32 in 2D, where a
// row of 8 values pads to one 32-B sector in float and in FP16 alike, so FP16 saves no bytes and measured 0.4-0.6 % slower. 1D has no
// policies: FiniteVolume<1> computes its gradients in registers inside one fused kernel and stores none, so it stays double.
// Used by: FiniteVolume<D> default argument, run_precision / main (`--precision=default`).
template <int D>
using DefaultPrecision = std::conditional_t<D == 3, Grad16, std::conditional_t<D == 2, Grad32, Precision<>>>;

namespace half {

// float -> IEEE binary16 bits, round to nearest even.
// Used by: FiniteVolume::Sweep (stores each gradient component, scaled by power_of_two(k)).
KOKKOS_INLINE_FUNCTION std::uint16_t from_float(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(f));
#else
    const std::uint32_t x = Kokkos::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const int exponent = static_cast<int>((x >> 23) & 0xff) - 127 + 15;
    std::uint32_t mantissa = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return static_cast<std::uint16_t>(sign | 0x7c00u | (mantissa ? 0x200u : 0u));
    if (exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<std::uint16_t>(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - exponent;
        std::uint32_t h = mantissa >> shift;
        const std::uint32_t rest = mantissa & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rest > halfway || (rest == halfway && (h & 1))) ++h;
        return static_cast<std::uint16_t>(sign | h);
    }
    std::uint32_t h = static_cast<std::uint32_t>(exponent) << 10 | mantissa >> 13;
    const std::uint32_t rest = mantissa & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1))) ++h;
    return static_cast<std::uint16_t>(sign | h);
#endif
}

// IEEE binary16 bits -> float, the inverse of from_float.
// Used by: FiniteVolume::FaceFlux (reads gradients, then multiplies by power_of_two(-k)).
KOKKOS_INLINE_FUNCTION float to_float(std::uint16_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const int exponent = (h >> 10) & 0x1f;
    std::uint32_t mantissa = h & 0x3ffu;
    if (exponent == 0x1f) return Kokkos::bit_cast<float>(sign | 0x7f800000u | mantissa << 13);
    if (exponent == 0) {
        if (mantissa == 0) return Kokkos::bit_cast<float>(sign);
        int e = -1;
        do {
            mantissa <<= 1;
            ++e;
        } while (!(mantissa & 0x400u));
        return Kokkos::bit_cast<float>(sign | static_cast<std::uint32_t>(127 - 15 - e) << 23 | (mantissa & 0x3ffu) << 13);
    }
    return Kokkos::bit_cast<float>(sign | static_cast<std::uint32_t>(exponent - 15 + 127) << 23 | mantissa << 13);
#endif
}

// 2^k for k in [-126, 127].
// Used by: FiniteVolume::Sweep (scale 2^k on store), FiniteVolume::FaceFlux (2^-k on load).
KOKKOS_INLINE_FUNCTION float power_of_two(int k) { return Kokkos::bit_cast<float>(static_cast<std::uint32_t>(k + 127) << 23); }

// The exponent k of a group with largest magnitude m: m 2^k in [2^14, 2^15) (k = 0 for m = 0), within [-114, 126].
// Used by: FiniteVolume::Sweep (m is the largest |gradient| of the group in the cell; k goes to power_of_two).
KOKKOS_INLINE_FUNCTION int group_exponent(float m) {
    if (!(m > 0)) return 0;
    const int e = static_cast<int>((Kokkos::bit_cast<std::uint32_t>(m) >> 23) & 0xff) - 127;
    return Kokkos::clamp(14 - e, -114, 126);
}

// Tilus 32-B fused 3D gradient packing: 15 signed 15-bit block-fixed-point components ([-16383, 16383], 14-bit
// magnitude precision = 8-16x finer than FP16) + 3 signed 8-bit group exponents in 8 x uint32 (32 B, zero exponents_
// array and zero cross-word straddling). Used by: Sweep::store, sweep_lean_cuda_kernel, FaceFlux::gradient.
KOKKOS_INLINE_FUNCTION int group_exponent_15(float m) {
    if (!(m > 0)) return 0;
    const int e = static_cast<int>((Kokkos::bit_cast<std::uint32_t>(m) >> 23) & 0xff) - 127;
    return Kokkos::clamp(13 - e, -114, 126);
}
KOKKOS_INLINE_FUNCTION std::uint32_t quant_s15(float x) {
    const int q = static_cast<int>(Kokkos::round(x));
    const int c = q < -16383 ? -16383 : (q > 16383 ? 16383 : q);
    return static_cast<std::uint32_t>(c) & 0x7fffu;
}
KOKKOS_INLINE_FUNCTION float dequant_s15(std::uint32_t x) {
    return static_cast<float>(static_cast<std::int32_t>(x << 17) >> 17);
}
KOKKOS_INLINE_FUNCTION void pack_tilus_3d(const float (&vals)[15], std::uint32_t (&w)[8]) {
    float largest[3] = {0.0f, 0.0f, 0.0f};
    for (int c = 0; c < 3; ++c) largest[0] = Kokkos::fmax(largest[0], Kokkos::fabs(vals[c]));
    for (int c = 3; c < 12; ++c) largest[1] = Kokkos::fmax(largest[1], Kokkos::fabs(vals[c]));
    for (int c = 12; c < 15; ++c) largest[2] = Kokkos::fmax(largest[2], Kokkos::fabs(vals[c]));
    int k[3];
    float scale[3];
    for (int s = 0; s < 3; ++s) {
        k[s] = group_exponent_15(largest[s]);
        scale[s] = power_of_two(k[s]);
    }
    std::uint32_t u[15];
    for (int c = 0; c < 3; ++c) u[c] = quant_s15(vals[c] * scale[0]);
    for (int c = 3; c < 12; ++c) u[c] = quant_s15(vals[c] * scale[1]);
    for (int c = 12; c < 15; ++c) u[c] = quant_s15(vals[c] * scale[2]);
    const std::uint32_t e0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(k[0]));
    const std::uint32_t e1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(k[1]));
    const std::uint32_t e2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(k[2]));
    w[0] = u[0] | (u[1] << 15) | ((e2 & 3u) << 30);
    w[1] = u[2] | (u[3] << 15) | (((e2 >> 2) & 3u) << 30);
    w[2] = u[4] | (u[5] << 15) | (((e2 >> 4) & 3u) << 30);
    w[3] = u[6] | (u[7] << 15) | (((e2 >> 6) & 3u) << 30);
    w[4] = u[8] | (u[9] << 15);
    w[5] = u[10] | (u[11] << 15);
    w[6] = u[12] | (u[13] << 15);
    w[7] = u[14] | (e0 << 16) | (e1 << 24);
}
KOKKOS_INLINE_FUNCTION void unpack_tilus_3d(const std::uint32_t (&w)[8], float (&out)[15]) {
    const int k0 = static_cast<int>(static_cast<std::int8_t>(w[7] >> 16));
    const int k1 = static_cast<int>(static_cast<std::int8_t>(w[7] >> 24));
    const std::uint32_t e2u = (w[0] >> 30) | ((w[1] >> 28) & 0x0cu) | ((w[2] >> 26) & 0x30u) | ((w[3] >> 24) & 0xc0u);
    const int k2 = static_cast<int>(static_cast<std::int8_t>(e2u));
    const float s0 = power_of_two(-k0), s1 = power_of_two(-k1), s2 = power_of_two(-k2);
    out[0] = dequant_s15(w[0]) * s0;
    out[1] = dequant_s15(w[0] >> 15) * s0;
    out[2] = dequant_s15(w[1]) * s0;
    out[3] = dequant_s15(w[1] >> 15) * s1;
    out[4] = dequant_s15(w[2]) * s1;
    out[5] = dequant_s15(w[2] >> 15) * s1;
    out[6] = dequant_s15(w[3]) * s1;
    out[7] = dequant_s15(w[3] >> 15) * s1;
    out[8] = dequant_s15(w[4]) * s1;
    out[9] = dequant_s15(w[4] >> 15) * s1;
    out[10] = dequant_s15(w[5]) * s1;
    out[11] = dequant_s15(w[5] >> 15) * s1;
    out[12] = dequant_s15(w[6]) * s2;
    out[13] = dequant_s15(w[6] >> 15) * s2;
    out[14] = dequant_s15(w[7]) * s2;
}

// The group (0 rho, 1 velocity, 2 pressure) of gradient component c = D v + a, v the variable, a the axis.
// Used by: FiniteVolume::Sweep and FaceFlux, to pick the scale of component c.
template <int D>
KOKKOS_INLINE_FUNCTION int group(int c) {
    return c < D ? 0 : c < D + D * D ? 1 : 2;
}

}  // namespace half

// Entries of a row of `count` values of type T, padded to whole 32-byte sectors.
// Used by: FiniteVolume (gradient_width, the row length of the gradient array).
template <class T>
constexpr int row_width(int count) {
    constexpr int per_sector = 32 / static_cast<int>(sizeof(T));
    return (count + per_sector - 1) / per_sector * per_sector;
}

// Portable streaming/read-only load & store intrinsics (L2 cache-eviction control on CUDA/HIP).
namespace gpu {
template <class T>
KOKKOS_INLINE_FUNCTION T ld_ro(const T* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}
template <class T>
KOKKOS_INLINE_FUNCTION T ld_cs(const T* p) {
#if defined(__CUDA_ARCH__)
    return __ldcs(p);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}
template <class T>
KOKKOS_INLINE_FUNCTION void st_cs(T* p, T v) {
#if defined(__CUDA_ARCH__)
    __stcs(p, v);
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_nontemporal_store(v, p);
#else
    *p = v;
#endif
}
}  // namespace gpu

}  // namespace hydro

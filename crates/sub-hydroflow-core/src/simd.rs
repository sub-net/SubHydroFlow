//! Contiguous row kernels. No FMA contraction or changes to summation order.
use crate::{H_DRY, MAX_SPEED_MS};

fn slope_scalar(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64]) {
    for (i, v) in out.iter_mut().enumerate() {
        let l = b[i] - a[i];
        let r = c[i] - b[i];
        *v = if l.signum() != r.signum() {
            0.0
        } else if l.abs() < r.abs() {
            l
        } else {
            r
        };
    }
}

fn horizon_scalar(out: &mut [f32], base: &[f32], other: &[f32], scale: f32) {
    for ((a, &b), &v) in out.iter_mut().zip(base).zip(other) {
        *a = a.max((v - b) * scale);
    }
}

fn sor_scalar(out: &mut [f32], sources: [&[f32]; 4], weights: [&[f32]; 5]) {
    for (i, v) in out.iter_mut().enumerate() {
        let mut avg = 0.0;
        for d in 0..4 {
            avg += weights[d][i] * sources[d][i];
        }
        *v = (*v + weights[4][i] * (avg - *v)).clamp(0.0, 1.0);
    }
}

// Dry and missing cells have zero discharge by construction.
fn velocity_scalar(out: &mut [f64], h: &[f64], q: &[f64]) {
    for ((v, &depth), &flow) in out.iter_mut().zip(h).zip(q) {
        *v = (flow / depth.max(H_DRY)).clamp(-MAX_SPEED_MS, MAX_SPEED_MS);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! available {
    ($feature:tt) => {{
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!($feature)
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(target_feature = $feature)
        }
    }};
}

macro_rules! dispatch {
    ($kernel:ident,$scalar:ident,$($arg:ident),+) => {{
        #[cfg(all(feature="simd",target_arch="x86_64",target_feature="sse2"))]
        {
            // SAFETY: feature checks precede calls. Wrappers validate all lane counts,
            // Rust borrows exclude output aliasing, and kernels use unaligned accesses.
            unsafe {
                if available!("avx512f"){return x86::wide::$kernel($($arg),+);}
                if available!("avx2"){return x86::avx::$kernel($($arg),+);}
                if available!("sse4.1"){return x86::sse41::$kernel($($arg),+);}
                x86::sse::$kernel($($arg),+)
            }
        }
        #[cfg(any(all(feature="simd",target_arch="aarch64",target_feature="neon"),all(feature="simd",target_arch="wasm32",target_feature="simd128")))]
        {
            // SAFETY: compile-time target feature, disjoint checked slices and
            // complete unaligned vectors only, followed by a scalar tail.
            unsafe { native::lanes::$kernel($($arg),+) }
        }
        #[cfg(not(any(all(feature="simd",target_arch="x86_64",target_feature="sse2"),all(feature="simd",target_arch="aarch64",target_feature="neon"),all(feature="simd",target_arch="wasm32",target_feature="simd128"))))]
        { $scalar($($arg),+) }
    }};
}

fn half_scalar(out: &mut [u16], input: &[f32]) {
    for (dst, &x) in out.iter_mut().zip(input) {
        *dst = crate::f32_to_f16(x);
    }
}

pub(crate) fn half(out: &mut [u16], input: &[f32]) {
    assert_eq!(input.len(), out.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: check the conversion and NaN handling features for each path.
    // The kernels only read and write complete, equal-length chunks.
    unsafe {
        if available!("avx512f")
            && available!("avx512bw")
            && available!("avx512vl")
            && available!("gfni")
        {
            return x86::half_wide(out, input);
        }
        if available!("avx2") && available!("f16c") {
            return x86::half_avx(out, input);
        }
    }
    half_scalar(out, input);
}

pub(crate) fn slope(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64]) {
    assert!(a.len() == out.len() && b.len() == out.len() && c.len() == out.len());
    dispatch!(slope, slope_scalar, out, a, b, c)
}
pub(crate) fn horizon(out: &mut [f32], base: &[f32], other: &[f32], scale: f32) {
    assert!(base.len() == out.len() && other.len() == out.len());
    dispatch!(horizon, horizon_scalar, out, base, other, scale)
}
pub(crate) fn velocity(out: &mut [f64], h: &[f64], q: &[f64]) {
    assert!(h.len() == out.len() && q.len() == out.len());
    dispatch!(velocity, velocity_scalar, out, h, q)
}
pub(crate) fn sor(out: &mut [f32], sources: [&[f32]; 4], weights: [&[f32]; 5]) {
    assert!(sources.iter().chain(&weights).all(|s| s.len() == out.len()));
    dispatch!(sor, sor_scalar, out, sources, weights)
}

#[cfg(feature = "simd")]
#[allow(unused_macros)]
macro_rules! rows {
    ($name:ident,$isa:literal,$n:literal,
     $load:ident,$store:ident,$set:ident,$add:ident,$sub:ident,$mul:ident,$min:ident,$max:ident,
     $load_d:ident,$store_d:ident,$set_d:ident,$div_d:ident,$min_d:ident,$max_d:ident,$add_d:ident,$sub_d:ident) => {
        pub(crate) mod $name {
            use super::*;
            #[target_feature(enable=$isa)]
            pub(crate) unsafe fn slope(out: &mut [f64], a: &[f64], b: &[f64], c: &[f64]) {
                let mut i = 0;
                // SAFETY: dispatch verifies ISA, and each unaligned vector fits
                // all four checked slices. Output cannot alias any input.
                unsafe {
                    let zero = $set_d(0.0);
                    while i + $n / 2 <= out.len() {
                        let center = $load_d(b.as_ptr().add(i).cast());
                        let l = $sub_d(center, $load_d(a.as_ptr().add(i).cast()));
                        let r = $sub_d($load_d(c.as_ptr().add(i).cast()), center);
                        let v = $add_d($max_d(zero, $min_d(l, r)), $min_d(zero, $max_d(l, r)));
                        $store_d(out.as_mut_ptr().add(i).cast(), v);
                        i += $n / 2;
                    }
                }
                slope_scalar(&mut out[i..], &a[i..], &b[i..], &c[i..])
            }
            #[target_feature(enable=$isa)]
            pub(crate) unsafe fn horizon(out: &mut [f32], base: &[f32], other: &[f32], scale: f32) {
                let mut i = 0;
                // SAFETY: dispatch guarantees ISA and equal slice lengths. The loop
                // bounds every unaligned load/store. Only out is uniquely borrowed.
                unsafe {
                    let k = $set(scale);
                    // Max is idempotent. Cover the tail with a final overlapping
                    // vector instead of falling back to up to 15 scalar lanes.
                    while out.len() >= $n && i < out.len() {
                        i = i.min(out.len() - $n);
                        let a = $load(out.as_ptr().add(i).cast());
                        let b = $load(base.as_ptr().add(i).cast());
                        let v = $load(other.as_ptr().add(i).cast());
                        $store(out.as_mut_ptr().add(i).cast(), $max($mul($sub(v, b), k), a));
                        i += $n;
                    }
                }
                horizon_scalar(&mut out[i..], &base[i..], &other[i..], scale)
            }
            #[target_feature(enable=$isa)]
            pub(crate) unsafe fn sor(out: &mut [f32], sources: [&[f32]; 4], weights: [&[f32]; 5]) {
                let mut i = 0;
                // SAFETY: ISA checked at dispatch. The checked equal-length inputs
                // are disjoint from out. Each unaligned access fits a full vector.
                unsafe {
                    while i + $n <= out.len() {
                        let mut avg = $set(0.0);
                        for d in 0..4 {
                            let w = $load(weights[d].as_ptr().add(i).cast());
                            let p = $load(sources[d].as_ptr().add(i).cast());
                            avg = $add(avg, $mul(w, p));
                        }
                        let v = $load(out.as_ptr().add(i).cast());
                        let omega = $load(weights[4].as_ptr().add(i).cast());
                        let next = $add(v, $mul(omega, $sub(avg, v)));
                        $store(
                            out.as_mut_ptr().add(i).cast(),
                            $min($set(1.0), $max($set(0.0), next)),
                        );
                        i += $n;
                    }
                }
                sor_scalar(
                    &mut out[i..],
                    sources.map(|s| &s[i..]),
                    weights.map(|s| &s[i..]),
                )
            }
            #[target_feature(enable=$isa)]
            pub(crate) unsafe fn velocity(out: &mut [f64], h: &[f64], q: &[f64]) {
                let mut i = 0;
                // SAFETY: ISA checked by dispatch. Inputs match the non-aliasing
                // output length. Each unaligned f64 vector uses half as many lanes.
                unsafe {
                    while i + $n / 2 <= out.len() {
                        let depth = $load_d(h.as_ptr().add(i).cast());
                        let flow = $load_d(q.as_ptr().add(i).cast());
                        let v = $div_d(flow, $max_d(depth, $set_d(H_DRY)));
                        $store_d(
                            out.as_mut_ptr().add(i).cast(),
                            $max_d($set_d(-MAX_SPEED_MS), $min_d($set_d(MAX_SPEED_MS), v)),
                        );
                        i += $n / 2;
                    }
                }
                velocity_scalar(&mut out[i..], &h[i..], &q[i..])
            }
        }
    };
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
    pub(super) fn half_wide(out: &mut [u16], input: &[f32]) {
        let (src, rest) = input.as_chunks::<16>();
        let (dst, tail) = out.as_chunks_mut::<16>();
        for (x, y) in src.iter().zip(dst) {
            // SAFETY: full unaligned arrays of 16 f32 and 16 u16 respectively.
            unsafe {
                let v = _mm512_loadu_ps(x.as_ptr());
                let h = _mm512_cvtps_ph::<0>(v);
                let nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                // Keep only bit 7 of each high byte, XOR in the canonical
                // quiet NaN exponent/mantissa and zero all low bytes.
                let canonical = _mm256_maskz_gf2p8affine_epi64_epi8::<0x7e>(
                    0xaaaa_aaaa,
                    h,
                    _mm256_set1_epi64x(0x80),
                );
                _mm256_storeu_si256(
                    y.as_mut_ptr().cast(),
                    _mm256_mask_mov_epi16(h, nan, canonical),
                );
            }
        }
        half_scalar(tail, rest);
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(super) fn half_avx(out: &mut [u16], input: &[f32]) {
        let (src, rest) = input.as_chunks::<8>();
        let (dst, tail) = out.as_chunks_mut::<8>();
        for (x, y) in src.iter().zip(dst) {
            // SAFETY: full unaligned arrays of eight f32 and eight u16.
            unsafe {
                let v = _mm256_loadu_ps(x.as_ptr());
                let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v);
                let canonical = _mm256_or_ps(
                    _mm256_and_ps(v, _mm256_set1_ps(-0.0)),
                    _mm256_set1_ps(f32::NAN),
                );
                let h = _mm256_cvtps_ph::<0>(_mm256_blendv_ps(v, canonical, nan));
                _mm_storeu_si128(y.as_mut_ptr().cast(), h);
            }
        }
        half_scalar(tail, rest);
    }

    // Eight independent HLL faces. Mask dry and supercritical lanes before
    // choosing the upwind or intermediate flux, avoiding 0/0 on dry faces.
    #[target_feature(enable = "avx512f")]
    pub(super) fn hll(data: &[[f64; 8]; 8]) -> [[f64; 8]; 5] {
        // SAFETY: caller verifies AVX-512F. Each unaligned load spans exactly
        // one initialized array, and all stores target disjoint local arrays.
        unsafe {
            let [hl, ul, vl, zl, hr, ur, vr, zr] =
                data.each_ref().map(|a| _mm512_loadu_pd(a.as_ptr()));
            let zero = _mm512_setzero_pd();
            let dry = _mm512_set1_pd(H_DRY);
            let g = _mm512_set1_pd(crate::GRAVITY);
            let half_g = _mm512_set1_pd(0.5 * crate::GRAVITY);
            let z = _mm512_max_pd(zl, zr);
            let l = _mm512_max_pd(zero, _mm512_sub_pd(_mm512_add_pd(hl, zl), z));
            let r = _mm512_max_pd(zero, _mm512_sub_pd(_mm512_add_pd(hr, zr), z));
            let pl = _mm512_mul_pd(_mm512_mul_pd(half_g, l), l);
            let pr = _mm512_mul_pd(_mm512_mul_pd(half_g, r), r);
            let dl = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(l, dry);
            let dr = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(r, dry);
            let cl = _mm512_sqrt_pd(_mm512_mul_pd(g, l));
            let cr = _mm512_sqrt_pd(_mm512_mul_pd(g, r));
            let ll = _mm512_sub_pd(ul, cl);
            let rr = _mm512_add_pd(ur, cr);
            let sl = _mm512_mask_blend_pd(
                dl,
                _mm512_mask_blend_pd(dr, _mm512_min_pd(ll, _mm512_sub_pd(ur, cr)), ll),
                _mm512_sub_pd(ur, _mm512_add_pd(cr, cr)),
            );
            let sr = _mm512_mask_blend_pd(
                dl,
                _mm512_mask_blend_pd(
                    dr,
                    _mm512_max_pd(rr, _mm512_add_pd(ul, cl)),
                    _mm512_add_pd(ul, _mm512_add_pd(cl, cl)),
                ),
                rr,
            );
            let left = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(sl, zero);
            let right = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(sr, zero);
            let inv = _mm512_maskz_div_pd(
                !(left | right | (dl & dr)),
                _mm512_set1_pd(1.0),
                _mm512_sub_pd(sr, sl),
            );
            let solve = |a, b, fa, fb| {
                let flux = _mm512_mul_pd(
                    _mm512_add_pd(
                        _mm512_sub_pd(_mm512_mul_pd(sr, fa), _mm512_mul_pd(sl, fb)),
                        _mm512_mul_pd(_mm512_mul_pd(sl, sr), _mm512_sub_pd(b, a)),
                    ),
                    inv,
                );
                _mm512_maskz_mov_pd(
                    !(dl & dr),
                    _mm512_mask_blend_pd(left, _mm512_mask_blend_pd(right, flux, fb), fa),
                )
            };
            let ql = _mm512_mul_pd(l, ul);
            let qr = _mm512_mul_pd(r, ur);
            let mass = solve(l, r, ql, qr);
            let normal = solve(
                ql,
                qr,
                _mm512_add_pd(_mm512_mul_pd(ql, ul), pl),
                _mm512_add_pd(_mm512_mul_pd(qr, ur), pr),
            );
            let tangent = solve(
                _mm512_mul_pd(l, vl),
                _mm512_mul_pd(r, vr),
                _mm512_mul_pd(ql, vl),
                _mm512_mul_pd(qr, vr),
            );
            [mass, normal, tangent, pl, pr].map(|v| {
                let mut out = [0.0; 8];
                _mm512_storeu_pd(out.as_mut_ptr(), v);
                out
            })
        }
    }

    use super::*;
    use core::arch::x86_64::*;
    rows!(
        wide,
        "avx512f",
        16,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_set1_ps,
        _mm512_add_ps,
        _mm512_sub_ps,
        _mm512_mul_ps,
        _mm512_min_ps,
        _mm512_max_ps,
        _mm512_loadu_pd,
        _mm512_storeu_pd,
        _mm512_set1_pd,
        _mm512_div_pd,
        _mm512_min_pd,
        _mm512_max_pd,
        _mm512_add_pd,
        _mm512_sub_pd
    );
    rows!(
        avx,
        "avx2",
        8,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_sub_ps,
        _mm256_mul_ps,
        _mm256_min_ps,
        _mm256_max_ps,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_set1_pd,
        _mm256_div_pd,
        _mm256_min_pd,
        _mm256_max_pd,
        _mm256_add_pd,
        _mm256_sub_pd
    );
    rows!(
        sse41,
        "sse4.1",
        4,
        _mm_loadu_ps,
        _mm_storeu_ps,
        _mm_set1_ps,
        _mm_add_ps,
        _mm_sub_ps,
        _mm_mul_ps,
        _mm_min_ps,
        _mm_max_ps,
        _mm_loadu_pd,
        _mm_storeu_pd,
        _mm_set1_pd,
        _mm_div_pd,
        _mm_min_pd,
        _mm_max_pd,
        _mm_add_pd,
        _mm_sub_pd
    );
    rows!(
        sse,
        "sse2",
        4,
        _mm_loadu_ps,
        _mm_storeu_ps,
        _mm_set1_ps,
        _mm_add_ps,
        _mm_sub_ps,
        _mm_mul_ps,
        _mm_min_ps,
        _mm_max_ps,
        _mm_loadu_pd,
        _mm_storeu_pd,
        _mm_set1_pd,
        _mm_div_pd,
        _mm_min_pd,
        _mm_max_pd,
        _mm_add_pd,
        _mm_sub_pd
    );
}
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod native {
    use super::*;
    use core::arch::aarch64::*;
    rows!(
        lanes,
        "neon",
        4,
        vld1q_f32,
        vst1q_f32,
        vdupq_n_f32,
        vaddq_f32,
        vsubq_f32,
        vmulq_f32,
        vminq_f32,
        vmaxq_f32,
        vld1q_f64,
        vst1q_f64,
        vdupq_n_f64,
        vdivq_f64,
        vminq_f64,
        vmaxq_f64,
        vaddq_f64,
        vsubq_f64
    );
}
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod native {
    use super::*;
    use core::arch::wasm32::*;
    rows!(
        lanes,
        "simd128",
        4,
        v128_load,
        v128_store,
        f32x4_splat,
        f32x4_add,
        f32x4_sub,
        f32x4_mul,
        f32x4_min,
        f32x4_max,
        v128_load,
        v128_store,
        f64x2_splat,
        f64x2_div,
        f64x2_min,
        f64x2_max,
        f64x2_add,
        f64x2_sub
    );
}

pub(crate) fn has_wide_hll() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        available!("avx512f")
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    {
        false
    }
}
pub(crate) fn wide_hll(_fields: &[[f64; 8]; 8]) -> [[f64; 8]; 5] {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if has_wide_hll() {
        // SAFETY: checked AVX-512F, eight complete shared lanes per field,
        // unaligned vector operations and private output storage.
        return unsafe { x86::hll(_fields) };
    }
    unreachable!("only AVX-512 uses batched fluxes")
}

#[cfg(test)]
mod simd_parity {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn half_rounding_nan_sign_and_tails() {
        let mut input = vec![0.0];
        for bits in 0..=u16::MAX {
            let v = crate::f16_to_f32(bits);
            input.extend([v, v.next_up(), v.next_down()]);
        }
        for i in 0..65536u32 {
            input.push(f32::from_bits(i.wrapping_mul(0x9e37_79b9)));
        }
        input.extend([
            f32::from_bits(0xff80_0001),
            f32::from_bits(0x7fbf_ffff),
            65520.0,
        ]);
        let input = &input[1..];
        let reference: Vec<_> = input.iter().copied().map(crate::f32_to_f16).collect();
        let mut dst = vec![0; input.len() + 1];
        let dst = &mut dst[1..];
        half(dst, input);
        assert_eq!(dst, reference);
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        if available!("avx2") && available!("f16c") {
            // SAFETY: features checked above, buffers have equal lengths.
            unsafe {
                x86::half_avx(dst, input);
            }
            assert_eq!(dst, reference);
        }
    }

    #[test]
    fn unaligned_rows_and_tails() {
        for n in 0..=67 {
            let input: Vec<_> = (0..n + 1).map(|i| (i % 13) as f32 * 0.083).collect();
            let base = &input[1..];
            let mut other: Vec<_> = base.iter().rev().copied().collect();
            for v in other.iter_mut().step_by(9) {
                *v = f32::NEG_INFINITY;
            }
            let mut slope = vec![0.0; n];
            horizon_scalar(&mut slope, base, &other, 0.453);
            let weights = [base, base, base, base, &input[..n]];
            let sources = [base, &input[..n], base, &input[..n]];
            let mut psi = base.to_vec();
            sor_scalar(&mut psi, sources, weights);
            let h: Vec<_> = input.iter().copied().map(f64::from).collect();
            let q: Vec<_> = h
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if v == 0.0 {
                        0.0
                    } else {
                        (i as f64 - 20.0) * 0.875
                    }
                })
                .collect();
            let mut limited = vec![0.0; n];
            slope_scalar(&mut limited, &q[1..], &h[..n], &q[..n]);
            let mut actual = vec![0.0; n + 1];
            super::slope(&mut actual[1..], &q[1..], &h[..n], &q[..n]);
            assert_eq!(actual[1..], limited);
            let mut speed = vec![0.0; n];
            velocity_scalar(&mut speed, &h[1..], &q[1..]);
            // Same operations and order, including clamps, so require zero ULP.
            let mut a = vec![0.0; n + 1];
            let mut b = input.clone();
            let mut c = vec![0.0; n + 1];
            horizon(&mut a[1..], base, &other, 0.453);
            sor(&mut b[1..], sources, weights);
            velocity(&mut c[1..], &h[1..], &q[1..]);
            assert_eq!(a[1..], slope);
            assert_eq!(b[1..], psi);
            assert_eq!(c[1..], speed);

            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            {
                macro_rules! check {
                    ($arch:ident,$isa:tt) => {
                        if available!($isa) {
                            a.fill(0.0);
                            b.copy_from_slice(&input);
                            c.fill(0.0);
                            // SAFETY: checked ISA and equal n-element slices, unaligned
                            // offsets supported and outputs have separate allocations.
                            unsafe {
                                x86::$arch::slope(&mut actual[1..], &q[1..], &h[..n], &q[..n]);
                                assert_eq!(actual[1..], limited);
                                x86::$arch::horizon(&mut a[1..], base, &other, 0.453);
                                x86::$arch::sor(&mut b[1..], sources, weights);
                                x86::$arch::velocity(&mut c[1..], &h[1..], &q[1..]);
                            }
                            assert_eq!(a[1..], slope);
                            assert_eq!(b[1..], psi);
                            assert_eq!(c[1..], speed);
                        }
                    };
                }
                check!(sse, "sse2");
                check!(sse41, "sse4.1");
                check!(avx, "avx2");
                check!(wide, "avx512f");
            }
        }
    }
}

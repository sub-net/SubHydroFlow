//! Double-precision operations used by the same scalar and packed stencils.
use super::Step;
use core::ops::{Add, Div, Mul, Sub};

pub(super) trait Lane:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    const N: usize;
    fn splat(x: f64) -> Self;
    fn load(row: &[f64], i: usize) -> Self;
    fn store(self, row: &mut [f64], i: usize);
    fn min(self, b: Self) -> Self;
    fn max(self, b: Self) -> Self;
    fn sqrt(self) -> Self;
    fn lt(self, b: Self, yes: Self, no: Self) -> Self;
    #[inline(always)]
    fn abs(self) -> Self {
        self.max(Self::splat(0.) - self)
    }
    #[inline(always)]
    fn speed(self) -> Self {
        self.max(Self::splat(-super::MAX_SPEED_MS))
            .min(Self::splat(super::MAX_SPEED_MS))
    }
}

impl Lane for f64 {
    const N: usize = 1;
    fn splat(x: f64) -> Self {
        x
    }
    fn load(row: &[f64], i: usize) -> Self {
        row[i]
    }
    fn store(self, row: &mut [f64], i: usize) {
        row[i] = self;
    }
    fn min(self, b: Self) -> Self {
        self.min(b)
    }
    fn max(self, b: Self) -> Self {
        self.max(b)
    }
    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }
    fn lt(self, b: Self, yes: Self, no: Self) -> Self {
        if self < b {
            yes
        } else {
            no
        }
    }
}

// Keep the packed types private to their modules. The only entry point is
// the target-feature function, reached through the checked dispatch below.
#[cfg(feature = "simd")]
#[allow(unused_macros)]
macro_rules! backend {
    ($name:ident,$isa:literal,$ty:ty,$n:literal,$set:ident,$add:ident,$sub:ident,$mul:ident,$div:ident,$min:ident,$max:ident,$sqrt:ident,
      |$a:ident,$b:ident,$yes:ident,$no:ident| $select:expr) => {
        // WASM SIMD intrinsics are safe when enabled for the whole module.
        #[cfg_attr(target_arch = "wasm32", allow(unused_unsafe))]
        pub(super) mod $name {
            use super::*;
            #[derive(Clone, Copy)]
            struct V($ty);
            // SAFETY: all intrinsic calls below run under the ISA of run().
            impl Add for V {
                type Output = Self;
                #[inline(always)]
                fn add(self, b: Self) -> Self {
                    Self(unsafe { $add(self.0, b.0) })
                }
            }
            impl Sub for V {
                type Output = Self;
                #[inline(always)]
                fn sub(self, b: Self) -> Self {
                    Self(unsafe { $sub(self.0, b.0) })
                }
            }
            impl Mul for V {
                type Output = Self;
                #[inline(always)]
                fn mul(self, b: Self) -> Self {
                    Self(unsafe { $mul(self.0, b.0) })
                }
            }
            impl Div for V {
                type Output = Self;
                #[inline(always)]
                fn div(self, b: Self) -> Self {
                    Self(unsafe { $div(self.0, b.0) })
                }
            }
            impl Lane for V {
                const N: usize = $n;
                #[inline(always)]
                fn splat(x: f64) -> Self {
                    Self(unsafe { $set(x) })
                }
                #[inline(always)]
                fn load(row: &[f64], i: usize) -> Self {
                    let chunk = row[i..].first_chunk::<$n>().unwrap();
                    // SAFETY: same size, all bit patterns valid, unaligned read.
                    Self(unsafe { chunk.as_ptr().cast::<$ty>().read_unaligned() })
                }
                #[inline(always)]
                fn store(self, row: &mut [f64], i: usize) {
                    let chunk = row[i..].first_chunk_mut::<$n>().unwrap();
                    // SAFETY: exactly N writable f64s, no alignment requirement.
                    unsafe { chunk.as_mut_ptr().cast::<$ty>().write_unaligned(self.0) }
                }
                #[inline(always)]
                fn min(self, b: Self) -> Self {
                    Self(unsafe { $min(self.0, b.0) })
                }
                #[inline(always)]
                fn max(self, b: Self) -> Self {
                    Self(unsafe { $max(self.0, b.0) })
                }
                #[inline(always)]
                fn sqrt(self) -> Self {
                    Self(unsafe { $sqrt(self.0) })
                }
                #[inline(always)]
                fn lt(self, b: Self, yes: Self, no: Self) -> Self {
                    let ($a, $b, $yes, $no) = (self.0, b.0, yes.0, no.0);
                    Self(unsafe { $select })
                }
            }
            #[target_feature(enable=$isa)]
            pub(in crate::swe) fn run(step: &mut Step<'_>) {
                step.advance::<V>();
            }
        }
    };
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;
    backend!(
        wide,
        "avx512f",
        __m512d,
        8,
        _mm512_set1_pd,
        _mm512_add_pd,
        _mm512_sub_pd,
        _mm512_mul_pd,
        _mm512_div_pd,
        _mm512_min_pd,
        _mm512_max_pd,
        _mm512_sqrt_pd,
        |a, b, y, n| _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b), n, y)
    );
    backend!(
        avx,
        "avx2",
        __m256d,
        4,
        _mm256_set1_pd,
        _mm256_add_pd,
        _mm256_sub_pd,
        _mm256_mul_pd,
        _mm256_div_pd,
        _mm256_min_pd,
        _mm256_max_pd,
        _mm256_sqrt_pd,
        |a, b, y, n| _mm256_blendv_pd(n, y, _mm256_cmp_pd::<_CMP_LT_OQ>(a, b))
    );
    backend!(
        sse,
        "sse2",
        __m128d,
        2,
        _mm_set1_pd,
        _mm_add_pd,
        _mm_sub_pd,
        _mm_mul_pd,
        _mm_div_pd,
        _mm_min_pd,
        _mm_max_pd,
        _mm_sqrt_pd,
        |a, b, y, n| {
            let m = _mm_cmplt_pd(a, b);
            _mm_or_pd(_mm_and_pd(m, y), _mm_andnot_pd(m, n))
        }
    );
}
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod native {
    use super::*;
    use core::arch::aarch64::*;
    backend!(
        packed,
        "neon",
        float64x2_t,
        2,
        vdupq_n_f64,
        vaddq_f64,
        vsubq_f64,
        vmulq_f64,
        vdivq_f64,
        vminq_f64,
        vmaxq_f64,
        vsqrtq_f64,
        |a, b, y, n| vbslq_f64(vcltq_f64(a, b), y, n)
    );
}
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod native {
    use super::*;
    use core::arch::wasm32::*;
    backend!(
        packed,
        "simd128",
        v128,
        2,
        f64x2_splat,
        f64x2_add,
        f64x2_sub,
        f64x2_mul,
        f64x2_div,
        f64x2_min,
        f64x2_max,
        f64x2_sqrt,
        |a, b, y, n| v128_bitselect(y, n, f64x2_lt(a, b))
    );
}

pub(super) fn run(step: &mut Step<'_>) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: checked at runtime with std or selected at compile time.
    unsafe {
        if available!("avx512f") {
            return x86::wide::run(step);
        }
        if available!("avx2") {
            return x86::avx::run(step);
        }
        x86::sse::run(step)
    }
    #[cfg(any(
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    ))]
    // SAFETY: required feature enabled at compile time.
    #[cfg_attr(target_arch = "wasm32", allow(unused_unsafe))]
    unsafe {
        native::packed::run(step)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    step.advance::<f64>()
}

#[test]
fn simd_parity_asymmetric_wet_dry_subgrid() {
    use super::*;
    let (w, h) = (137, 67);
    let mut dem = crate::synthetic::bumpy_lake_dem(w as u32, h as u32, 1.);
    let mut init = vec![0.; w * h];
    for (i, z) in dem.values.iter_mut().enumerate() {
        *z = ((i * 73 + i / w * 17) % 47) as f32 * 0.002;
        if i % 211 == 34 {
            *z = f32::NAN;
        }
        if (i * 37 + i / w * 7) % 29 >= 10 {
            init[i] = (i % 31) as f64 * 0.017 + 0.1;
        }
    }
    let widths: Vec<_> = (0..w).map(|i| 0.75 + (i % 3) as f64 * 0.125).collect();
    let heights: Vec<_> = (0..h).map(|i| 0.625 + (i % 7) as f64 * 0.125).collect();
    let areas = (0..w * h)
        .map(|i| widths[i % w] * heights[i / w] * if i % 17 == 4 { 0.25 } else { 1. })
        .collect();
    let cfg = SweConfig {
        initial_depth_m: Some(init),
        subgrid: Some(SubgridArea {
            col_widths_m: widths,
            row_heights_m: heights,
            cell_areas_m2: areas,
        }),
        green_ampt: Some(GreenAmptParams {
            suction_head_m: 0.2,
            moisture_deficit: 0.45,
            ks_mm_h: 13.,
        }),
        rainfall_mm_h: 20.,
        max_steps: 12,
        duration_s: 4.,
        ..Default::default()
    };
    let view = dem.as_view();
    let reference = simulate_with(&view, &cfg, |s| s.advance::<f64>()).unwrap();
    // Independent pre-tiling results: north edge, tile/band seam and southeast.
    for (i, d, u, v) in [
        (5, 0.15941781, -0.12161145, -0.1762046),
        (15 * w + 127, 0.2118229, -0.11084994, -0.049788363),
        (65 * w + 135, 0.28334984, -0.019646497, 0.2038615),
    ] {
        assert_eq!(
            (
                reference.depth_m[i],
                reference.vel_x_ms[i],
                reference.vel_y_ms[i]
            ),
            (d, u, v)
        );
    }
    let check = |result: SweResult| {
        assert_eq!(result.simulated_s, reference.simulated_s);
        assert_eq!(result.total_final_m3, reference.total_final_m3);
        let budget = result.total_initial_m3 + result.total_rainfall_m3
            - result.total_infiltrated_m3
            - result.total_outflow_m3;
        assert!((result.total_final_m3 - budget).abs() < 1e-8);
        for (actual, expected) in [
            (&result.depth_m, &reference.depth_m),
            (&result.vel_x_ms, &reference.vel_x_ms),
            (&result.vel_y_ms, &reference.vel_y_ms),
        ] {
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "cell {i}");
            }
        }
    };
    check(simulate_swe(&view, &cfg).unwrap());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        macro_rules! compare {
            ($isa:tt,$arch:ident) => {
                if available!($isa) {
                    // SAFETY: tested this feature on the current CPU.
                    check(simulate_with(&view, &cfg, |s| unsafe { x86::$arch::run(s) }).unwrap());
                }
            };
        }
        compare!("sse2", sse);
        compare!("avx2", avx);
        compare!("avx512f", wide);
    }
}

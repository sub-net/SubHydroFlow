//! Finite-depth Airy gravity-wave dispersion and 4-direction Gauss-Seidel Fast Sweeping
//! Eikonal shoaling phase chart baker (`RGBA16F`: `(delay_m, ddelay_dx, ddelay_dz, gain)`).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use crate::grid::{rgba16f, GridView};
use crate::HydroError;

/// Configuration for [`bake_eikonal_shoal`].
#[derive(Clone, Copy, Debug)]
pub struct EikonalConfig {
    /// Deep-water dominant swell wavelength (`m`, default `26.0`).
    pub wavelength_m: f32,
    /// Prevailing incident wave unit direction `(dir_x, dir_z)` (default `(0.80, 0.60)`).
    pub wave_dir: [f32; 2],
    /// Maximum Gauss-Seidel Fast Sweeping iterations (default `8`).
    pub max_sweeps: usize,
    /// Convergence threshold (`m`, default `1e-5`).
    pub tolerance_m: f64,
}

impl Default for EikonalConfig {
    fn default() -> Self {
        Self {
            wavelength_m: 26.0,
            wave_dir: [0.80, 0.60],
            max_sweeps: 8,
            tolerance_m: 1e-5,
        }
    }
}

/// Output phase delay, gradients, shoaling gain, and packed `RGBA16F` bytes.
#[derive(Clone, Debug)]
pub struct EikonalResult {
    pub width: u32,
    pub height: u32,
    pub delay_m: Vec<f32>,
    pub ddelay_dx: Vec<f32>,
    pub ddelay_dz: Vec<f32>,
    pub gain: Vec<f32>,
    pub rgba16f: Vec<u8>,
    pub sweeps_run: usize,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Solve finite-depth Airy dispersion `k * tanh(k * h) = k0` with up to five Newton iterations.
/// Returns `(k, gain)` where `gain = sqrt(c_g0 / c_g)`.
#[inline]
pub fn airy_fixed_frequency(h: f32, k0: f32) -> (f32, f32) {
    if h <= 0.0 || h > 16.0 {
        return (k0, 1.0);
    }
    let mut k = libm::sqrtf(k0 * k0 + k0 / h);
    for _ in 0..5 {
        let old = k;
        let kh = k * h;
        let t = libm::tanhf(kh);
        let denom = (t + kh * (1.0 - t * t)).max(1e-4);
        k -= (k * t - k0) / denom;
        if k < k0 {
            k = k0;
        }
        if k == old {
            break;
        }
    }
    let kh = k * h;
    let t = libm::tanhf(kh);
    let gain = 1.0 / libm::sqrtf((t + kh * (1.0 - t * t)).max(0.15));
    (k, gain)
}

/// Bake an Eikonal wave-shoaling phase chart over bed elevation grid `bed`.
pub fn bake_eikonal_shoal(
    bed: &GridView<'_>,
    water_level_m: f32,
    cfg: &EikonalConfig,
) -> Result<EikonalResult, HydroError> {
    bed.validate()?;
    if !water_level_m.is_finite()
        || !cfg.wavelength_m.is_finite()
        || cfg.wavelength_m <= 0.0
        || !cfg.tolerance_m.is_finite()
        || cfg.tolerance_m < 0.0
        || cfg.max_sweeps == 0
    {
        return Err(HydroError::InvalidParameter(
            "invalid eikonal configuration",
        ));
    }
    let dir_len = libm::hypot(f64::from(cfg.wave_dir[0]), f64::from(cfg.wave_dir[1]));
    if !dir_len.is_finite() || dir_len < 1e-6 {
        return Err(HydroError::InvalidParameter("wave_dir must be non-zero"));
    }
    let bx = f64::from(cfg.wave_dir[0]) / dir_len;
    let bz = f64::from(cfg.wave_dir[1]) / dir_len;

    let w = bed.width as usize;
    let h = bed.height as usize;
    let len = w * h;
    let k0 = (TAU as f32) / cfg.wavelength_m;
    let cell_x = f64::from(bed.cell_size_x_m);
    let cell_z = f64::from(bed.cell_size_y_m);
    let inv_cx = 1.0 / cell_x;
    let inv_cz = 1.0 / cell_z;

    let mut index = vec![1.0f64; len];
    let mut gain = vec![1.0f32; len];
    let dispersion = |idx: usize, n: &mut f64, amplitude: &mut f32| {
        if !bed.is_valid(idx) {
            return;
        }
        let depth = water_level_m - bed.values[idx];
        if depth <= 0.0 {
            return;
        }
        let (k, g) = airy_fixed_frequency(depth.max(0.18), k0);
        let wt = smoothstep(0.01, 0.36, depth);
        *n = 1.0 + f64::from(wt * ((k / k0).min(1.48) - 1.0));
        *amplitude =
            (1.0 + (g * (0.34 + 0.66 * smoothstep(0.05, 0.35, depth)) - 1.0)).clamp(0.40, 1.45);
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (&mut index, &mut gain)
            .into_par_iter()
            .enumerate()
            .with_min_len(2048)
            .for_each(|(i, (n, g))| dispersion(i, n, g));
    }
    #[cfg(not(feature = "parallel"))]
    for i in 0..len {
        dispersion(i, &mut index[i], &mut gain[i]);
    }

    // Seed upwind edges to the incoming plane wave.
    let mut t = vec![1e9f64; len];
    let seed_left = bx >= 0.0;
    let seed_top = bz >= 0.0;
    for j in 0..h {
        let z = j as f64 * cell_z;
        for i in 0..w {
            let on_upwind_x = if seed_left { i == 0 } else { i + 1 == w };
            let on_upwind_z = if seed_top { j == 0 } else { j + 1 == h };
            if on_upwind_x || on_upwind_z {
                let x = i as f64 * cell_x;
                t[j * w + i] = bx * x + bz * z;
            }
        }
    }

    let sweep_dir = |t: &mut [f64], di: isize, dj: isize| -> f64 {
        let mut max_change = 0.0f64;
        let mut j = if dj > 0 { 0isize } else { h as isize - 1 };
        while j >= 0 && j < h as isize {
            let ju = j as usize;
            let mut i = if di > 0 { 0isize } else { w as isize - 1 };
            while i >= 0 && i < w as isize {
                let iu = i as usize;
                let on_x = if seed_left { iu == 0 } else { iu + 1 == w };
                let on_z = if seed_top { ju == 0 } else { ju + 1 == h };
                if !(on_x || on_z) {
                    let a = ju * w + iu;
                    let n = index[a];
                    let tx_l = if iu > 0 { t[a - 1] } else { 1e9 };
                    let tx_r = if iu + 1 < w { t[a + 1] } else { 1e9 };
                    let tz_u = if ju > 0 { t[a - w] } else { 1e9 };
                    let tz_d = if ju + 1 < h { t[a + w] } else { 1e9 };
                    let tx = tx_l.min(tx_r);
                    let tz = tz_u.min(tz_d);
                    let cand = if libm::fabs(tx - tz) >= n * cell_x.max(cell_z) {
                        (tx + n * cell_x).min(tz + n * cell_z)
                    } else {
                        let qa = inv_cx * inv_cx + inv_cz * inv_cz;
                        let qb = tx * inv_cx * inv_cx + tz * inv_cz * inv_cz;
                        let qc = tx * tx * inv_cx * inv_cx + tz * tz * inv_cz * inv_cz - n * n;
                        let disc = (qb * qb - qa * qc).max(0.0);
                        let root = (qb + libm::sqrt(disc)) / qa;
                        if root >= tx && root >= tz {
                            root
                        } else {
                            (tx + n * cell_x).min(tz + n * cell_z)
                        }
                    };
                    if cand < t[a] {
                        max_change = max_change.max(t[a] - cand);
                        t[a] = cand;
                    }
                }
                i += di;
            }
            j += dj;
        }
        max_change
    };

    let mut sweeps_run = 0usize;
    for _ in 0..cfg.max_sweeps {
        sweeps_run += 1;
        let c = sweep_dir(&mut t, 1, 1)
            .max(sweep_dir(&mut t, -1, 1))
            .max(sweep_dir(&mut t, -1, -1))
            .max(sweep_dir(&mut t, 1, -1));
        if c < cfg.tolerance_m {
            break;
        }
    }

    let mut raw_delay = vec![0.0f32; len];
    for j in 0..h {
        let z = j as f64 * cell_z;
        for i in 0..w {
            let x = i as f64 * cell_x;
            let idx = j * w + i;
            raw_delay[idx] = (t[idx] - (bx * x + bz * z)).clamp(0.0, 24.0) as f32;
        }
    }

    let mut delay_m = raw_delay.clone();
    for j in 1..h.saturating_sub(1) {
        for i in 1..w.saturating_sub(1) {
            let a = j * w + i;
            delay_m[a] = 0.50 * raw_delay[a]
                + 0.125
                    * (raw_delay[a - w] + raw_delay[a + w] + raw_delay[a - 1] + raw_delay[a + 1]);
        }
    }

    let half_inv_dx = (0.5 * inv_cx) as f32;
    let half_inv_dz = (0.5 * inv_cz) as f32;
    let mut ddelay_dx = vec![0.0f32; len];
    let mut ddelay_dz = vec![0.0f32; len];

    for j in 0..h {
        for i in 0..w {
            let a = j * w + i;
            let xl = if i > 0 { a - 1 } else { a };
            let xr = if i + 1 < w { a + 1 } else { a };
            let zu = if j > 0 { a - w } else { a };
            let zd = if j + 1 < h { a + w } else { a };
            let ddx = ((delay_m[xr] - delay_m[xl]) * half_inv_dx).clamp(-0.65, 0.65);
            let ddz = ((delay_m[zd] - delay_m[zu]) * half_inv_dz).clamp(-0.65, 0.65);
            ddelay_dx[a] = ddx;
            ddelay_dz[a] = ddz;
        }
    }

    let rgba16f = rgba16f([&delay_m, &ddelay_dx, &ddelay_dz, &gain]);
    Ok(EikonalResult {
        width: bed.width,
        height: bed.height,
        delay_m,
        ddelay_dx,
        ddelay_dz,
        gain,
        rgba16f,
        sweeps_run,
    })
}

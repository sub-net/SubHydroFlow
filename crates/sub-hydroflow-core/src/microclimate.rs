//! 72-azimuth topographic horizon angle, sky-view factor (`SVF`), growing-season
//! clear-sky direct beam vs total solar factors, and multiscale cold-air pooling index.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use crate::drainage::depression_depth;
use crate::grid::GridView;
use crate::HydroError;

/// Number of equal compass azimuth sectors (`5°` spacing).
pub const NUM_AZIMUTHS: usize = 72;
/// Default horizon search radius (`m`).
pub const DEFAULT_MAX_HORIZON_M: f64 = 150.0;
/// Dense near-horizon search radius threshold (`m`).
pub const NEAR_HORIZON_M: f64 = 30.0;
/// Characteristic slope stagnation decay angle (`rad`).
pub const STAGNATION_SLOPE_RAD: f64 = 0.14;

/// Configuration for [`analyze_microclimate`].
#[derive(Clone, Copy, Debug)]
pub struct MicroclimateConfig {
    /// Site latitude in decimal degrees (`-89.0..=89.0`, positive North).
    pub latitude_deg: f64,
    /// Maximum horizon search radius (`m`, `> 0`).
    pub max_horizon_m: f64,
    /// Optional precomputed closed-depression depth (`m`) from drainage analysis.
    pub use_depression_depth: bool,
}

impl Default for MicroclimateConfig {
    fn default() -> Self {
        Self {
            latitude_deg: 45.0,
            max_horizon_m: DEFAULT_MAX_HORIZON_M,
            use_depression_depth: true,
        }
    }
}

/// Topographic microclimate rasters and summary statistics.
#[derive(Clone, Debug)]
pub struct MicroclimateResult {
    pub width: u32,
    pub height: u32,
    pub svf: Vec<f32>,
    pub beam_factor: Vec<f32>,
    pub solar_factor: Vec<f32>,
    pub cold_air_pooling: Vec<f32>,
    pub slope_rad: Vec<f32>,
    pub mean_svf: f64,
    pub mean_beam_factor: f64,
    pub mean_solar_factor: f64,
    pub mean_cold_air_pooling: f64,
    pub max_cold_air_pooling: f64,
}

struct SunSample {
    tan_alt: f32,
    sx: f32,
    sy: f32,
    sz: f32,
    i_bn: f32,
}

struct SolarCatalog {
    bins: Vec<Vec<SunSample>>,
    e_flat_dir: f64,
    e_flat_diff: f64,
    e_flat_total: f64,
}

fn build_solar_catalog(latitude_deg: f64) -> SolarCatalog {
    let lat = latitude_deg.to_radians();
    let (sin_lat, cos_lat) = (libm::sin(lat), libm::cos(lat));
    let mut bins: Vec<Vec<SunSample>> = (0..NUM_AZIMUTHS).map(|_| Vec::new()).collect();
    let mut e_flat_dir = 0.0f64;
    let mut e_flat_diff = 0.0f64;

    // Warm-season clear-sky sampling (every 15 days across DOY 91..=273 in NH, mirrored for SH).
    let doy_start = if latitude_deg >= 0.0 { 91 } else { 274 };
    for step in 0..13 {
        let doy = ((doy_start + step * 15 - 1) % 365) + 1;
        let decl = (23.45 * libm::sin(2.0 * PI * (284.0 + doy as f64) / 365.0)).to_radians();
        let (sin_dec, cos_dec) = (libm::sin(decl), libm::cos(decl));

        for half_hour in -16..=16 {
            let h_rad = (half_hour as f64 * 7.5).to_radians();
            let (sin_h, cos_h) = (libm::sin(h_rad), libm::cos(h_rad));
            let sin_alt = (sin_lat * sin_dec + cos_lat * cos_dec * cos_h).clamp(-1.0, 1.0);
            if sin_alt <= 0.035 {
                continue;
            }
            let alt = libm::asin(sin_alt);
            let cos_alt = libm::cos(alt).max(1e-6);
            let alt_deg = alt.to_degrees();

            // ENU unit vector pointing toward the sun.
            let sx = -cos_dec * sin_h;
            let sy = sin_dec * cos_lat - cos_dec * sin_lat * cos_h;
            let sz = sin_alt;

            let raw_az = libm::atan2(sx, sy) % (2.0 * PI);
            let az = if raw_az < 0.0 {
                raw_az + 2.0 * PI
            } else {
                raw_az
            };
            let bin = (libm::round(az / (2.0 * PI) * NUM_AZIMUTHS as f64) as usize) % NUM_AZIMUTHS;

            // Kasten & Young air mass + clear-sky beam transmittance.
            let am = 1.0 / (sin_alt + 0.50572 * libm::pow(alt_deg + 6.07995, -1.6364));
            let i_bn = libm::pow(0.70, libm::pow(am, 0.678));
            let i_diff = 0.14 * sin_alt;

            e_flat_dir += i_bn * sin_alt;
            e_flat_diff += i_diff;

            bins[bin].push(SunSample {
                tan_alt: (sin_alt / cos_alt) as f32,
                sx: sx as f32,
                sy: sy as f32,
                sz: sz as f32,
                i_bn: i_bn as f32,
            });
        }
    }

    SolarCatalog {
        bins,
        e_flat_dir: e_flat_dir.max(1e-6),
        e_flat_diff,
        e_flat_total: (e_flat_dir + e_flat_diff).max(1e-6),
    }
}

/// Clear-sky diffuse fraction `q = e_flat_diff / e_flat_total` matching [`analyze_microclimate`].
pub fn clear_sky_diffuse_fraction(latitude_deg: f64) -> f64 {
    let lat = if latitude_deg.is_finite() && (-89.0..=89.0).contains(&latitude_deg) {
        latitude_deg
    } else {
        45.0
    };
    let catalog = build_solar_catalog(lat);
    (catalog.e_flat_diff / catalog.e_flat_total).clamp(0.0, 0.99)
}

/// Recover direct-beam topographic factor `B` from total solar factor `S` and `SVF`.
pub fn beam_from_total_factor(total_factor: f64, svf: f64, latitude_deg: f64) -> f64 {
    let q = clear_sky_diffuse_fraction(latitude_deg);
    ((total_factor - q * svf) / (1.0 - q)).clamp(0.0, 2.5)
}

/// Shared CPU/WGSL offsets (east, south) and inverse centre distances.
pub fn horizon_rays(dx: f64, dy: f64, max_horizon_m: f64) -> Vec<Vec<(isize, isize, f32)>> {
    if ![dx, dy, max_horizon_m]
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
    {
        return Vec::new();
    }
    (0..NUM_AZIMUTHS)
        .map(|k| {
            build_ray_steps(
                (k as f64) * (2.0 * PI / NUM_AZIMUTHS as f64),
                dx,
                dy,
                max_horizon_m,
            )
        })
        .collect()
}
fn build_ray_steps(
    az_rad: f64,
    cell_x: f64,
    cell_y: f64,
    max_horizon_m: f64,
) -> Vec<(isize, isize, f32)> {
    let dir_col = libm::sin(az_rad);
    let dir_row = -libm::cos(az_rad);
    let base_cell = cell_x.min(cell_y);
    let mut steps = Vec::with_capacity(28);
    let mut r = base_cell;
    while r <= max_horizon_m + 1e-6 {
        let cr = r.min(max_horizon_m);
        let dcol = libm::round(cr * dir_col / cell_x) as isize;
        let drow = libm::round(cr * dir_row / cell_y) as isize;
        if dcol.unsigned_abs() >= crate::MAX_SOLVER_CELLS
            || drow.unsigned_abs() >= crate::MAX_SOLVER_CELLS
        {
            break;
        }
        if (dcol != 0 || drow != 0)
            && steps
                .last()
                .is_none_or(|&(pc, pr, _)| pc != dcol || pr != drow)
        {
            let dist_m = libm::hypot(dcol as f64 * cell_x, drow as f64 * cell_y);
            steps.push((dcol, drow, (1.0 / dist_m) as f32));
        }
        if cr >= max_horizon_m {
            break;
        }
        let dr = if r < NEAR_HORIZON_M {
            (0.25 * r).max(base_cell)
        } else {
            (0.28 * r).max(2.0 * base_cell)
        };
        r += dr;
    }
    steps
}

/// Compute box-filtered mean elevation deficit using summed-area tables (`O(1)` per window).
fn box_mean_deficit(
    dem: &GridView<'_>,
    sat_sum: &[f64],
    sat_cnt: &[u32],
    radius_r: usize,
    radius_c: usize,
    row: usize,
    col: usize,
) -> f64 {
    let w = dem.width as usize;
    let h = dem.height as usize;
    let r0 = row.saturating_sub(radius_r);
    let c0 = col.saturating_sub(radius_c);
    let r1 = (row + radius_r.min(h) + 1).min(h);
    let c1 = (col + radius_c.min(w) + 1).min(w);
    let sw = w + 1;
    let s = sat_sum[r1 * sw + c1] - sat_sum[r0 * sw + c1] - sat_sum[r1 * sw + c0]
        + sat_sum[r0 * sw + c0];
    let n = sat_cnt[r1 * sw + c1] + sat_cnt[r0 * sw + c0]
        - sat_cnt[r0 * sw + c1]
        - sat_cnt[r1 * sw + c0];
    if n == 0 {
        0.0
    } else {
        let mean_z = s / f64::from(n);
        (mean_z - f64::from(dem.values[row * w + col])).max(0.0)
    }
}

/// Compute 72-azimuth horizon `SVF`, separated clear-sky beam/solar factors, and cold-air pooling.
pub fn analyze_microclimate(
    dem: &GridView<'_>,
    cfg: &MicroclimateConfig,
) -> Result<MicroclimateResult, HydroError> {
    dem.validate()?;
    if !cfg.latitude_deg.is_finite() || !(-89.0..=89.0).contains(&cfg.latitude_deg) {
        return Err(HydroError::InvalidParameter(
            "latitude_deg must be in -89..=89",
        ));
    }
    if !cfg.max_horizon_m.is_finite() || cfg.max_horizon_m <= 0.0 {
        return Err(HydroError::InvalidParameter(
            "max_horizon_m must be finite and > 0",
        ));
    }

    let w = dem.width as usize;
    let h = dem.height as usize;
    let len = w * h;
    let dx = f64::from(dem.cell_size_x_m);
    let dy = f64::from(dem.cell_size_y_m);

    let catalog = build_solar_catalog(cfg.latitude_deg);
    let ray_table = horizon_rays(dx, dy, cfg.max_horizon_m);
    let dep_depth = if cfg.use_depression_depth {
        depression_depth(dem)?
    } else {
        vec![0.0f32; len]
    };

    // Build summed-area tables for 40 m and 120 m relative topographic position.
    let sw = w + 1;
    let mut sat_sum = vec![0.0f64; (h + 1) * sw];
    let mut sat_cnt = vec![0u32; (h + 1) * sw];
    for r in 0..h {
        let mut row_s = 0.0f64;
        let mut row_c = 0u32;
        for c in 0..w {
            let idx = r * w + c;
            if dem.is_valid(idx) {
                row_s += f64::from(dem.values[idx]);
                row_c += 1;
            }
            sat_sum[(r + 1) * sw + (c + 1)] = sat_sum[r * sw + (c + 1)] + row_s;
            sat_cnt[(r + 1) * sw + (c + 1)] = sat_cnt[r * sw + (c + 1)] + row_c;
        }
    }

    let r40_r = libm::round(40.0 / dy).max(1.0) as usize;
    let r40_c = libm::round(40.0 / dx).max(1.0) as usize;
    let r120_r = libm::round(120.0 / dy).max(1.0) as usize;
    let r120_c = libm::round(120.0 / dx).max(1.0) as usize;

    let clean: Vec<_> = (0..len)
        .map(|i| {
            if dem.is_valid(i) {
                dem.values[i]
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let mut svf = vec![f32::NAN; len];
    let mut beam_factor = vec![f32::NAN; len];
    let mut solar_factor = vec![f32::NAN; len];
    let mut cold_air_pooling = vec![f32::NAN; len];
    let mut slope_rad = vec![f32::NAN; len];
    type Row<'a> = (
        &'a mut [f32],
        &'a mut [f32],
        &'a mut [f32],
        &'a mut [f32],
        &'a mut [f32],
    );
    let compute_row = |(r, (svf_r, beam_r, solar_r, cap_r, slope_r)): (usize, Row<'_>)| {
        const BLOCK: usize = 128;
        for start in (0..w).step_by(BLOCK) {
            let end = (start + BLOCK).min(w);
            let n = end - start;
            let mut nx = [0.0; BLOCK];
            let mut ny = [0.0; BLOCK];
            let mut nz = [0.0; BLOCK];
            for c in start..end {
                let i = r * w + c;
                if !dem.is_valid(i) {
                    continue;
                }
                let dz_de = dem.horn_derivative(r, c, false);
                let dz_ds = dem.horn_derivative(r, c, true);
                let dz_dn = -dz_ds;
                let slope = libm::hypot(dz_de, dz_dn);
                let s_rad = libm::atan(slope);
                slope_r[c] = s_rad as f32;

                // ENU surface normal normalized.
                let norm_inv = 1.0 / libm::sqrt(dz_de * dz_de + dz_dn * dz_dn + 1.0);
                nx[c - start] = (-dz_de * norm_inv) as f32;
                ny[c - start] = (-dz_dn * norm_inv) as f32;
                nz[c - start] = norm_inv as f32;

                // Cold-air pooling index in [0, 1].
                let def40 = box_mean_deficit(dem, &sat_sum, &sat_cnt, r40_r, r40_c, r, c);
                let def120 = box_mean_deficit(dem, &sat_sum, &sat_cnt, r120_r, r120_c, r, c);
                let dep = f64::from(dep_depth[i].max(0.0));
                let rel_term = (def40 / 4.0).clamp(0.0, 1.0) * 0.40
                    + (def120 / 10.0).clamp(0.0, 1.0) * 0.35
                    + (dep / 1.5).clamp(0.0, 1.0) * 0.25;
                let stagnation = libm::exp(-s_rad / STAGNATION_SLOPE_RAD);
                let cap_val = (rel_term * (0.35 + 0.65 * stagnation)).clamp(0.0, 1.0);

                cap_r[c] = cap_val as f32;
            }
            // Stream one azimuth through the block at a time. Each cell retains
            // the original order of both f64 sums, with independent inner lanes.
            let mut sky = [0.0f64; BLOCK];
            let mut beam = [0.0f64; BLOCK];
            for (steps, bin) in ray_table.iter().zip(&catalog.bins) {
                let mut tans = [0.0f32; BLOCK];
                for &(dc, dr, inv) in steps {
                    let Some(nr) = r.checked_add_signed(dr).filter(|&y| y < h) else {
                        break;
                    };
                    let lo = start.max((-dc).max(0) as usize);
                    let hi = end.min(w.saturating_sub(dc.max(0) as usize));
                    if lo >= hi {
                        break;
                    }
                    let j = nr * w + lo.wrapping_add_signed(dc);
                    crate::simd::horizon(
                        &mut tans[lo - start..hi - start],
                        &clean[r * w + lo..r * w + hi],
                        &clean[j..j + hi - lo],
                        inv,
                    );
                }
                for j in 0..n {
                    let mt = f64::from(tans[j]);
                    sky[j] += 1.0 / (1.0 + mt * mt);
                }
                for sun in bin {
                    for j in 0..n {
                        let cos_i = nx[j] * sun.sx + ny[j] * sun.sy + nz[j] * sun.sz;
                        if sun.tan_alt > tans[j] && cos_i > 0.0 {
                            beam[j] += f64::from(sun.i_bn) * f64::from(cos_i);
                        }
                    }
                }
            }
            for c in start..end {
                if !dem.is_valid(r * w + c) {
                    continue;
                }
                let svf_sum = sky[c - start];
                let dir_acc = beam[c - start];
                let svf_val = (svf_sum / NUM_AZIMUTHS as f64).clamp(0.0, 1.0);
                let beam_val = (dir_acc / catalog.e_flat_dir).clamp(0.0, 2.5);
                let total_val = ((dir_acc + svf_val * catalog.e_flat_diff) / catalog.e_flat_total)
                    .clamp(0.0, 2.5);

                svf_r[c] = svf_val as f32;
                beam_r[c] = beam_val as f32;
                solar_r[c] = total_val as f32;
            }
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (
            svf.par_chunks_mut(w),
            beam_factor.par_chunks_mut(w),
            solar_factor.par_chunks_mut(w),
            cold_air_pooling.par_chunks_mut(w),
            slope_rad.par_chunks_mut(w),
        )
            .into_par_iter()
            .enumerate()
            .for_each(compute_row);
    }
    #[cfg(not(feature = "parallel"))]
    for (r, ((((a, b), c), d), e)) in svf
        .chunks_mut(w)
        .zip(beam_factor.chunks_mut(w))
        .zip(solar_factor.chunks_mut(w))
        .zip(cold_air_pooling.chunks_mut(w))
        .zip(slope_rad.chunks_mut(w))
        .enumerate()
    {
        compute_row((r, (a, b, c, d, e)));
    }

    let mut valid_n = 0usize;
    let mut s_svf = 0.0f64;
    let mut s_beam = 0.0f64;
    let mut s_solar = 0.0f64;
    let mut s_cap = 0.0f64;
    let mut max_cap = 0.0f64;

    for i in 0..len {
        if svf[i].is_finite() {
            valid_n += 1;
            s_svf += f64::from(svf[i]);
            s_beam += f64::from(beam_factor[i]);
            s_solar += f64::from(solar_factor[i]);
            let cv = f64::from(cold_air_pooling[i]);
            s_cap += cv;
            max_cap = max_cap.max(cv);
        }
    }

    let inv_n = if valid_n > 0 {
        1.0 / valid_n as f64
    } else {
        0.0
    };
    Ok(MicroclimateResult {
        width: dem.width,
        height: dem.height,
        svf,
        beam_factor,
        solar_factor,
        cold_air_pooling,
        slope_rad,
        mean_svf: s_svf * inv_n,
        mean_beam_factor: s_beam * inv_n,
        mean_solar_factor: s_solar * inv_n,
        mean_cold_air_pooling: s_cap * inv_n,
        max_cold_air_pooling: max_cap,
    })
}

//! Well-balanced second-order MUSCL-Hancock hydrostatic-reconstruction 2D shallow-water
//! solver (`MH-HR`) with single HLL interface flux, positivity preservation, adaptive CFL,
//! semi-implicit Manning friction, rainfall hyetographs, and modified Green-Ampt infiltration.

use alloc::vec;
use alloc::vec::Vec;

use crate::grid::{GridView, SubgridArea};
use crate::HydroError;

/// Standard gravitational acceleration (`m/s²`).
pub const GRAVITY: f64 = 9.80665;
/// Wet/dry threshold water depth (`m`).
pub const H_DRY: f64 = 1e-6;
/// Maximum clamped flow speed (`m/s`) preventing unphysical spikes.
pub const MAX_SPEED_MS: f64 = 25.0;
/// Maximum single adaptive time step (`s`).
pub const MAX_DT_S: f64 = 5.0;

/// Domain boundary handling for the 2D SWE solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundaryMode {
    /// Outflow-only transmissive exterior borders.
    #[default]
    OpenOutflow = 0,
    /// Solid reflective walls around all borders (mass-conserving closed basin).
    ClosedReflective = 1,
}

/// Piecewise-constant rainfall step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyetographStep {
    pub duration_s: f64,
    pub rainfall_mm_h: f64,
}

/// Modified Green-Ampt soil infiltration parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreenAmptParams {
    /// Wetting-front suction head (`m`, `> 0`).
    pub suction_head_m: f64,
    /// Initial soil moisture deficit (`0 < delta_theta <= 1`).
    pub moisture_deficit: f64,
    /// Saturated hydraulic conductivity (`mm/h`, `>= 0`).
    pub ks_mm_h: f64,
}

/// Configuration for [`simulate_swe`].
#[derive(Clone, Debug)]
pub struct SweConfig {
    pub rainfall_mm_h: f64,
    pub duration_s: f64,
    pub max_steps: usize,
    pub manning_n: f64,
    pub infiltration_mm_h: f64,
    pub green_ampt: Option<GreenAmptParams>,
    pub hyetograph: Vec<HyetographStep>,
    pub cfl: f64,
    pub boundary: BoundaryMode,
    /// Optional initial water depth (`m`, length `width * height`).
    pub initial_depth_m: Option<Vec<f64>>,
    /// Optional subgrid area conservation metadata from DEM downsampling.
    pub subgrid: Option<SubgridArea>,
}

impl Default for SweConfig {
    fn default() -> Self {
        Self {
            rainfall_mm_h: 0.0,
            duration_s: 60.0,
            max_steps: 100_000,
            manning_n: 0.035,
            infiltration_mm_h: 0.0,
            green_ampt: None,
            hyetograph: Vec::new(),
            cfl: 0.45,
            boundary: BoundaryMode::OpenOutflow,
            initial_depth_m: None,
            subgrid: None,
        }
    }
}

impl SweConfig {
    pub fn validate(&self) -> Result<(), HydroError> {
        if !self.rainfall_mm_h.is_finite() || !(0.0..=1000.0).contains(&self.rainfall_mm_h) {
            return Err(HydroError::InvalidParameter(
                "rainfall_mm_h must be in 0..=1000",
            ));
        }
        if !self.duration_s.is_finite() || self.duration_s < 0.0 {
            return Err(HydroError::InvalidParameter(
                "duration_s must be finite and >= 0",
            ));
        }
        if !self.manning_n.is_finite() || !(0.0..=1.0).contains(&self.manning_n) {
            return Err(HydroError::InvalidParameter("manning_n must be in 0..=1"));
        }
        if !self.infiltration_mm_h.is_finite() || !(0.0..=500.0).contains(&self.infiltration_mm_h) {
            return Err(HydroError::InvalidParameter(
                "infiltration_mm_h must be in 0..=500",
            ));
        }
        if !self.cfl.is_finite() || !(0.05..=0.49).contains(&self.cfl) {
            return Err(HydroError::InvalidParameter("cfl must be in 0.05..=0.49"));
        }
        if let Some(ga) = self.green_ampt {
            if !ga.suction_head_m.is_finite()
                || ga.suction_head_m <= 0.0
                || !ga.moisture_deficit.is_finite()
                || ga.moisture_deficit <= 0.0
                || ga.moisture_deficit > 1.0
                || !ga.ks_mm_h.is_finite()
                || !(0.0..=500.0).contains(&ga.ks_mm_h)
            {
                return Err(HydroError::InvalidParameter(
                    "invalid green_ampt parameters",
                ));
            }
        }
        if self.hyetograph.len() > 256 {
            return Err(HydroError::InvalidParameter("hyetograph exceeds 256 steps"));
        }
        for step in &self.hyetograph {
            if !step.duration_s.is_finite()
                || step.duration_s <= 0.0
                || !step.rainfall_mm_h.is_finite()
                || !(0.0..=1000.0).contains(&step.rainfall_mm_h)
            {
                return Err(HydroError::InvalidParameter("invalid hyetograph step"));
            }
        }
        Ok(())
    }

    fn total_duration_s(&self) -> f64 {
        if self.hyetograph.is_empty() {
            self.duration_s
        } else {
            self.hyetograph.iter().map(|s| s.duration_s).sum()
        }
    }

    fn rainfall_at(&self, t_s: f64, total_s: f64) -> (f64, f64) {
        if self.hyetograph.is_empty() {
            return (self.rainfall_mm_h / 3_600_000.0, (total_s - t_s).max(0.0));
        }
        let mut acc = 0.0;
        for step in &self.hyetograph {
            let next = acc + step.duration_s;
            if t_s < next - 1e-12 {
                return (step.rainfall_mm_h / 3_600_000.0, (next - t_s).max(1e-9));
            }
            acc = next;
        }
        (0.0, (total_s - t_s).max(0.0))
    }
}

/// Result arrays and volume budget from [`simulate_swe`].
#[derive(Clone, Debug)]
pub struct SweResult {
    pub width: u32,
    pub height: u32,
    pub depth_m: Vec<f32>,
    pub vel_x_ms: Vec<f32>,
    pub vel_y_ms: Vec<f32>,
    pub max_depth_m: f64,
    pub max_velocity_ms: f64,
    pub total_initial_m3: f64,
    pub total_final_m3: f64,
    pub total_rainfall_m3: f64,
    pub total_infiltrated_m3: f64,
    pub total_outflow_m3: f64,
    pub steps: usize,
    pub simulated_s: f64,
}

/// HLL Riemann flux for normal direction `(u_n, u_t)` with hydrostatic reconstruction.
#[allow(clippy::too_many_arguments)]
#[inline]
fn hll_hydrostatic_flux(
    hl: f64,
    ul: f64,
    vl: f64,
    zl: f64,
    hr: f64,
    ur: f64,
    vr: f64,
    zr: f64,
) -> (f64, f64, f64, f64, f64) {
    let z_star = zl.max(zr);
    let hl_s = (hl + zl - z_star).max(0.0);
    let hr_s = (hr + zr - z_star).max(0.0);
    let p_l = 0.5 * GRAVITY * hl_s * hl_s;
    let p_r = 0.5 * GRAVITY * hr_s * hr_s;

    if hl_s <= H_DRY && hr_s <= H_DRY {
        return (0.0, 0.0, 0.0, p_l, p_r);
    }

    let cl = libm::sqrt(GRAVITY * hl_s);
    let cr = libm::sqrt(GRAVITY * hr_s);
    let (sl, sr) = if hl_s <= H_DRY {
        (ur - 2.0 * cr, ur + cr)
    } else if hr_s <= H_DRY {
        (ul - cl, ul + 2.0 * cl)
    } else {
        ((ul - cl).min(ur - cr), (ul + cl).max(ur + cr))
    };

    let f_l0 = hl_s * ul;
    let f_l1 = hl_s * ul * ul + 0.5 * GRAVITY * hl_s * hl_s;
    let f_l2 = hl_s * ul * vl;

    let f_r0 = hr_s * ur;
    let f_r1 = hr_s * ur * ur + 0.5 * GRAVITY * hr_s * hr_s;
    let f_r2 = hr_s * ur * vr;

    let (fh, fu, fv) = if sl >= 0.0 {
        (f_l0, f_l1, f_l2)
    } else if sr <= 0.0 {
        (f_r0, f_r1, f_r2)
    } else {
        let inv = 1.0 / (sr - sl);
        (
            (sr * f_l0 - sl * f_r0 + sl * sr * (hr_s - hl_s)) * inv,
            (sr * f_l1 - sl * f_r1 + sl * sr * (hr_s * ur - hl_s * ul)) * inv,
            (sr * f_l2 - sl * f_r2 + sl * sr * (hr_s * vr - hl_s * vl)) * inv,
        )
    };
    (fh, fu, fv, p_l, p_r)
}

#[inline]
fn recover_vel(h: f64, q: f64) -> f64 {
    if h <= H_DRY {
        0.0
    } else {
        (q / h).clamp(-MAX_SPEED_MS, MAX_SPEED_MS)
    }
}

// Integral of F/(F+A) from F0 to F0+x. log1p avoids subtracting two
// nearly equal logarithms in short timesteps.
fn infiltration_time_ks(f0: f64, x: f64, a: f64) -> f64 {
    x - a * libm::log1p(x / (f0 + a))
}

fn green_ampt_step(f0: f64, h0: f64, rain: f64, dt: f64, ks: f64, a: f64) -> f64 {
    let avail = h0 + rain * dt;
    if avail <= 0.0 || ks <= 0.0 {
        return 0.0;
    }
    let mut supplied = 0.0;
    let mut time = dt;
    // Before capacity falls to the rainfall rate a pond may empty.
    // If it does, rainfall limits uptake until ponding resumes.
    if rain > ks {
        let until_pond = (a * ks / (rain - ks) - f0).clamp(0.0, avail);
        if until_pond > h0 {
            let supply_time = (until_pond - h0) / rain;
            if infiltration_time_ks(f0, until_pond, a) <= ks * supply_time {
                if until_pond == avail {
                    return avail;
                }
                supplied = until_pond;
                time -= supply_time;
            }
        }
    }
    let start = f0 + supplied;
    let budget = ks * time;
    let hi = avail - supplied;
    if infiltration_time_ks(start, hi, a) <= budget {
        return avail;
    }
    // Since F/(F+A) is increasing, Newton from above stays above the root.
    let mut x = hi.min(budget + libm::sqrt(budget * (budget + 2.0 * a)));
    for _ in 0..16 {
        let residual = infiltration_time_ks(start, x, a) - budget;
        let next = (x - residual * ((start + x + a) / (start + x))).clamp(0.0, hi);
        if libm::fabs(next - x) < 1e-14 {
            x = next;
            break;
        }
        x = next;
    }
    (supplied + x).min(avail)
}

#[derive(Clone, Copy, Default)]
struct Face {
    h: f64,
    normal: f64,
    tangent: f64,
    z: f64,
}

struct Transfer {
    donor: u32,
    receiver: u32,
    volume: f64,
    qx: f64,
    qy: f64,
}
const EXTERIOR: u32 = u32::MAX;

#[derive(Clone, Copy, Default)]
struct Link {
    l: u32,
    r: u32,
    scale: f64,
    y: bool,
    closed: bool,
}

#[derive(Default)]
struct Batch {
    fields: [[f64; 8]; 8],
    links: [Link; 8],
    count: usize,
    vectorize: bool,
}

struct Fluxes {
    batch: Batch,
    outgoing: Vec<f64>,
    transfers: Vec<Transfer>,
    qx: Vec<f64>,
    qy: Vec<f64>,
}

impl Fluxes {
    #[inline]
    fn face(
        &mut self,
        left: Option<(usize, Face)>,
        right: Option<(usize, Face)>,
        scale: f64,
        y: bool,
        boundary: BoundaryMode,
    ) {
        let closed = boundary == BoundaryMode::ClosedReflective;
        let (l, r, a, b) = match (left, right) {
            (Some((i, a)), Some((j, b))) => (i as u32, j as u32, a, b),
            (Some((i, mut a)), None) if a.h > H_DRY => {
                if !closed {
                    a.normal = a.normal.max(0.0);
                }
                let mut b = a;
                if closed {
                    b.normal = -a.normal;
                }
                (i as u32, EXTERIOR, a, b)
            }
            (None, Some((j, mut b))) if b.h > H_DRY => {
                if !closed {
                    b.normal = b.normal.min(0.0);
                }
                let mut a = b;
                if closed {
                    a.normal = -b.normal;
                }
                (EXTERIOR, j as u32, a, b)
            }
            _ => return,
        };
        // With the face pressure folded into the source below, a stationary
        // common surface contributes exactly zero to all three residuals.
        if a.normal == 0.0 && b.normal == 0.0 && a.tangent == b.tangent && a.h + a.z == b.h + b.z {
            return;
        }
        let link = Link {
            l,
            r,
            scale,
            y,
            closed,
        };
        if self.batch.vectorize {
            let k = self.batch.count;
            self.batch.links[k] = link;
            for (dst, v) in self
                .batch
                .fields
                .iter_mut()
                .zip([a.h, a.normal, a.tangent, a.z, b.h, b.normal, b.tangent, b.z])
            {
                dst[k] = v;
            }
            self.batch.count += 1;
            if k == 7 {
                self.flush();
            }
        } else {
            self.scatter(
                link,
                hll_hydrostatic_flux(a.h, a.normal, a.tangent, a.z, b.h, b.normal, b.tangent, b.z),
            );
        }
    }

    fn flush(&mut self) {
        if self.batch.count == 0 {
            return;
        }
        let [fh, fu, fv, pl, pr] = crate::simd::wide_hll(&self.batch.fields);
        for k in 0..self.batch.count {
            self.scatter(self.batch.links[k], (fh[k], fu[k], fv[k], pl[k], pr[k]));
        }
        self.batch.count = 0;
    }

    #[inline]
    fn scatter(&mut self, link: Link, flux: (f64, f64, f64, f64, f64)) {
        let Link {
            l,
            r,
            scale,
            y,
            closed,
        } = link;
        let (fh, fnorm, ftan, pl, pr) = flux;
        let (normal, tangent) = if y {
            (&mut self.qy, &mut self.qx)
        } else {
            (&mut self.qx, &mut self.qy)
        };
        let volume = fh * scale;
        if volume == 0.0 || (closed && (l == EXTERIOR || r == EXTERIOR)) {
            if l != EXTERIOR {
                normal[l as usize] -= (fnorm - pl) * scale;
                tangent[l as usize] -= ftan * scale;
            }
            if r != EXTERIOR {
                normal[r as usize] += (fnorm - pr) * scale;
                tangent[r as usize] += ftan * scale;
            }
            return;
        }
        // Hydrostatic pressure corrections belong to the cell, not to the donor.
        if l != EXTERIOR {
            normal[l as usize] += pl * scale;
        }
        if r != EXTERIOR {
            normal[r as usize] -= pr * scale;
        }
        let (donor, receiver, sign) = if volume > 0.0 {
            (l, r, 1.0)
        } else {
            (r, l, -1.0)
        };
        let (qx, qy) = if y { (ftan, fnorm) } else { (fnorm, ftan) };
        self.outgoing[donor as usize] += volume.abs();
        self.transfers.push(Transfer {
            donor,
            receiver,
            volume: volume.abs(),
            qx: sign * qx * scale,
            qy: sign * qy * scale,
        });
    }

    fn apply(&mut self, depth: &[f64], area: &[f64], delta: &mut [f64]) -> f64 {
        self.flush();
        for (i, total) in self.outgoing.iter_mut().enumerate() {
            let available = depth[i] * area[i];
            *total = if *total > available {
                available / *total
            } else {
                1.0
            };
        }
        let mut outflow = 0.0;
        for t in self.transfers.drain(..) {
            let i = t.donor as usize;
            let factor = self.outgoing[i];
            let volume = t.volume * factor;
            let qx = t.qx * factor;
            let qy = t.qy * factor;
            delta[i] -= volume;
            self.qx[i] -= qx;
            self.qy[i] -= qy;
            if t.receiver == EXTERIOR {
                outflow += volume;
            } else {
                let j = t.receiver as usize;
                delta[j] += volume;
                self.qx[j] += qx;
                self.qy[j] += qy;
            }
        }
        outflow
    }
}

/// Run the well-balanced 2D MUSCL-Hancock hydrostatic-reconstruction SWE solver.
pub fn simulate_swe(dem: &GridView<'_>, cfg: &SweConfig) -> Result<SweResult, HydroError> {
    dem.validate()?;
    cfg.validate()?;

    let w = dem.width as usize;
    let h = dem.height as usize;
    let len = w * h;
    if let Some(ref init) = cfg.initial_depth_m {
        if init
            .iter()
            .any(|h| !h.is_finite() || *h > f64::from(f32::MAX))
        {
            return Err(HydroError::InvalidParameter("invalid initial depth"));
        }
        if init.len() != len {
            return Err(HydroError::LengthMismatch);
        }
    }

    if let Some(s) = &cfg.subgrid {
        if s.cell_areas_m2.len() != len || s.col_widths_m.len() != w || s.row_heights_m.len() != h {
            return Err(HydroError::LengthMismatch);
        }
        if s.col_widths_m
            .iter()
            .chain(&s.row_heights_m)
            .any(|x| !x.is_finite() || *x <= 0.0)
            || s.cell_areas_m2
                .iter()
                .enumerate()
                .any(|(i, x)| !x.is_finite() || *x < 0.0 || (*x == 0.0 && dem.is_valid(i)))
        {
            return Err(HydroError::InvalidParameter("invalid subgrid geometry"));
        }
    }
    let dx_def = f64::from(dem.cell_size_x_m);
    let dy_def = f64::from(dem.cell_size_y_m);
    let col_w: Vec<f64> = cfg
        .subgrid
        .as_ref()
        .map(|s| s.col_widths_m.clone())
        .unwrap_or_else(|| vec![dx_def; w]);
    let row_h: Vec<f64> = cfg
        .subgrid
        .as_ref()
        .map(|s| s.row_heights_m.clone())
        .unwrap_or_else(|| vec![dy_def; h]);
    if col_w.len() != w || row_h.len() != h {
        return Err(HydroError::LengthMismatch);
    }

    let mut valid = vec![false; len];
    let mut z = vec![0.0f64; len];
    let mut area = vec![0.0f64; len];
    let mut depth = vec![0.0f64; len];
    let mut qx = vec![0.0f64; len];
    let mut qy = vec![0.0f64; len];
    let mut cum_infil = vec![0.0f64; len];

    let mut total_initial_m3 = 0.0f64;
    for (r, &rh) in row_h.iter().enumerate() {
        for (c, &cw) in col_w.iter().enumerate() {
            let i = r * w + c;
            if dem.is_valid(i) {
                valid[i] = true;
                z[i] = f64::from(dem.values[i]);
                let a = cfg
                    .subgrid
                    .as_ref()
                    .and_then(|s| s.cell_areas_m2.get(i).copied())
                    .unwrap_or(cw * rh);
                area[i] = a;
                if let Some(ref init) = cfg.initial_depth_m {
                    depth[i] = init[i].max(0.0);
                    total_initial_m3 += depth[i] * a;
                }
            }
        }
    }

    let unforced = cfg.hyetograph.is_empty()
        && cfg.rainfall_mm_h == 0.0
        && cfg.infiltration_mm_h == 0.0
        && cfg.green_ampt.is_none();
    // In a closed, uniform channel with identical cross sections the transverse
    // slopes and normal velocities stay zero. Every transverse face (including
    // the two walls) then has zero residual. Advance one row with the same
    // 2D CFL and donor limiter. Sum budgets in full raster order at both ends.
    let repeated = unforced
        && cfg.boundary == BoundaryMode::ClosedReflective
        && cfg.subgrid.is_none()
        && h > 1
        && (w..len).all(|i| {
            valid[i] == valid[i - w]
                && z[i].to_bits() == z[i - w].to_bits()
                && depth[i].to_bits() == depth[i - w].to_bits()
        });
    let h = if repeated { 1 } else { h };
    let len = w * h;

    // Stream one row tile at a time. Only the previous southern faces
    // and one eastern face are live across reconstruction boundaries.
    let mut south = vec![None; w];
    let mut eta = vec![0.0; len];
    const TILE: usize = 256;
    let mut slopes = [[0.0; TILE]; 8];
    let mut vx = vec![0.0; len];
    let mut vy = vec![0.0; len];
    let mut d_h = vec![0.0f64; len];
    let mut flux = Fluxes {
        batch: Batch {
            vectorize: crate::simd::has_wide_hll(),
            ..Default::default()
        },
        outgoing: vec![0.0; len],
        transfers: Vec::new(),
        qx: vec![0.0; len],
        qy: vec![0.0; len],
    };

    let total_s = cfg.total_duration_s();
    if !total_s.is_finite() {
        return Err(HydroError::InvalidParameter("total duration overflow"));
    }
    let mut t_s = 0.0f64;
    let mut steps = 0usize;
    let mut total_rainfall_m3 = 0.0f64;
    let mut total_infiltrated_m3 = 0.0f64;
    let mut total_outflow_m3 = 0.0f64;
    let mut max_depth_m = 0.0f64;
    let mut max_velocity_ms = 0.0f64;

    while t_s < total_s - 1e-12 && steps < cfg.max_steps {
        let (rain_ms, until_bound) = cfg.rainfall_at(t_s, total_s);
        crate::simd::velocity(&mut vx, &depth[..len], &qx[..len]);
        crate::simd::velocity(&mut vy, &depth[..len], &qy[..len]);
        let mut min_dt = MAX_DT_S.min(until_bound).max(1e-9);
        for (r, &rh) in row_h[..h].iter().enumerate() {
            for (c, &cw) in col_w.iter().enumerate() {
                let i = r * w + c;
                eta[i] = depth[i] + z[i];
                if depth[i] <= H_DRY {
                    continue;
                }
                let u = vx[i];
                let v = vy[i];
                let wave = libm::sqrt(GRAVITY * depth[i]);
                let sx = libm::fabs(u) + wave;
                let sy = libm::fabs(v) + wave;
                if sx > 0.0 {
                    min_dt = min_dt.min(cfg.cfl * cw / sx);
                }
                if sy > 0.0 {
                    min_dt = min_dt.min(cfg.cfl * rh / sy);
                }
            }
        }
        let dt = min_dt.max(1e-9).min(total_s - t_s);
        let half_dt = 0.5 * dt;

        d_h.fill(0.0);
        flux.qx.fill(0.0);
        flux.qy.fill(0.0);
        flux.outgoing.fill(0.0);
        south.fill(None);
        // 1. MUSCL slope-limited reconstruction + well-balanced Hancock half-step predictor.
        for (r, &dy) in row_h[..h].iter().enumerate() {
            let mut left = None;
            for start in (0..w).step_by(TILE) {
                let end = (start + TILE).min(w);
                let first = r * w + start;
                for (d, field) in [&eta, &z, &vx, &vy].into_iter().enumerate() {
                    let lo = start.max(1);
                    let hi = end.min(w - 1);
                    if hi > lo {
                        let j = r * w + lo;
                        let k = r * w + hi;
                        crate::simd::slope(
                            &mut slopes[d][lo - start..hi - start],
                            &field[j - 1..k - 1],
                            &field[j..k],
                            &field[j + 1..k + 1],
                        );
                    }
                    if r > 0 && r + 1 < h {
                        let last = r * w + end;
                        crate::simd::slope(
                            &mut slopes[d + 4][..end - start],
                            &field[first - w..last - w],
                            &field[first..last],
                            &field[first + w..last + w],
                        );
                    }
                }
                for (offset, &dx) in col_w[start..end].iter().enumerate() {
                    let c = start + offset;
                    let i = first + offset;
                    if !valid[i] {
                        flux.face(left.take(), None, dt * dy, false, cfg.boundary);
                        flux.face(south[c].take(), None, dt * dx, true, cfg.boundary);
                        continue;
                    }
                    let hi = depth[i];
                    let zi = z[i];
                    let etai = hi + zi;
                    let ui = vx[i];
                    let vi = vy[i];

                    let dry_cell = hi <= H_DRY;
                    // Invalid cells retain zero depth. Disable both slopes at dry
                    // interfaces after computing independent contiguous lane batches.
                    let limited = |d: usize| {
                        (
                            slopes[d][offset],
                            slopes[d + 1][offset],
                            slopes[d + 2][offset],
                            slopes[d + 3][offset],
                        )
                    };
                    let (d_eta_x, d_zx, d_ux, d_vx) = if !dry_cell
                        && c > 0
                        && c + 1 < w
                        && depth[i - 1] > H_DRY
                        && depth[i + 1] > H_DRY
                    {
                        limited(0)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let (d_eta_y, d_zy, d_uy, d_vy) = if !dry_cell
                        && r > 0
                        && r + 1 < h
                        && depth[i - w] > H_DRY
                        && depth[i + w] > H_DRY
                    {
                        limited(4)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };

                    // Positivity-preserving clamp on bed/free-surface slopes so lake-at-rest stays exact.
                    let mut dzx = d_zx;
                    let mut dzy = d_zy;
                    if d_eta_x == 0.0 && ui == 0.0 && vi == 0.0 {
                        // Preserve exact lake-at-rest even over steep submerged bumps.
                        let max_z = hi * 1.99;
                        dzx = dzx.clamp(-max_z, max_z);
                    } else {
                        let dhx = d_eta_x - dzx;
                        if hi - 0.5 * libm::fabs(dhx) < 0.0 {
                            dzx = d_eta_x;
                        }
                    }
                    if d_eta_y == 0.0 && ui == 0.0 && vi == 0.0 {
                        let max_z = hi * 1.99;
                        dzy = dzy.clamp(-max_z, max_z);
                    } else {
                        let dhy = d_eta_y - dzy;
                        if hi - 0.5 * libm::fabs(dhy) < 0.0 {
                            dzy = d_eta_y;
                        }
                    }

                    let zw_i = zi - 0.5 * dzx;
                    let ze_i = zi + 0.5 * dzx;
                    let zn_i = zi - 0.5 * dzy;
                    let zs_i = zi + 0.5 * dzy;

                    let hw0 = (etai - 0.5 * d_eta_x - zw_i).max(0.0);
                    let he0 = (etai + 0.5 * d_eta_x - ze_i).max(0.0);
                    let hn0 = (etai - 0.5 * d_eta_y - zn_i).max(0.0);
                    let hs0 = (etai + 0.5 * d_eta_y - zs_i).max(0.0);

                    // Well-balanced Hancock half-step update: bed-slope source cancels `0.5*g*h^2`
                    // pressure gradient identically whenever `eta = const` and `u = v = 0`.
                    let d_h_half = -half_dt
                        * ((he0 * (ui + 0.5 * d_ux) - hw0 * (ui - 0.5 * d_ux)) / dx
                            + (hs0 * (vi + 0.5 * d_vy) - hn0 * (vi - 0.5 * d_vy)) / dy);
                    let d_u_half =
                        -half_dt * (ui * d_ux / dx + vi * d_uy / dy + GRAVITY * d_eta_x / dx);
                    let d_v_half =
                        -half_dt * (ui * d_vx / dx + vi * d_vy / dy + GRAVITY * d_eta_y / dy);

                    let (dh_p, du_p, dv_p) = if hw0 + d_h_half >= 0.0
                        && he0 + d_h_half >= 0.0
                        && hn0 + d_h_half >= 0.0
                        && hs0 + d_h_half >= 0.0
                        && !dry_cell
                    {
                        (d_h_half, d_u_half, d_v_half)
                    } else {
                        (0.0, 0.0, 0.0)
                    };

                    let speed = |v: f64| v.clamp(-MAX_SPEED_MS, MAX_SPEED_MS);
                    let west = Face {
                        h: hw0 + dh_p,
                        normal: speed(ui - 0.5 * d_ux + du_p),
                        tangent: speed(vi - 0.5 * d_vx + dv_p),
                        z: zw_i,
                    };
                    let east = Face {
                        h: he0 + dh_p,
                        normal: speed(ui + 0.5 * d_ux + du_p),
                        tangent: speed(vi + 0.5 * d_vx + dv_p),
                        z: ze_i,
                    };
                    let north = Face {
                        h: hn0 + dh_p,
                        normal: speed(vi - 0.5 * d_vy + dv_p),
                        tangent: speed(ui - 0.5 * d_uy + du_p),
                        z: zn_i,
                    };
                    let next = Face {
                        h: hs0 + dh_p,
                        normal: speed(vi + 0.5 * d_vy + dv_p),
                        tangent: speed(ui + 0.5 * d_uy + du_p),
                        z: zs_i,
                    };
                    // Combine cell pressure and bed slope analytically:
                    // -(he²-hw²) - (he+hw)(ze-zw) = -(he+hw) Δη.
                    // This avoids cancellation error over a stationary lake.
                    flux.qx[i] = -0.5 * GRAVITY * (east.h + west.h) * d_eta_x * dy * dt;
                    flux.qy[i] = -0.5 * GRAVITY * (next.h + north.h) * d_eta_y * dx * dt;
                    flux.face(left, Some((i, west)), dt * dy, false, cfg.boundary);
                    flux.face(south[c], Some((i, north)), dt * dx, true, cfg.boundary);
                    left = Some((i, east));
                    south[c] = Some((i, next));
                }
            }
            flux.face(left, None, dt * dy, false, cfg.boundary);
        }
        for (face, &dx) in south.iter().zip(&col_w) {
            flux.face(*face, None, dt * dx, true, cfg.boundary);
        }
        let outflow = flux.apply(&depth, &area, &mut d_h);
        total_outflow_m3 += outflow;

        // 4. Corrector update + rainfall + Green-Ampt infiltration + semi-implicit Manning friction.
        let const_infil_ms = cfg.infiltration_mm_h / 3_600_000.0;
        let ga_setup = cfg.green_ampt.map(|ga| {
            (
                ga.ks_mm_h / 3_600_000.0,
                ga.suction_head_m * ga.moisture_deficit,
            )
        });

        let mut unchanged = unforced && outflow == 0.0;
        for i in 0..len {
            if !valid[i] || area[i] <= 0.0 {
                continue;
            }
            let inv_a = 1.0 / area[i];
            let mut h_next = depth[i] + d_h[i] * inv_a;
            let mut qx_next = qx[i] + flux.qx[i] * inv_a;
            let mut qy_next = qy[i] + flux.qy[i] * inv_a;

            if h_next < 0.0 {
                h_next = 0.0;
                qx_next = 0.0;
                qy_next = 0.0;
            }

            let rain_d = rain_ms * dt;
            total_rainfall_m3 += rain_d * area[i];
            let infil_d = if let Some((ks_ms, a_m)) = ga_setup {
                let d_f = green_ampt_step(cum_infil[i], h_next, rain_ms, dt, ks_ms, a_m);
                cum_infil[i] += d_f;
                d_f
            } else {
                (const_infil_ms * dt).min(h_next + rain_d)
            };
            total_infiltrated_m3 += infil_d * area[i];
            h_next = (h_next + rain_d - infil_d).max(0.0);

            if h_next <= H_DRY {
                qx_next = 0.0;
                qy_next = 0.0;
            } else if cfg.manning_n > 0.0 {
                let q_mag = libm::hypot(qx_next, qy_next);
                if q_mag > 0.0 {
                    let denom = 1.0
                        + GRAVITY * cfg.manning_n * cfg.manning_n * q_mag * dt
                            / libm::pow(h_next, 7.0 / 3.0);
                    qx_next /= denom;
                    qy_next /= denom;
                }
            }

            if unchanged {
                unchanged = depth[i].to_bits() == h_next.to_bits()
                    && qx[i].to_bits() == qx_next.to_bits()
                    && qy[i].to_bits() == qy_next.to_bits();
            }
            depth[i] = h_next;
            qx[i] = qx_next;
            qy[i] = qy_next;
        }

        if t_s + dt <= t_s {
            return Err(HydroError::InvalidParameter(
                "timestep below time resolution",
            ));
        }
        t_s += dt;
        steps += 1;
        // An identical state with identical forcing gives the same CFL limit
        // and residuals. Preserve the exact clock additions and recompute any
        // shortened last step (a different dt can change rounding).
        while unchanged && steps < cfg.max_steps && t_s < total_s - 1e-12 && total_s - t_s >= dt {
            if t_s + dt <= t_s {
                return Err(HydroError::InvalidParameter(
                    "timestep below time resolution",
                ));
            }
            t_s += dt;
            steps += 1;
        }
    }

    let len = dem.values.len();
    if repeated {
        for field in [&mut depth, &mut qx, &mut qy] {
            for i in (w..len).step_by(w) {
                field.copy_within(..w, i);
            }
        }
    }
    let mut depth_m = vec![f32::NAN; len];
    let mut vel_x_ms = vec![f32::NAN; len];
    let mut vel_y_ms = vec![f32::NAN; len];
    let mut total_final_m3 = 0.0f64;

    for i in 0..len {
        if !valid[i] {
            continue;
        }
        let h_val = depth[i];
        let vx = recover_vel(h_val, qx[i]);
        let vy = recover_vel(h_val, qy[i]);
        depth_m[i] = h_val as f32;
        vel_x_ms[i] = vx as f32;
        vel_y_ms[i] = vy as f32;
        total_final_m3 += h_val * area[i];
        if h_val > max_depth_m {
            max_depth_m = h_val;
        }
        let speed = libm::hypot(vx, vy);
        if speed > max_velocity_ms {
            max_velocity_ms = speed;
        }
    }

    Ok(SweResult {
        width: dem.width,
        height: dem.height,
        depth_m,
        vel_x_ms,
        vel_y_ms,
        max_depth_m,
        max_velocity_ms,
        total_initial_m3,
        total_final_m3,
        total_rainfall_m3,
        total_infiltrated_m3,
        total_outflow_m3,
        steps,
        simulated_s: t_s,
    })
}

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
#[test]
fn simd_parity_hll_wet_dry_and_transcritical_faces() {
    if !crate::simd::has_wide_hll() {
        return;
    }
    let mut fields = [[0.0; 8]; 8];
    let mut seed = 53u32;
    for _ in 0..128 {
        for (row, field) in fields.iter_mut().enumerate() {
            for value in field {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = f64::from(seed) / f64::from(u32::MAX);
                *value = match row % 4 {
                    0 => {
                        if x < 0.25 {
                            0.0
                        } else {
                            2.0 * x
                        }
                    }
                    3 => x - 0.5,
                    _ => 14.0 * x - 7.0,
                };
            }
        }
        let batch = crate::simd::wide_hll(&fields);
        for lane in 0..8 {
            let [hl, ul, vl, zl, hr, ur, vr, zr] = fields.map(|row| row[lane]);
            let (h, u, v, l, r) = hll_hydrostatic_flux(hl, ul, vl, zl, hr, ur, vr, zr);
            for (field, reference) in batch.iter().zip([h, u, v, l, r]) {
                assert!((field[lane] - reference).abs() <= 1e-13 * reference.abs().max(1.0));
            }
        }
    }
}

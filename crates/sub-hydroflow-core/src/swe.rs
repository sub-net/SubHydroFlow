//! Well-balanced second-order MUSCL-Hancock hydrostatic-reconstruction 2D shallow-water
//! solver (`MH-HR`) with single HLL interface flux, positivity preservation, adaptive CFL,
//! semi-implicit Manning friction, rainfall hyetographs, and modified Green-Ampt infiltration.

use alloc::vec;
use alloc::vec::Vec;

use crate::grid::{GridView, SubgridArea};
use crate::HydroError;
mod kernel;
mod lanes;
use kernel::{Step, Water};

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

/// Run the well-balanced 2D MUSCL-Hancock hydrostatic-reconstruction SWE solver.
pub fn simulate_swe(dem: &GridView<'_>, cfg: &SweConfig) -> Result<SweResult, HydroError> {
    simulate_with(dem, cfg, |step| step.run())
}

fn simulate_with(
    dem: &GridView<'_>,
    cfg: &SweConfig,
    advance: impl Fn(&mut Step<'_>),
) -> Result<SweResult, HydroError> {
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

    let mut min_dt = MAX_DT_S;
    let mut z = vec![0.0f64; len];
    let mut area = vec![0.0f64; len];
    let mut depth = vec![-1.0f64; len];
    let mut qx = vec![0.0f64; len];
    let mut qy = vec![0.0f64; len];
    let mut cum_infil = vec![0.0f64; len];

    let mut total_initial_m3 = 0.0f64;
    for (r, &rh) in row_h.iter().enumerate() {
        for (c, &cw) in col_w.iter().enumerate() {
            let i = r * w + c;
            if dem.is_valid(i) {
                z[i] = f64::from(dem.values[i]);
                let a = cfg
                    .subgrid
                    .as_ref()
                    .and_then(|s| s.cell_areas_m2.get(i).copied())
                    .unwrap_or(cw * rh);
                area[i] = a;
                depth[i] = 0.;
                if let Some(ref init) = cfg.initial_depth_m {
                    depth[i] = init[i].max(0.0);
                    total_initial_m3 += depth[i] * a;
                    if depth[i] > H_DRY {
                        let wave = libm::sqrt(GRAVITY * depth[i]);
                        min_dt = min_dt.min(cfg.cfl * cw / wave).min(cfg.cfl * rh / wave);
                    }
                }
            }
        }
    }

    if !min_dt.is_finite() || min_dt < 1e-9 {
        return Err(HydroError::InvalidParameter(
            "CFL timestep falls below 1e-9 s",
        ));
    }
    let mut old = Water {
        h: depth,
        u: vec![0.; len],
        v: vec![0.; len],
    };
    let mut next = Water {
        h: vec![0.; len],
        u: vec![0.; len],
        v: vec![0.; len],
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
        if !min_dt.is_finite() || min_dt < 1e-9 {
            return Err(HydroError::InvalidParameter(
                "CFL timestep falls below 1e-9 s",
            ));
        }
        let (rain_ms, until_bound) = cfg.rainfall_at(t_s, total_s);
        let dt = min_dt.min(until_bound).max(1e-9).min(total_s - t_s);
        let mut step = Step {
            width: w,
            height: h,
            cfg,
            dx: &col_w,
            dy: &row_h,
            area: &area,
            z: &z,
            old: &old,
            first: 0,
            next_h: &mut next.h,
            next_u: &mut next.u,
            next_v: &mut next.v,
            qx: &mut qx,
            qy: &mut qy,
            cum: &mut cum_infil,
            rain: rain_ms,
            dt,
            min_dt,
            rainfall: 0.,
            infiltrated: 0.,
            outflow: 0.,
        };
        advance(&mut step);
        total_rainfall_m3 += step.rainfall;
        total_infiltrated_m3 += step.infiltrated;
        total_outflow_m3 += step.outflow;
        min_dt = step.min_dt;
        core::mem::swap(&mut old, &mut next);
        if t_s + dt <= t_s {
            return Err(HydroError::InvalidParameter(
                "timestep below time resolution",
            ));
        }
        t_s += dt;
        steps += 1;
    }
    let depth = old.h;
    let mut depth_m = vec![f32::NAN; len];
    let mut vel_x_ms = vec![f32::NAN; len];
    let mut vel_y_ms = vec![f32::NAN; len];
    let mut total_final_m3 = 0.0f64;

    for i in 0..len {
        if area[i] == 0. {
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

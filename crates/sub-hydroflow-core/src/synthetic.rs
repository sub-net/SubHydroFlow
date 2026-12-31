//! Deterministic synthetic terrain generators for tests, CLI demos, and CI benchmarks.

use alloc::vec;
use alloc::vec::Vec;

use crate::grid::{OwnedGrid, DEFAULT_NODATA_BITS};

/// Generate a crater basin DEM containing an interior closed depression and sloping rim.
pub fn crater_basin_dem(width: u32, height: u32, cell_m: f32) -> OwnedGrid {
    let w = width as usize;
    let h = height as usize;
    let cx = (w - 1) as f64 * 0.5;
    let cy = (h - 1) as f64 * 0.5;
    let r_max = cx.min(cy).max(1.0);
    let mut values = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            let dx = (c as f64 - cx) / r_max;
            let dy = (r as f64 - cy) / r_max;
            let dist = libm::hypot(dx, dy);
            let rim_t = (dist - 0.55) / 0.22;
            let pit_t = dist / 0.28;
            let rim = 10.0 * libm::exp(-(rim_t * rim_t));
            let pit = -6.0 * libm::exp(-(pit_t * pit_t));
            let tilt = 0.8 * dy + 0.3 * dx;
            let z = 100.0 + rim + pit + tilt;
            values.push(z as f32);
        }
    }
    OwnedGrid {
        width,
        height,
        origin_x_m: 0.0,
        origin_y_m: f64::from(height) * f64::from(cell_m),
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        values,
        subgrid: None,
    }
}

/// Generate a bumpy bathymetry DEM for verifying exact lake-at-rest equilibrium.
pub fn bumpy_lake_dem(width: u32, height: u32, cell_m: f32) -> OwnedGrid {
    let w = width as usize;
    let h = height as usize;
    let mut values = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            let x = c as f64 * f64::from(cell_m);
            let y = r as f64 * f64::from(cell_m);
            let dx = x - 16.0;
            let dy = y - 16.0;
            let bump1 = 1.6 * libm::exp(-(dx * dx + dy * dy) / 24.0);
            let bump2 = 0.8 * libm::sin(x * 0.25) * libm::cos(y * 0.22);
            values.push((1.0 + bump1 + bump2) as f32);
        }
    }
    OwnedGrid {
        width,
        height,
        origin_x_m: 0.0,
        origin_y_m: f64::from(height) * f64::from(cell_m),
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        values,
        subgrid: None,
    }
}

/// Generate a synthetic meandering alpine river streambed with emergent obstacles.
pub fn alpine_streambed_dem(width: u32, height: u32, cell_m: f32) -> OwnedGrid {
    let w = width as usize;
    let h = height as usize;
    let half_w = w as f32 * cell_m * 0.5;
    let len_z = (h as f32 * cell_m).max(1.0);
    let boulders: [(f32, f32, f32); 8] = [
        (-2.0, 0.16, 1.6),
        (2.8, 0.26, 2.0),
        (-1.1, 0.39, 1.5),
        (1.8, 0.50, 1.9),
        (-2.5, 0.62, 1.7),
        (0.7, 0.72, 1.5),
        (2.6, 0.82, 1.8),
        (-1.6, 0.90, 1.4),
    ];
    let mut values = vec![0.0f32; w * h];
    for j in 0..h {
        let z_rel = (j as f32 + 0.5) * cell_m;
        let z_norm = z_rel / len_z;
        let axis = half_w * 0.22 * libm::sinf(z_rel * 0.05 + 0.4);
        let half_chan = half_w * 0.38;
        for i in 0..w {
            let x_rel = (i as f32 + 0.5) * cell_m - half_w;
            let bank_u = libm::fabsf(x_rel - axis) / half_chan.max(1.0);
            let mut z = if bank_u < 1.0 {
                -1.4 * (1.0 - bank_u * bank_u) - 0.15
            } else {
                0.8 + (bank_u - 1.0) * 1.5
            };
            for &(bx, bz_n, rad) in &boulders {
                let d = libm::hypotf(x_rel - bx, (z_norm - bz_n) * len_z);
                if d < rad {
                    let t = 1.0 - d / rad;
                    z = z.max(0.55 * t * t + 0.12);
                }
            }
            values[j * w + i] = z;
        }
    }
    OwnedGrid {
        width,
        height,
        origin_x_m: 0.0,
        origin_y_m: f64::from(height) * f64::from(cell_m),
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        values,
        subgrid: None,
    }
}

/// Generate a smooth hemispherical bowl DEM centered in the grid for SVF validation.
pub fn hemispherical_bowl_dem(
    width: u32,
    height: u32,
    cell_m: f32,
    depth_m: f32,
    radius_m: f32,
) -> OwnedGrid {
    let w = width as usize;
    let h = height as usize;
    let cx = (w - 1) as f64 * 0.5 * f64::from(cell_m);
    let cy = (h - 1) as f64 * 0.5 * f64::from(cell_m);
    let r_lim = f64::from(radius_m).max(1.0);
    let d_max = f64::from(depth_m);
    let mut values = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            let x = c as f64 * f64::from(cell_m) - cx;
            let y = r as f64 * f64::from(cell_m) - cy;
            let dist = libm::hypot(x, y);
            let z = if dist < r_lim {
                // Uniform elevation wall outside radius r_lim gives exact horizon tan(alpha) = d_max / r_lim at center.
                let t = dist / r_lim;
                if t < 0.08 {
                    0.0
                } else {
                    d_max * t * t
                }
            } else {
                d_max
            };
            values.push(z as f32);
        }
    }
    OwnedGrid {
        width,
        height,
        origin_x_m: 0.0,
        origin_y_m: f64::from(height) * f64::from(cell_m),
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        values,
        subgrid: None,
    }
}

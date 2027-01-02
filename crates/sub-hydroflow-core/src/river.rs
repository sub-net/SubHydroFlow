//! Steady depth-weighted Laplace river flowmap baker (`psi`), Zhang-Suen centerline
//! skeletonization, and `RGBA16F` packing `(vx, vz, advected_foam, psi)`.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::grid::{rgba16f, GridView};
use crate::HydroError;

/// Configuration for [`solve_river_flow`].
#[derive(Clone, Copy, Debug)]
pub struct RiverConfig {
    /// Positive discharge velocity scaling factor.
    pub discharge_scale: f32,
    /// Bed threshold above which cells act as emergent obstacles (`m`, default `0.061`).
    pub obstacle_height_m: f32,
}

impl Default for RiverConfig {
    fn default() -> Self {
        Self {
            discharge_scale: 1.0,
            obstacle_height_m: 0.061,
        }
    }
}

/// Extracted river centerline polyline in integer grid coordinates and elevation units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RiverSpline {
    pub width_cells: u32,
    pub points: Vec<(u32, u32, i32)>,
}

/// Output arrays and packed `RGBA16F` flowmap bytes from [`solve_river_flow`].
#[derive(Clone, Debug)]
pub struct RiverResult {
    pub width: u32,
    pub height: u32,
    pub vx: Vec<f32>,
    pub vz: Vec<f32>,
    pub foam: Vec<f32>,
    pub psi: Vec<f32>,
    pub obstacle_mask: Vec<u8>,
    pub rgba16f: Vec<u8>,
    pub mean_wet_speed_mps: f32,
    pub max_speed_mps: f32,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn downsample_area(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut sum = 0.0f32;
            let mut cnt = 0u32;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    sum += src[sy * sw + sx];
                    cnt += 1;
                }
            }
            dst[y * dw + x] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        }
    }
    dst
}

fn upsample_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5;
        let y0 = libm::floorf(fy).clamp(0.0, (sh - 1) as f32) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let x0 = libm::floorf(fx).clamp(0.0, (sw - 1) as f32) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);

            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let a = v00 + (v10 - v00) * tx;
            let b = v01 + (v11 - v01) * tx;
            dst[y * dw + x] = a + (b - a) * ty;
        }
    }
    dst
}

fn flood_fill_bank(mask: &mut [u8], w: usize, h: usize, seeds: &[(usize, usize)], label: u8) {
    let mut q = VecDeque::new();
    for &(x, y) in seeds {
        let idx = y * w + x;
        if mask[idx] == 1 {
            mask[idx] = label;
            q.push_back((x, y));
        }
    }
    while let Some((x, y)) = q.pop_front() {
        let neighbors = [
            (x > 0).then(|| (x - 1, y)),
            (x + 1 < w).then(|| (x + 1, y)),
            (y > 0).then(|| (x, y - 1)),
            (y + 1 < h).then(|| (x, y + 1)),
        ];
        for nb in neighbors.into_iter().flatten() {
            let ni = nb.1 * w + nb.0;
            if mask[ni] == 1 {
                mask[ni] = label;
                q.push_back(nb);
            }
        }
    }
}

/// Solve `div(d^-0.74 * grad(psi)) = 0` via 5-level multigrid Red-Black SOR.
///
/// Negative bed values indicate water depth below the water surface (`depth = -bed`).
/// Bank walls connected to left/right boundaries hold Dirichlet `psi = 0` and `psi = 1`.
/// Emergent boulders/islands (`mask == 1`) receive high conductivity (`cond = 98.0`)
/// so streamlines bend cleanly around every obstruction.
pub fn solve_river_flow(bed: &GridView<'_>, cfg: &RiverConfig) -> Result<RiverResult, HydroError> {
    bed.validate()?;
    if !cfg.discharge_scale.is_finite() || cfg.discharge_scale <= 0.0 {
        return Err(HydroError::InvalidParameter("discharge_scale must be > 0"));
    }
    if !cfg.obstacle_height_m.is_finite() {
        return Err(HydroError::InvalidParameter(
            "obstacle_height_m must be finite",
        ));
    }
    let w = bed.width as usize;
    let h = bed.height as usize;
    if w < 4 || h < 4 {
        return Err(HydroError::InvalidDimensions);
    }
    let len = w * h;
    let dx = bed.cell_size_x_m;
    let dy = bed.cell_size_y_m;

    let bed_clean: Vec<f32> = (0..len)
        .map(|i| if bed.is_valid(i) { bed.values[i] } else { 1.0 })
        .collect();

    let mut psi = vec![0.0f32; len];
    for y in 0..h {
        for x in 0..w {
            psi[y * w + x] = (x as f32 / (w - 1) as f32).clamp(0.0, 1.0);
        }
    }

    let levels: [(usize, usize); 5] = [(16, 260), (8, 180), (4, 130), (2, 84), (1, 56)];
    let mut cur_w = w;
    let mut cur_h = h;
    let mut obstacle_mask = vec![0u8; len];

    for &(block, passes) in &levels {
        let lw = (w / block).max(8).min(w);
        let lh = (h / block).max(8).min(h);
        if block > 1 && lw == w && lh == h {
            continue;
        }
        let lbed = if lw == w && lh == h {
            bed_clean.clone()
        } else {
            downsample_area(&bed_clean, w, h, lw, lh)
        };
        let mut mask = vec![0u8; lw * lh];
        for i in 0..lw * lh {
            if lbed[i] > cfg.obstacle_height_m {
                mask[i] = 1;
            }
        }
        let left_seeds: Vec<(usize, usize)> = (0..lh).map(|y| (0, y)).collect();
        let right_seeds: Vec<(usize, usize)> = (0..lh).map(|y| (lw - 1, y)).collect();
        flood_fill_bank(&mut mask, lw, lh, &left_seeds, 2);
        flood_fill_bank(&mut mask, lw, lh, &right_seeds, 3);

        let mut inv_cond = vec![0.0f32; lw * lh];
        for i in 0..lw * lh {
            let cond = if mask[i] != 0 {
                98.0f32
            } else {
                let d = (-lbed[i]).max(0.05);
                1.0 / libm::powf(d, 0.74)
            };
            inv_cond[i] = 1.0 / cond;
        }

        // Split each colour by row parity. In each of the four planes all
        // neighbour offsets are constant, so a whole plane uses one SIMD call.
        // Missing neighbours and unused lanes have zero weights. Guard rows
        // keep the shifted slices in bounds even at the ends of the plane.
        let pitch = lw.div_ceil(2);
        let count = (pitch * lh.div_ceil(2)).next_multiple_of(16);
        let plane = count + 2 * pitch;
        let size = 2 * plane;
        let packed = |x: usize, y: usize| (y & 1) * plane + (y / 2 + 1) * pitch + x / 2;
        let mut weights: [[Vec<f32>; 5]; 2] =
            core::array::from_fn(|_| core::array::from_fn(|_| vec![0.0; size]));
        for y in 0..lh {
            for x in 0..lw {
                let idx = y * lw + x;
                if mask[idx] >= 2 {
                    continue;
                }
                let ic0 = inv_cond[idx];
                let mut sum = 0.0f32;
                let mut ws = [0.0f32; 4];
                if y > 0 {
                    ws[0] = 2.0 / (ic0 + inv_cond[idx - lw]);
                    sum += ws[0];
                }
                if y + 1 < lh {
                    ws[1] = 2.0 / (ic0 + inv_cond[idx + lw]);
                    sum += ws[1];
                }
                if x > 0 {
                    ws[2] = 2.0 / (ic0 + inv_cond[idx - 1]);
                    sum += ws[2];
                }
                if x + 1 < lw {
                    ws[3] = 2.0 / (ic0 + inv_cond[idx + 1]);
                    sum += ws[3];
                }
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for slot in &mut ws {
                        *slot *= inv;
                    }
                    let planes = &mut weights[(x + y) & 1];
                    let j = packed(x, y);
                    for (plane, w) in planes.iter_mut().zip(ws) {
                        plane[j] = w;
                    }
                    planes[4][j] = 1.72;
                }
            }
        }

        let mut lpsi = if cur_w == lw && cur_h == lh {
            psi
        } else {
            upsample_bilinear(&psi, cur_w, cur_h, lw, lh)
        };
        for i in 0..lw * lh {
            if mask[i] == 2 {
                lpsi[i] = 0.0;
            } else if mask[i] == 3 {
                lpsi[i] = 1.0;
            }
        }

        let mut colors = [vec![0.0; size], vec![0.0; size]];
        for y in 0..lh {
            for x in 0..lw {
                colors[(x + y) & 1][packed(x, y)] = lpsi[y * lw + x];
            }
        }
        for _ in 0..passes {
            for (color, planes) in weights.iter().enumerate() {
                let [red, black] = &mut colors;
                let (out, source) = if color == 0 {
                    (red, black)
                } else {
                    (black, red)
                };
                for parity in 0..2 {
                    let i = packed(0, parity);
                    let west = i + (color ^ parity) - 1;
                    let north = packed(0, 1 - parity) - (1 - parity) * pitch;
                    let neighbors =
                        [north, north + pitch, west, west + 1].map(|j| &source[j..j + count]);
                    let coefficients = planes.each_ref().map(|p| &p[i..i + count]);
                    crate::simd::sor(&mut out[i..i + count], neighbors, coefficients);
                }
            }
        }
        for y in 0..lh {
            for x in 0..lw {
                lpsi[y * lw + x] = colors[(x + y) & 1][packed(x, y)];
            }
        }

        psi = lpsi;
        cur_w = lw;
        cur_h = lh;
        if lw == w && lh == h {
            obstacle_mask = mask;
        }
    }

    // Derive velocity (vx, vz) = scale * (-dpsi/dz, +dpsi/dx) (90 deg rotated stream gradient).
    let mut vx = vec![0.0f32; len];
    let mut vz = vec![0.0f32; len];
    let mut foam = vec![0.0f32; len];
    let mut speed_sum = 0.0f64;
    let mut wet_n = 0usize;
    let mut max_speed = 0.0f32;

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let dy_span = ((yp - ym).max(1) as f32) * dy;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let dx_span = ((xp - xm).max(1) as f32) * dx;
            let idx = y * w + x;

            let dpsi_dx = (psi[y * w + xp] - psi[y * w + xm]) / dx_span;
            let dpsi_dz = (psi[yp * w + x] - psi[ym * w + x]) / dy_span;
            if obstacle_mask[idx] == 0 {
                let ux = -dpsi_dz * cfg.discharge_scale * 20.0;
                let uz = dpsi_dx * cfg.discharge_scale * 20.0;
                let spd = libm::hypotf(ux, uz);
                vx[idx] = ux;
                vz[idx] = uz;
                let shallow = smoothstep(0.0, 0.45, -bed_clean[idx]);
                foam[idx] =
                    ((1.0 - shallow) * 0.75 + smoothstep(0.8, 3.0, spd) * 0.65).clamp(0.0, 1.0);
                speed_sum += f64::from(spd);
                wet_n += 1;
                if spd > max_speed {
                    max_speed = spd;
                }
            } else {
                foam[idx] = if obstacle_mask[idx] == 1 { 0.85 } else { 0.0 };
            }
        }
    }

    let mean_wet_speed_mps = if wet_n > 0 {
        (speed_sum / wet_n as f64) as f32
    } else {
        0.0
    };

    let rgba16f = rgba16f([&vx, &vz, &foam, &psi]);
    Ok(RiverResult {
        width: bed.width,
        height: bed.height,
        vx,
        vz,
        foam,
        psi,
        obstacle_mask,
        rgba16f,
        mean_wet_speed_mps,
        max_speed_mps: max_speed,
    })
}

/// Extract non-spliced river centerline polylines using Zhang-Suen skeleton thinning
/// with tile-edge anchor preservation and right-angle diagonal suppression.
pub fn extract_river_splines(
    flow_mask: &[u8],
    heights: &[i32],
    width: usize,
    height: usize,
) -> Vec<RiverSpline> {
    if width == 0
        || height == 0
        || width.checked_mul(height) != Some(flow_mask.len())
        || heights.len() != flow_mask.len()
        || flow_mask.len() > crate::MAX_SOLVER_CELLS
    {
        return Vec::new();
    }
    let pitch = width + 2;
    let north = -(pitch as isize);
    let steps = [
        north,
        north + 1,
        1,
        1 - north,
        -north,
        -north - 1,
        -1,
        north - 1,
    ];
    let mut wet = vec![false; pitch * (height + 2)];
    let mut cells = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if flow_mask[y * width + x] != 0 {
                let ci = (y + 1) * pitch + (x + 1);
                wet[ci] = true;
                cells.push(ci);
            }
        }
    }

    // Preserve midpoint anchors where channels cross domain edges.
    let mut anchor = vec![false; wet.len()];
    for (first, step, count) in [
        (pitch + 1, 1usize, width),
        (height * pitch + 1, 1usize, width),
        (pitch + 1, pitch, height),
        (pitch + width, pitch, height),
    ] {
        let mut start = 0usize;
        for i in 0..=count {
            let is_wet = i < count && wet[first + i * step];
            if !is_wet {
                if start < i {
                    anchor[first + ((start + i - 1) / 2) * step] = true;
                }
                start = i + 1;
            }
        }
    }

    let mut remove = Vec::new();
    loop {
        let mut changed = false;
        for phase in [0usize, 4] {
            for &i in &cells {
                if anchor[i] || !wet[i] {
                    continue;
                }
                let mut n = steps.map(|d| wet[i.wrapping_add_signed(d)]);
                let cnt = n.iter().filter(|&&b| b).count();
                if !(2..=6).contains(&cnt) {
                    continue;
                }
                n.rotate_left(phase);
                let transitions = (0..8).filter(|&j| n[j] && !n[(j + 1) % 8]).count();
                if transitions == 1 && !(n[2] && n[4] && (n[0] || n[6])) {
                    remove.push(i);
                }
            }
            changed |= !remove.is_empty();
            for i in remove.drain(..) {
                wet[i] = false;
            }
        }
        if !changed {
            break;
        }
    }

    let mut edges = vec![0u8; wet.len()];
    for &i in &cells {
        if !wet[i] {
            continue;
        }
        let nb = steps.map(|d| wet[i.wrapping_add_signed(d)]);
        for d in 0..8 {
            if nb[d] && (d % 2 == 0 || !(nb[d - 1] || nb[(d + 1) % 8])) {
                edges[i] |= 1 << d;
            }
        }
    }

    let mut remaining = edges.clone();
    let mut splines = Vec::new();
    let mut path = Vec::new();
    for cycles in [false, true] {
        for &start in &cells {
            if (edges[start].count_ones() == 2) != cycles {
                continue;
            }
            while remaining[start] != 0 {
                let mut cur = start;
                path.clear();
                path.push(cur);
                loop {
                    let d = remaining[cur].trailing_zeros() as usize;
                    remaining[cur] &= !(1 << d);
                    cur = cur.wrapping_add_signed(steps[d]);
                    remaining[cur] &= !(1 << ((d + 4) % 8));
                    path.push(cur);
                    if edges[cur].count_ones() != 2 || remaining[cur] == 0 {
                        break;
                    }
                }
                let last = path.len() - 1;
                let to_local =
                    |idx: usize| -> (usize, usize) { (idx % pitch - 1, idx / pitch - 1) };
                let (x0, y0) = to_local(path[0]);
                let (xl, yl) = to_local(path[last]);
                if heights[y0 * width + x0] < heights[yl * width + xl] {
                    path.reverse();
                }
                let mut points = Vec::with_capacity(path.len());
                for &idx in &path {
                    let (px, py) = to_local(idx);
                    points.push((px as u32, py as u32, heights[py * width + px]));
                }
                splines.push(RiverSpline {
                    width_cells: 1,
                    points,
                });
            }
        }
    }
    splines
}

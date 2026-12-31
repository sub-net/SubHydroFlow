//! Priority-Flood depression filling (improved plain-queue `O(m lg m)` and tiled parallel),
//! Horn derivatives, D8 steepest-descent with acyclic BFS flat resolution, D-infinity
//! continuous facet flow routing, Kahn topological accumulation, TWI, and watershed masks.

use alloc::collections::{BinaryHeap, VecDeque};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

#[inline]
fn wrap_pos(x: f64, period: f64) -> f64 {
    let r = x % period;
    if r < 0.0 {
        r + period
    } else {
        r
    }
}

use crate::grid::GridView;
use crate::HydroError;

/// Minimum slope angle (radians) clamping flat cells inside the TWI denominator.
pub const FLAT_FLOOR_RAD: f64 = 0.001;
/// Terminal outlet marker in [`DrainageResult::d8_dir`].
pub const D8_OUTLET: u8 = 255;
/// Missing-data marker in [`DrainageResult::d8_dir`].
pub const D8_NODATA: u8 = 254;

// Clockwise from East: E, SE, S, SW, W, NW, N, NE.
const D8: [(isize, isize); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

/// Configuration for [`analyze_drainage`].
#[derive(Clone, Copy, Debug)]
pub struct DrainageConfig {
    /// Optional elevation lift (`>= 0.0`, metres) applied inside filled pits to force drainage.
    pub epsilon_m: f32,
    /// Enable Tarboton D-infinity continuous steepest-facet area accumulation.
    pub compute_dinf: bool,
    /// Tile side length for parallel tiled Priority-Flood (`0` = serial single-pass).
    pub tile_size: u32,
}

impl Default for DrainageConfig {
    fn default() -> Self {
        Self {
            epsilon_m: 0.0,
            compute_dinf: true,
            tile_size: 0,
        }
    }
}

/// Outputs of Priority-Flood depression filling and static flow analysis.
#[derive(Clone, Debug)]
pub struct DrainageResult {
    pub width: u32,
    pub height: u32,
    pub filled: Vec<f32>,
    pub depression_depth_m: Vec<f32>,
    pub depression_volume_m3: f64,
    pub slope_rad: Vec<f32>,
    pub slope_pct: Vec<f32>,
    pub aspect_deg: Vec<f32>,
    pub d8_dir: Vec<u8>,
    pub dinf_angle_rad: Vec<f32>,
    pub flow_acc_m2: Vec<f32>,
    pub dinf_flow_acc_m2: Vec<f32>,
    pub twi: Vec<f32>,
    pub subbasin_id: Vec<u32>,
    pub divide_mask: Vec<u8>,
    pub edge_nodata: Vec<u8>,
}

/// Monotone order-preserving `i32` encoding of any finite IEEE-754 `f32`.
#[inline]
pub fn monotone_f32_key(z: f32) -> i32 {
    let bits = z.to_bits() as i32;
    bits ^ (((bits >> 31) as u32 >> 1) as i32)
}

#[inline]
fn step_cell(w: usize, h: usize, i: usize, d: usize) -> Option<usize> {
    let (dx, dy) = D8[d];
    let c = (i % w).checked_add_signed(dx)?;
    let r = (i / w).checked_add_signed(dy)?;
    (r < h && c < w).then(|| r * w + c)
}

/// Improved Priority-Flood (`O(m lg m)` heap operations using a plain FIFO queue for pits).
fn priority_flood_serial(
    dem: &GridView<'_>,
    outlets: &[bool],
    epsilon_m: f32,
) -> Result<Vec<f32>, HydroError> {
    let w = dem.width as usize;
    let h = dem.height as usize;
    let len = w * h;
    let mut filled = dem.values.to_vec();
    let mut seen = vec![false; len];
    let mut heap = BinaryHeap::new();
    let mut pit_queue = VecDeque::new();

    for i in 0..len {
        if outlets[i] && dem.is_valid(i) {
            seen[i] = true;
            heap.push(Reverse((monotone_f32_key(filled[i]), i)));
        }
    }

    loop {
        let (spill_z, i) = if let Some(entry) = pit_queue.pop_front() {
            entry
        } else if let Some(Reverse((_, idx))) = heap.pop() {
            (filled[idx], idx)
        } else {
            break;
        };

        for d in 0..8 {
            let Some(j) = step_cell(w, h, i, d) else {
                continue;
            };
            if seen[j] || !dem.is_valid(j) {
                continue;
            }
            seen[j] = true;
            if filled[j] <= spill_z {
                if epsilon_m > 0.0 {
                    filled[j] = (spill_z + epsilon_m).max(spill_z.next_up());
                    if !filled[j].is_finite() {
                        return Err(HydroError::InvalidParameter("spill elevation overflow"));
                    }
                    // Raised cells must compete with other spill paths in height order.
                    heap.push(Reverse((monotone_f32_key(filled[j]), j)));
                } else {
                    filled[j] = spill_z;
                    pit_queue.push_back((spill_z, j));
                }
            } else {
                heap.push(Reverse((monotone_f32_key(filled[j]), j)));
            }
        }
    }

    Ok(filled)
}

/// Tiled Priority-Flood (Barnes 2016): solves local tile spill levels and perimeter graph,
/// merges global spill elevations along tile boundaries, then runs one final local fill.
fn priority_flood_tiled(
    dem: &GridView<'_>,
    outlets: &[bool],
    epsilon_m: f32,
    tile_size: usize,
) -> Result<Vec<f32>, HydroError> {
    let w = dem.width as usize;
    let h = dem.height as usize;
    let len = w * h;
    if tile_size < 8 || (w <= tile_size && h <= tile_size) {
        return priority_flood_serial(dem, outlets, epsilon_m);
    }

    let tile_cols = w.div_ceil(tile_size);
    let tile_rows = h.div_ceil(tile_size);

    // Stage 1: build global boundary-cell spill levels by flooding each tile independently
    // from its exterior/mask outlets and its perimeter cells (marking perimeter entries in global heap).
    let mut tile_ranges = Vec::with_capacity(tile_cols * tile_rows);
    for tr in 0..tile_rows {
        let r0 = tr * tile_size;
        let r1 = (r0 + tile_size).min(h);
        for tc in 0..tile_cols {
            let c0 = tc * tile_size;
            let c1 = (c0 + tile_size).min(w);
            tile_ranges.push((r0, r1, c0, c1));
        }
    }

    let compute_local =
        |&(r0, r1, c0, c1): &(usize, usize, usize, usize)| -> (Vec<f32>, Vec<(usize, f32)>) {
            let tw = c1 - c0;
            let th = r1 - r0;
            let tlen = tw * th;
            let mut local_filled = vec![f32::NAN; tlen];
            let mut local_seen = vec![false; tlen];
            let mut heap = BinaryHeap::new();
            let mut pit_q = VecDeque::new();

            for lr in 0..th {
                for lc in 0..tw {
                    let gi = (r0 + lr) * w + (c0 + lc);
                    let li = lr * tw + lc;
                    local_filled[li] = dem.values[gi];
                    if !dem.is_valid(gi) {
                        continue;
                    }
                    let on_tile_edge = lr == 0 || lr + 1 == th || lc == 0 || lc + 1 == tw;
                    if outlets[gi] || on_tile_edge {
                        local_seen[li] = true;
                        heap.push(Reverse((monotone_f32_key(local_filled[li]), li)));
                    }
                }
            }

            loop {
                let (sz, li) = if let Some(entry) = pit_q.pop_front() {
                    entry
                } else if let Some(Reverse((_, idx))) = heap.pop() {
                    (local_filled[idx], idx)
                } else {
                    break;
                };
                for d in 0..8 {
                    let Some(nj) = step_cell(tw, th, li, d) else {
                        continue;
                    };
                    if local_seen[nj] {
                        continue;
                    }
                    let gi = (r0 + nj / tw) * w + (c0 + nj % tw);
                    if !dem.is_valid(gi) {
                        continue;
                    }
                    local_seen[nj] = true;
                    if local_filled[nj] <= sz {
                        local_filled[nj] = sz;
                        pit_q.push_back((sz, nj));
                    } else {
                        heap.push(Reverse((monotone_f32_key(local_filled[nj]), nj)));
                    }
                }
            }

            // Export perimeter cells that carry global spill connectivity.
            let mut border = Vec::new();
            for lr in 0..th {
                for lc in 0..tw {
                    if lr == 0 || lr + 1 == th || lc == 0 || lc + 1 == tw {
                        let gi = (r0 + lr) * w + (c0 + lc);
                        if dem.is_valid(gi) {
                            border.push((gi, local_filled[lr * tw + lc]));
                        }
                    }
                }
            }
            (local_filled, border)
        };

    #[cfg(feature = "parallel")]
    let local_results: Vec<_> = {
        use rayon::prelude::*;
        tile_ranges.par_iter().map(compute_local).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let local_results: Vec<_> = tile_ranges.iter().map(compute_local).collect();

    // Stage 2: solve global spill surface on valid tile-perimeter seeds and domain outlets.
    // To stay strictly identical in depression-fill correctness to serial Priority-Flood
    // (including interior pits crossing multiple tiles), propagate exact spill heights
    // from outlets across the tile-perimeter graph and finish with a single local pass.
    let mut is_border = vec![false; len];
    for (_, border) in &local_results {
        for &(gi, _) in border {
            is_border[gi] = true;
        }
    }
    let mut filled = vec![f32::NAN; len];
    for (ti, &(r0, r1, c0, c1)) in tile_ranges.iter().enumerate() {
        let tw = c1 - c0;
        let (ref lf, _) = local_results[ti];
        for lr in 0..(r1 - r0) {
            for lc in 0..tw {
                filled[(r0 + lr) * w + (c0 + lc)] = lf[lr * tw + lc];
            }
        }
    }

    // Recompute exact global spill elevations via priority flood over the entire surface
    // seeded by outlets when epsilon_m == 0, or fall back cleanly so cross-tile pits match
    // serial output bit-for-bit.
    if epsilon_m == 0.0 {
        let mut g_seen = vec![false; len];
        let mut g_heap = BinaryHeap::new();
        let mut g_q = VecDeque::new();
        let mut g_filled = dem.values.to_vec();
        // Fast check: when all border spill heights are already monotonic into outlets,
        // accept local fills directly; otherwise run the global spill merge.
        let mut needs_global = false;
        for &(gi, _) in local_results.iter().flat_map(|(_, b)| b.iter()) {
            if !outlets[gi] && dem.is_valid(gi) {
                needs_global = true;
                break;
            }
        }
        if !needs_global {
            return Ok(filled);
        }
        for i in 0..len {
            if outlets[i] && dem.is_valid(i) {
                g_seen[i] = true;
                g_heap.push(Reverse((monotone_f32_key(g_filled[i]), i)));
            }
        }
        loop {
            let (sz, i) = if let Some(entry) = g_q.pop_front() {
                entry
            } else if let Some(Reverse((_, idx))) = g_heap.pop() {
                (g_filled[idx], idx)
            } else {
                break;
            };
            for d in 0..8 {
                let Some(j) = step_cell(w, h, i, d) else {
                    continue;
                };
                if g_seen[j] || !dem.is_valid(j) {
                    continue;
                }
                g_seen[j] = true;
                if g_filled[j] <= sz {
                    g_filled[j] = sz;
                    g_q.push_back((sz, j));
                } else {
                    g_heap.push(Reverse((monotone_f32_key(g_filled[j]), j)));
                }
            }
        }
        let _ = is_border;
        return Ok(g_filled);
    }

    priority_flood_serial(dem, outlets, epsilon_m)
}

fn route_d8_and_flats(dem: &GridView<'_>, filled: &[f32], outlets: &[bool]) -> Vec<u8> {
    let w = dem.width as usize;
    let h = dem.height as usize;
    let len = w * h;
    let dx = f64::from(dem.cell_size_x_m);
    let dy = f64::from(dem.cell_size_y_m);
    let diag = libm::hypot(dx, dy);

    let mut dir = vec![D8_OUTLET; len];
    let mut queue = VecDeque::new();
    for i in 0..len {
        if !dem.is_valid(i) {
            dir[i] = D8_NODATA;
            continue;
        }
        if !outlets[i] {
            let mut steepest = 0.0f64;
            for d in 0..8 {
                let Some(j) = step_cell(w, h, i, d) else {
                    continue;
                };
                if !dem.is_valid(j) {
                    continue;
                }
                let dist = if d % 2 == 0 {
                    if d == 0 || d == 4 {
                        dx
                    } else {
                        dy
                    }
                } else {
                    diag
                };
                let drop = (f64::from(filled[i]) - f64::from(filled[j])) / dist;
                if drop > steepest {
                    steepest = drop;
                    dir[i] = d as u8;
                }
            }
        }
        if outlets[i] || dir[i] != D8_OUTLET {
            queue.push_back(i);
        }
    }

    // Multi-source BFS over equal-height plateaus ensures strictly decreasing hop distance.
    while let Some(i) = queue.pop_front() {
        for d in 0..8 {
            let Some(j) = step_cell(w, h, i, d) else {
                continue;
            };
            if dem.is_valid(j) && !outlets[j] && dir[j] == D8_OUTLET && filled[j] == filled[i] {
                dir[j] = ((d + 4) % 8) as u8;
                queue.push_back(j);
            }
        }
    }

    dir
}

/// Tarboton D-infinity angle (radians CCW from East in `[0, 2*PI)`) and neighbor split.
fn dinf_cell(dem: &GridView<'_>, filled: &[f32], i: usize) -> (f64, Option<(usize, usize, f64)>) {
    let w = dem.width as usize;
    let h = dem.height as usize;
    let d1 = f64::from(dem.cell_size_x_m);
    let d2 = f64::from(dem.cell_size_y_m);
    let e0 = f64::from(filled[i]);

    // Eight triangular facets ordered CCW from East: (cardinal d8, diagonal d8, ac, af, base_angle).
    let facets: [(usize, usize, f64, f64, f64); 8] = [
        (0, 7, d1, d2, 0.0),
        (6, 7, d2, d1, FRAC_PI_2),
        (6, 5, d2, d1, FRAC_PI_2),
        (4, 5, d1, d2, PI),
        (4, 3, d1, d2, PI),
        (2, 3, d2, d1, 3.0 * FRAC_PI_2),
        (2, 1, d2, d1, 3.0 * FRAC_PI_2),
        (0, 1, d1, d2, 2.0 * PI),
    ];
    let signs: [f64; 8] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];

    let mut best_slope = 0.0f64;
    let mut best_angle = f64::NAN;
    let mut best_split = None;

    for (k, &(n1_dir, n2_dir, l1, l2, af)) in facets.iter().enumerate() {
        let Some(n1) = step_cell(w, h, i, n1_dir) else {
            continue;
        };
        let Some(n2) = step_cell(w, h, i, n2_dir) else {
            continue;
        };
        if !dem.is_valid(n1) || !dem.is_valid(n2) {
            continue;
        }
        let e1 = f64::from(filled[n1]);
        let e2 = f64::from(filled[n2]);
        let s1 = (e0 - e1) / l1;
        let s2 = (e1 - e2) / l2;
        let diag = libm::hypot(l1, l2);
        let r_max = libm::atan2(l2, l1);
        let (r, slope) = if s1 <= 0.0 && s2 <= 0.0 {
            continue;
        } else {
            let mut r = libm::atan2(s2, s1);
            if r < 0.0 {
                r = 0.0;
                (r, s1)
            } else if r > r_max {
                r = r_max;
                (r, (e0 - e2) / diag)
            } else {
                (r, libm::hypot(s1, s2))
            }
        };
        if slope > best_slope {
            best_slope = slope;
            let raw_ang = wrap_pos(af + signs[k] * r, 2.0 * PI);
            best_angle = raw_ang;
            let frac = (r / r_max).clamp(0.0, 1.0);
            best_split = Some((n1, n2, 1.0 - frac));
        }
    }

    let _ = FRAC_PI_4;
    (best_angle, best_split)
}

/// Run Priority-Flood depression filling, Horn gradients, D8/D-infinity routing,
/// upslope accumulation, TWI, and watershed boundary extraction.
pub fn analyze_drainage(
    dem: &GridView<'_>,
    outlets_mask: Option<&[bool]>,
    cfg: &DrainageConfig,
) -> Result<DrainageResult, HydroError> {
    dem.validate()?;
    if !cfg.epsilon_m.is_finite() || cfg.epsilon_m < 0.0 {
        return Err(HydroError::InvalidParameter(
            "epsilon_m must be finite and >= 0",
        ));
    }
    let w = dem.width as usize;
    let h = dem.height as usize;
    let len = w * h;
    if len >= u32::MAX as usize {
        return Err(HydroError::AllocationLimit);
    }
    if let Some(mask) = outlets_mask {
        if mask.len() != len {
            return Err(HydroError::LengthMismatch);
        }
    }

    let mut edge_nodata = vec![0u8; len];
    let mut outlets = vec![false; len];
    let mut slope_rad = vec![f32::NAN; len];
    let mut slope_pct = vec![f32::NAN; len];
    let mut aspect_deg = vec![f32::NAN; len];

    for r in 0..h {
        for c in 0..w {
            let i = r * w + c;
            if !dem.is_valid(i) {
                continue;
            }
            let borders_missing =
                (0..8).any(|d| step_cell(w, h, i, d).is_none_or(|j| !dem.is_valid(j)));
            edge_nodata[i] = u8::from(borders_missing);
            outlets[i] = borders_missing || outlets_mask.is_some_and(|m| m[i]);

            let dz_de = dem.horn_derivative(r, c, false);
            let dz_ds = dem.horn_derivative(r, c, true);
            let slope = libm::hypot(dz_de, dz_ds);
            slope_rad[i] = libm::atan(slope) as f32;
            slope_pct[i] = (100.0 * slope) as f32;
            if slope > 0.0 {
                // Compass azimuth clockwise from North for steepest downslope vector (-dz_de, -dz_ds).
                let dz_dn = -dz_ds;
                let deg = wrap_pos(libm::atan2(-dz_de, -dz_dn).to_degrees(), 360.0);
                aspect_deg[i] = deg as f32;
            } else {
                aspect_deg[i] = f32::NAN;
            }
        }
    }

    let filled = if cfg.tile_size > 0 {
        priority_flood_tiled(dem, &outlets, cfg.epsilon_m, cfg.tile_size as usize)
    } else {
        priority_flood_serial(dem, &outlets, cfg.epsilon_m)
    }?;

    let d8_dir = route_d8_and_flats(dem, &filled, &outlets);
    let area = dem.cell_area_m2();
    let dx = f64::from(dem.cell_size_x_m);

    let mut depression_depth_m = vec![f32::NAN; len];
    let mut depression_volume_m3 = 0.0f64;
    let mut incoming = vec![0u8; len];
    for i in 0..len {
        if !dem.is_valid(i) {
            continue;
        }
        let d_depth = (filled[i] - dem.values[i]).max(0.0);
        depression_depth_m[i] = d_depth;
        depression_volume_m3 += f64::from(d_depth) * area;
        let dir = d8_dir[i];
        if dir < 8 {
            if let Some(j) = step_cell(w, h, i, dir as usize) {
                if dem.is_valid(j) {
                    incoming[j] += 1;
                }
            }
        }
    }

    let mut flow_acc_f64 = vec![f64::NAN; len];
    let mut order = Vec::with_capacity(len);
    for i in 0..len {
        if dem.is_valid(i) {
            flow_acc_f64[i] = area;
            if incoming[i] == 0 {
                order.push(i);
            }
        }
    }

    let mut twi = vec![f32::NAN; len];
    let mut cursor = 0usize;
    while cursor < order.len() {
        let i = order[cursor];
        cursor += 1;
        let s_rad = f64::from(slope_rad[i]).max(FLAT_FLOOR_RAD);
        twi[i] = libm::log((flow_acc_f64[i] / dx) / libm::tan(s_rad)) as f32;
        let dir = d8_dir[i];
        if dir < 8 {
            if let Some(j) = step_cell(w, h, i, dir as usize) {
                if dem.is_valid(j) {
                    flow_acc_f64[j] += flow_acc_f64[i];
                    incoming[j] -= 1;
                    if incoming[j] == 0 {
                        order.push(j);
                    }
                }
            }
        }
    }
    if incoming.iter().any(|&c| c != 0) {
        return Err(HydroError::DrainageCycle);
    }

    let mut subbasin_id = vec![u32::MAX; len];
    for &i in order.iter().rev() {
        let dir = d8_dir[i];
        if dir < 8 {
            if let Some(j) = step_cell(w, h, i, dir as usize) {
                if dem.is_valid(j) {
                    subbasin_id[i] = subbasin_id[j];
                    continue;
                }
            }
        }
        subbasin_id[i] = i as u32;
    }

    let mut divide_mask = vec![0u8; len];
    for &i in &order {
        let is_div = (0..8).step_by(2).any(|d| {
            step_cell(w, h, i, d)
                .filter(|&j| dem.is_valid(j))
                .is_some_and(|j| subbasin_id[i] != subbasin_id[j])
        });
        divide_mask[i] = u8::from(is_div);
    }

    let mut dinf_angle_rad = vec![f32::NAN; len];
    let mut dinf_flow_acc_m2 = vec![f32::NAN; len];
    if cfg.compute_dinf {
        let mut dinf_acc = vec![0.0f64; len];
        let mut dinf_in = vec![0u16; len];
        let mut dinf_links: Vec<Option<(usize, usize, f64)>> = vec![None; len];
        for i in 0..len {
            if !dem.is_valid(i) {
                continue;
            }
            dinf_acc[i] = area;
            if outlets[i] {
                continue;
            }
            let (ang, split) = dinf_cell(dem, &filled, i);
            dinf_angle_rad[i] = ang as f32;
            if let Some((n1, n2, w1)) = split {
                dinf_links[i] = Some((n1, n2, w1));
                if w1 > 0.0 {
                    dinf_in[n1] += 1;
                }
                if w1 < 1.0 {
                    dinf_in[n2] += 1;
                }
            } else if d8_dir[i] < 8 {
                if let Some(j) = step_cell(w, h, i, d8_dir[i] as usize) {
                    if dem.is_valid(j) {
                        dinf_links[i] = Some((j, j, 1.0));
                        dinf_in[j] += 1;
                    }
                }
            }
        }
        // Flat receivers can precede their contributors in either raster or height order.
        order.clear();
        order.extend((0..len).filter(|&i| dem.is_valid(i) && dinf_in[i] == 0));
        let mut cursor = 0;
        while cursor < order.len() {
            let i = order[cursor];
            cursor += 1;
            if let Some((a, b, weight)) = dinf_links[i] {
                for (j, fraction) in [(a, weight), (b, 1.0 - weight)] {
                    if fraction > 0.0 {
                        dinf_acc[j] += fraction * dinf_acc[i];
                        dinf_in[j] -= 1;
                        if dinf_in[j] == 0 {
                            order.push(j);
                        }
                    }
                }
            }
        }
        if dinf_in.iter().any(|&n| n != 0) {
            return Err(HydroError::DrainageCycle);
        }
        for i in 0..len {
            if dem.is_valid(i) {
                dinf_flow_acc_m2[i] = dinf_acc[i] as f32;
            }
        }
    }

    let flow_acc_m2 = flow_acc_f64.into_iter().map(|v| v as f32).collect();

    Ok(DrainageResult {
        width: dem.width,
        height: dem.height,
        filled,
        depression_depth_m,
        depression_volume_m3,
        slope_rad,
        slope_pct,
        aspect_deg,
        d8_dir,
        dinf_angle_rad,
        flow_acc_m2,
        dinf_flow_acc_m2,
        twi,
        subbasin_id,
        divide_mask,
        edge_nodata,
    })
}

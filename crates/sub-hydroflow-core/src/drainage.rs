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

// A non-outlet always has a complete, valid 3x3 neighbourhood.
#[inline]
fn interior_neighbors(i: usize, w: usize) -> [usize; 8] {
    [
        i + 1,
        i + w + 1,
        i + w,
        i + w - 1,
        i - 1,
        i - w - 1,
        i - w,
        i - w + 1,
    ]
}

#[inline]
fn borders_missing(dem: &GridView<'_>, i: usize) -> bool {
    let w = dem.width as usize;
    i < w
        || i >= dem.values.len() - w
        || i.is_multiple_of(w)
        || i % w == w - 1
        || interior_neighbors(i, w).iter().any(|&j| !dem.is_valid(j))
}

// Microclimate only needs the fill, without flow routing or terrain derivatives.
pub(crate) fn depression_depth(dem: &GridView<'_>) -> Result<Vec<f32>, HydroError> {
    let outlets: Vec<_> = (0..dem.values.len())
        .map(|i| dem.is_valid(i) && borders_missing(dem, i))
        .collect();
    let mut filled = priority_flood_serial(dem, &outlets, 0.0)?;
    for (i, z) in filled.iter_mut().enumerate() {
        *z = if dem.is_valid(i) {
            (*z - dem.values[i]).max(0.0)
        } else {
            f32::NAN
        };
    }
    Ok(filled)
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
            if monotone_f32_key(filled[j]) <= monotone_f32_key(spill_z) {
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

// Contract each local catchment to its perimeter seed. All physical outlets
// share node zero. Edges carry the lowest saddle between adjacent catchments.
struct Tile {
    fill: Vec<f32>,
    label: Vec<u32>,
    nodes: u32,
    edges: Vec<(u32, u32, i32)>,
}

fn priority_flood_tiled(
    dem: &GridView<'_>,
    outlets: &[bool],
    epsilon: f32,
    side: usize,
) -> Result<Vec<f32>, HydroError> {
    let (w, h) = (dem.width as usize, dem.height as usize);
    // Epsilon adds a path-dependent rise per cell, not a minimax saddle.
    if epsilon != 0.0 || side < 8 || (w <= side && h <= side) {
        return priority_flood_serial(dem, outlets, epsilon);
    }
    let cols = w.div_ceil(side);
    let count = cols * h.div_ceil(side);
    let bounds = |id: usize| {
        let (x, y) = (id % cols * side, id / cols * side);
        (x, y, side.min(w - x), side.min(h - y))
    };
    let local = |id: usize| {
        let (x, y, tw, th) = bounds(id);
        let global = |i: usize| (y + i / tw) * w + x + i % tw;
        let mut fill = Vec::with_capacity(tw * th);
        let mut label = vec![u32::MAX; tw * th];
        let mut nodes = 0;
        let mut heap = BinaryHeap::new();
        let mut queue = VecDeque::new();
        let mut edges = Vec::new();
        for (i, node) in label.iter_mut().enumerate() {
            let j = global(i);
            let z = dem.values[j];
            fill.push(z);
            if !dem.is_valid(j) {
                continue;
            }
            if outlets[j] {
                *node = 0;
            } else if i < tw || i >= tw * (th - 1) || i % tw == 0 || i % tw == tw - 1 {
                nodes += 1;
                *node = nodes;
            } else {
                continue;
            }
            heap.push(Reverse((monotone_f32_key(z), i)));
        }
        while let Some(i) = queue
            .pop_front()
            .or_else(|| heap.pop().map(|Reverse((_, i))| i))
        {
            let level = monotone_f32_key(fill[i]);
            for d in 0..8 {
                let Some(j) = step_cell(tw, th, i, d) else {
                    continue;
                };
                if label[j] != u32::MAX {
                    // The first endpoint visited labels an unclaimed neighbour
                    // itself, so different labels are visible from both ends.
                    if i < j && label[i] != label[j] {
                        edges.push((
                            label[i].min(label[j]),
                            label[i].max(label[j]),
                            level.max(monotone_f32_key(fill[j])),
                        ));
                    }
                    continue;
                }
                if !dem.is_valid(global(j)) {
                    continue;
                }
                label[j] = label[i];
                let key = monotone_f32_key(fill[j]);
                if key <= level {
                    fill[j] = fill[i];
                    queue.push_back(j);
                } else {
                    heap.push(Reverse((key, j)));
                }
            }
        }
        // Keep only the lowest saddle for each pair of catchments.
        edges.sort_unstable();
        edges.dedup_by_key(|e| (e.0, e.1));
        Tile {
            fill,
            label,
            nodes,
            edges,
        }
    };
    #[cfg(feature = "parallel")]
    let tiles: Vec<_> = {
        use rayon::prelude::*;
        (0..count).into_par_iter().map(local).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let tiles: Vec<_> = (0..count).map(local).collect();

    let mut filled = dem.values.to_vec();
    let mut labels = vec![u32::MAX; w * h];
    let mut graph =
        vec![Vec::<(u32, i32)>::new(); 1 + tiles.iter().map(|t| t.nodes as usize).sum::<usize>()];
    let mut base = 0;
    let mut connect = |a: u32, b: u32, k: i32| {
        if a != b && a != u32::MAX && b != u32::MAX {
            graph[a as usize].push((b, k));
            graph[b as usize].push((a, k));
        }
    };
    for (id, t) in tiles.into_iter().enumerate() {
        let (x, y, tw, _) = bounds(id);
        let remap = |a| if a == 0 || a == u32::MAX { a } else { base + a };
        for (r, (nodes, heights)) in t
            .label
            .chunks_exact(tw)
            .zip(t.fill.chunks_exact(tw))
            .enumerate()
        {
            let j = (y + r) * w + x;
            filled[j..j + tw].copy_from_slice(heights);
            for (dst, &node) in labels[j..j + tw].iter_mut().zip(nodes) {
                *dst = remap(node);
            }
        }
        for (a, b, k) in t.edges {
            connect(remap(a), remap(b), k);
        }
        base += t.nodes;
    }
    // Include both diagonals across every seam, including four-tile corners.
    let mut seam = |i, j| {
        connect(
            labels[i],
            labels[j],
            monotone_f32_key(filled[i]).max(monotone_f32_key(filled[j])),
        )
    };
    for x in (side..w).step_by(side) {
        for y in 0..h {
            for r in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                seam(y * w + x - 1, r * w + x);
            }
        }
    }
    for y in (side..h).step_by(side) {
        for x in 0..w {
            for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                seam((y - 1) * w + x, y * w + col);
            }
        }
    }
    let mut spill = vec![i32::MAX; graph.len()];
    let mut heap = BinaryHeap::new();
    spill[0] = i32::MIN;
    heap.push(Reverse((i32::MIN, 0usize)));
    while let Some(Reverse((k, i))) = heap.pop() {
        if k != spill[i] {
            continue;
        }
        for &(j, saddle) in &graph[i] {
            let j = j as usize;
            let candidate = k.max(saddle);
            if candidate < spill[j] {
                spill[j] = candidate;
                heap.push(Reverse((candidate, j)));
            }
        }
    }
    for (z, node) in filled.iter_mut().zip(labels) {
        if node == u32::MAX {
            continue;
        }
        let key = spill[node as usize];
        if key > monotone_f32_key(*z) {
            // The monotone sign-bit transform is its own inverse.
            *z = f32::from_bits((key ^ (((key >> 31) as u32 >> 1) as i32)) as u32);
        }
    }
    Ok(filled)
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
            for (d, j) in interior_neighbors(i, w).into_iter().enumerate() {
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
        // Only cells touching an equal-height neighbour can seed a flat.
        if outlets[i]
            || (dir[i] != D8_OUTLET
                && interior_neighbors(i, w)
                    .iter()
                    .any(|&j| filled[i] == filled[j]))
        {
            queue.push_back(i);
        }
    }

    // Multi-source BFS over equal-height plateaus ensures strictly decreasing hop distance.
    while let Some(i) = queue.pop_front() {
        for d in 0..8 {
            let Some(j) = step_cell(w, h, i, d) else {
                continue;
            };
            if dir[j] == D8_OUTLET && !outlets[j] && filled[j] == filled[i] {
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
    let neighbors = interior_neighbors(i, w);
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

    let diag = libm::hypot(d1, d2);
    let mut best_slope = 0.0f64;
    let mut best_angle = f64::NAN;
    let mut best_split = None;

    for (k, &(n1_dir, n2_dir, l1, l2, af)) in facets.iter().enumerate() {
        let n1 = neighbors[n1_dir];
        let n2 = neighbors[n2_dir];
        let e1 = f64::from(filled[n1]);
        let e2 = f64::from(filled[n2]);
        if e1 >= e0 && e2 >= e0 {
            continue;
        }
        let s1 = (e0 - e1) / l1;
        let s2 = (e1 - e2) / l2;

        let r_max = if l1 == l2 {
            FRAC_PI_4
        } else {
            libm::atan2(l2, l1)
        };
        let (r, slope) = if s2 <= 0.0 {
            if s1 <= 0.0 {
                continue;
            }
            (0.0, s1)
        } else if s1 <= 0.0 || s2 * l1 > s1 * l2 {
            (r_max, (e0 - e2) / diag)
        } else {
            (libm::atan2(s2, s1), libm::hypot(s1, s2))
        };
        if slope > best_slope {
            best_slope = slope;
            let raw_ang = wrap_pos(af + signs[k] * r, 2.0 * PI);
            best_angle = raw_ang;
            let frac = (r / r_max).clamp(0.0, 1.0);
            best_split = Some((n1, n2, 1.0 - frac));
        }
    }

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

    let terrain = |i: usize,
                   edge: &mut u8,
                   outlet: &mut bool,
                   rad: &mut f32,
                   pct: &mut f32,
                   aspect: &mut f32| {
        if !dem.is_valid(i) {
            return;
        }
        let missing = borders_missing(dem, i);
        *edge = u8::from(missing);
        *outlet = missing || outlets_mask.is_some_and(|m| m[i]);
        let dz_de = dem.horn_derivative(i / w, i % w, false);
        let dz_ds = dem.horn_derivative(i / w, i % w, true);
        let slope = libm::hypot(dz_de, dz_ds);
        *rad = libm::atan(slope) as f32;
        *pct = (100.0 * slope) as f32;
        if slope > 0.0 {
            // Compass azimuth clockwise from North.
            *aspect = wrap_pos(libm::atan2(-dz_de, dz_ds).to_degrees(), 360.0) as f32;
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (
            &mut edge_nodata,
            &mut outlets,
            &mut slope_rad,
            &mut slope_pct,
            &mut aspect_deg,
        )
            .into_par_iter()
            .enumerate()
            .with_min_len(4096)
            .for_each(|(i, (e, o, r, p, a))| terrain(i, e, o, r, p, a));
    }
    #[cfg(not(feature = "parallel"))]
    for i in 0..len {
        terrain(
            i,
            &mut edge_nodata[i],
            &mut outlets[i],
            &mut slope_rad[i],
            &mut slope_pct[i],
            &mut aspect_deg[i],
        );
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
            incoming[interior_neighbors(i, w)[dir as usize]] += 1;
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
        let dir = d8_dir[i];
        if dir < 8 {
            let j = interior_neighbors(i, w)[dir as usize];
            flow_acc_f64[j] += flow_acc_f64[i];
            incoming[j] -= 1;
            if incoming[j] == 0 {
                order.push(j);
            }
        }
    }
    if incoming.iter().any(|&c| c != 0) {
        return Err(HydroError::DrainageCycle);
    }

    let mut subbasin_id = vec![u32::MAX; len];
    for &i in order.iter().rev() {
        let dir = d8_dir[i];
        subbasin_id[i] = if dir < 8 {
            subbasin_id[interior_neighbors(i, w)[dir as usize]]
        } else {
            i as u32
        };
    }

    let mut divide_mask = vec![0u8; len];
    let finish = |i: usize, divide: &mut u8, wetness: &mut f32| {
        if !dem.is_valid(i) {
            return;
        }
        let s_rad = f64::from(slope_rad[i]).max(FLAT_FLOOR_RAD);
        *wetness = libm::log((flow_acc_f64[i] / dx) / libm::tan(s_rad)) as f32;
        *divide = u8::from((0..8).step_by(2).any(|d| {
            step_cell(w, h, i, d)
                .filter(|&j| dem.is_valid(j))
                .is_some_and(|j| subbasin_id[i] != subbasin_id[j])
        }));
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (&mut divide_mask, &mut twi)
            .into_par_iter()
            .enumerate()
            .with_min_len(4096)
            .for_each(|(i, (d, t))| finish(i, d, t));
    }
    #[cfg(not(feature = "parallel"))]
    for i in 0..len {
        finish(i, &mut divide_mask[i], &mut twi[i]);
    }

    let mut dinf_angle_rad = vec![f32::NAN; len];
    let mut dinf_flow_acc_m2 = vec![f32::NAN; len];
    if cfg.compute_dinf {
        // The solver cap fits in u32. Use a sentinel for sinks and store the
        // full f64 split, keeping each link at 16 bytes.
        let mut dinf_links = vec![(u32::MAX, u32::MAX, 0.0f64); len];
        let route = |i: usize, angle: &mut f32, link: &mut (u32, u32, f64)| {
            let dir = d8_dir[i];
            if dir >= 8 {
                return;
            }
            let j = interior_neighbors(i, w)[dir as usize];
            // Equal-height D8 receivers were assigned by the flat BFS, so
            // there is no descending facet to evaluate.
            if filled[j] < filled[i] {
                let (ang, split) = dinf_cell(dem, &filled, i);
                *angle = ang as f32;
                if let Some((a, b, weight)) = split {
                    *link = (a as u32, b as u32, weight);
                    return;
                }
            }
            *link = (j as u32, j as u32, 1.0);
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            (&mut dinf_angle_rad, &mut dinf_links)
                .into_par_iter()
                .enumerate()
                .with_min_len(4096)
                .for_each(|(i, (angle, link))| route(i, angle, link));
        }
        #[cfg(not(feature = "parallel"))]
        for i in 0..len {
            route(i, &mut dinf_angle_rad[i], &mut dinf_links[i]);
        }

        let mut dinf_acc = vec![area; len];
        // At most eight neighbouring cells can contribute.
        let mut dinf_in = incoming;
        for &(a, b, weight) in &dinf_links {
            if a == u32::MAX {
                continue;
            }
            if weight > 0.0 {
                dinf_in[a as usize] += 1;
            }
            if weight < 1.0 {
                dinf_in[b as usize] += 1;
            }
        }
        // Flat receivers can precede their contributors in either raster or height order.
        order.clear();
        order.extend((0..len).filter(|&i| dem.is_valid(i) && dinf_in[i] == 0));
        let mut cursor = 0;
        while cursor < order.len() {
            let i = order[cursor];
            cursor += 1;
            let (a, b, weight) = dinf_links[i];
            if a != u32::MAX {
                for (j, fraction) in [(a as usize, weight), (b as usize, 1.0 - weight)] {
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

//! Streaming MUSCL-Hancock predictor, signed HLL face fluxes and donor limiter.
use super::{lanes::Lane, *};

const TILE: usize = 128;
// Three halo cells per side: slope, face and the neighbouring donor's
// other face. Round up for a final full vector even on the last short tile.
const PAD: usize = TILE + 16;
type Row = [f64; PAD];

#[derive(Clone, Copy)]
struct Face<T> {
    h: T,
    normal: T,
    tangent: T,
    z: T,
}

impl Face<Row> {
    #[inline(always)]
    fn load<L: Lane>(&self, i: usize) -> Face<L> {
        Face {
            h: L::load(&self.h, i),
            normal: L::load(&self.normal, i),
            tangent: L::load(&self.tangent, i),
            z: L::load(&self.z, i),
        }
    }
    #[inline(always)]
    fn store<L: Lane>(&mut self, i: usize, f: Face<L>) {
        f.h.store(&mut self.h, i);
        f.normal.store(&mut self.normal, i);
        f.tangent.store(&mut self.tangent, i);
        f.z.store(&mut self.z, i);
    }
}

struct Cells {
    h: Row,
    z: Row,
    u: Row,
    v: Row,
    area: Row,
}

impl Cells {
    fn load(&mut self, step: &Step<'_>, r: usize, x: usize, n: usize) {
        self.h.fill(-1.);
        if r >= step.height {
            return;
        }
        let start = x.saturating_sub(3);
        let end = (x + n + 3).min(step.width);
        let a = r * step.width + start;
        let b = r * step.width + end;
        let dst = 3 + start - x;
        for (row, data) in [
            (&mut self.h, &step.old.h[..]),
            (&mut self.u, &step.old.u),
            (&mut self.v, &step.old.v),
            (&mut self.z, step.z),
            (&mut self.area, step.area),
        ] {
            row[dst..dst + b - a].copy_from_slice(&data[a..b]);
        }
    }
}

#[derive(Clone, Copy)]
struct Flux<T> {
    mass: T,
    normal: T,
    tangent: T,
    left: T,
    right: T,
}
impl Flux<Row> {
    #[inline(always)]
    fn load<L: Lane>(&self, i: usize) -> Flux<L> {
        Flux {
            mass: L::load(&self.mass, i),
            normal: L::load(&self.normal, i),
            tangent: L::load(&self.tangent, i),
            left: L::load(&self.left, i),
            right: L::load(&self.right, i),
        }
    }
    #[inline(always)]
    fn store<L: Lane>(&mut self, i: usize, f: Flux<L>) {
        f.mass.store(&mut self.mass, i);
        f.normal.store(&mut self.normal, i);
        f.tangent.store(&mut self.tangent, i);
        f.left.store(&mut self.left, i);
        f.right.store(&mut self.right, i);
    }
}

struct Residual {
    west: Flux<Row>,
    north: Flux<Row>,
    sx: Row,
    sy: Row,
    factor: Row,
}

const ZERO_FACE: Face<Row> = Face {
    h: [-1.; PAD],
    normal: [0.; PAD],
    tangent: [0.; PAD],
    z: [0.; PAD],
};
const ZERO_FLUX: Flux<Row> = Flux {
    mass: [0.; PAD],
    normal: [0.; PAD],
    tangent: [0.; PAD],
    left: [0.; PAD],
    right: [0.; PAD],
};
const EMPTY: Residual = Residual {
    west: ZERO_FLUX,
    north: ZERO_FLUX,
    sx: [0.; PAD],
    sy: [0.; PAD],
    factor: [1.; PAD],
};
const OUTSIDE: Cells = Cells {
    h: [-1.; PAD],
    z: [0.; PAD],
    u: [0.; PAD],
    v: [0.; PAD],
    area: [0.; PAD],
};

#[inline(always)]
fn slope<L: Lane>(a: L, b: L, c: L, wet: L) -> L {
    let zero = L::splat(0.);
    let l = b - a;
    let r = c - b;
    L::splat(H_DRY).lt(wet, zero.max(l.min(r)) + zero.min(l.max(r)), zero)
}

#[inline(always)]
fn predict<L: Lane>(
    rows: [&Cells; 3],
    i: usize,
    dx: L,
    dy: L,
    dt: L,
    out: &mut Residual,
) -> [Face<L>; 4] {
    let [north, mid, south] = rows;
    let k = L::splat;
    let zero = k(0.);
    let half = k(0.5);
    // Keep closure arithmetic inside the caller's target-feature context.
    let at = {
        #[inline(always)]
        |row: &Cells, j: usize| {
            let h = L::load(&row.h, j);
            let z = L::load(&row.z, j);
            [h, h + z, z, L::load(&row.u, j), L::load(&row.v, j)]
        }
    };
    let [h, eta, z, u, v] = at(mid, i);
    let axis = {
        #[inline(always)]
        |a: [L; 5], b: [L; 5]| {
            let wet = h.min(a[0]).min(b[0]);
            let de = slope(a[1], eta, b[1], wet);
            let dz = slope(a[2], z, b[2], wet);
            let du = slope(a[3], u, b[3], wet);
            let dv = slope(a[4], v, b[4], wet);
            let limit = h * k(1.99);
            let dz = zero.lt(
                de.abs().max(u.abs()).max(v.abs()),
                h.lt(half * (de - dz).abs(), de, dz),
                dz.min(limit).max(zero - limit),
            );
            let side = {
                #[inline(always)]
                |s: L| {
                    let bed = z + s * dz;
                    Face {
                        h: (eta + s * de - bed).max(zero),
                        normal: u + s * du,
                        tangent: v + s * dv,
                        z: bed,
                    }
                }
            };
            (side(k(-0.5)), side(half), de, du, dv)
        }
    };
    let (mut w, mut e, dex, dux, dvx) = axis(at(mid, i - 1), at(mid, i + 1));
    let (mut n, mut s, dey, duy, dvy) = axis(at(north, i), at(south, i));
    let t = k(-0.5) * dt;
    let dh =
        t * ((e.h * e.normal - w.h * w.normal) / dx + (s.h * s.tangent - n.h * n.tangent) / dy);
    let du = t * (u * dux / dx + v * duy / dy + k(GRAVITY) * dex / dx);
    let dv = t * (u * dvx / dx + v * dvy / dy + k(GRAVITY) * dey / dy);
    let lowest = w.h.min(e.h).min(n.h).min(s.h);
    let positive = |d: L| k(H_DRY).lt(h, (lowest + dh).lt(zero, zero, d), zero);
    let (dh, du, dv) = (positive(dh), positive(du), positive(dv));
    for f in [&mut w, &mut e, &mut n, &mut s] {
        f.h = h.lt(zero, k(-1.), f.h + dh);
        f.normal = (f.normal + du).speed();
        f.tangent = (f.tangent + dv).speed();
    }
    for f in [&mut n, &mut s] {
        core::mem::swap(&mut f.normal, &mut f.tangent);
    }
    // Combined pressure gradient and bed source cancel exactly at constant eta.
    (k(-0.5 * GRAVITY) * (e.h + w.h) * dex * dy * dt).store(&mut out.sx, i);
    (k(-0.5 * GRAVITY) * (s.h + n.h) * dey * dx * dt).store(&mut out.sy, i);
    [w, e, n, s]
}

// Negative depth denotes a missing neighbour, including holes inside the DEM.
#[inline(always)]
fn interface<L: Lane>(mut a: Face<L>, mut b: Face<L>, scale: L, closed: bool) -> Flux<L> {
    let k = L::splat;
    let zero = k(0.);
    let exterior = a.h.min(b.h);
    let inside = a.h.max(b.h);
    let ghost = {
        #[inline(always)]
        |f: Face<L>, other: Face<L>, outward: L| {
            let choose = |x, y| f.h.lt(zero, y, x);
            let u = if closed {
                choose(f.normal, zero - other.normal)
            } else {
                exterior.lt(zero, outward, f.normal)
            };
            Face {
                h: choose(f.h, other.h),
                z: choose(f.z, other.z),
                normal: u,
                tangent: choose(f.tangent, other.tangent),
            }
        }
    };
    (a, b) = (
        ghost(a, b, a.h.lt(zero, b.normal.min(zero), a.normal.max(zero))),
        ghost(b, a, a.h.lt(zero, b.normal.min(zero), a.normal.max(zero))),
    );
    let z = a.z.max(b.z);
    let l = (a.h + a.z - z).max(zero);
    let r = (b.h + b.z - z).max(zero);
    let pl = k(0.5 * GRAVITY) * l * l;
    let pr = k(0.5 * GRAVITY) * r * r;
    let cl = (k(GRAVITY) * l).sqrt();
    let cr = (k(GRAVITY) * r).sqrt();
    let (ul, ur) = (a.normal, b.normal);
    let dry = k(H_DRY);
    let sl = dry.lt(
        l,
        dry.lt(r, (ul - cl).min(ur - cr), ul - cl),
        ur - (cr + cr),
    );
    let sr = dry.lt(
        l,
        dry.lt(r, (ul + cl).max(ur + cr), ul + (cl + cl)),
        ur + cr,
    );
    let inv = k(1.) / zero.lt(sr - sl, sr - sl, k(1.));
    let solve = {
        #[inline(always)]
        |x, y, fx, fy| {
            let f = (sr * fx - sl * fy + sl * sr * (y - x)) * inv;
            dry.lt(l.max(r), sl.lt(zero, zero.lt(sr, f, fy), fx), zero)
        }
    };
    let ql = l * ul;
    let qr = r * ur;
    let mass = solve(l, r, ql, qr);
    let normal = solve(ql, qr, ql * ul + pl, qr * ur + pr);
    let tangent = solve(l * a.tangent, r * b.tangent, ql * a.tangent, qr * b.tangent);
    // A common free surface with no normal flow has exactly zero residual.
    // Mask that cancellation lane by lane to avoid a rounded pressure impulse.
    let jump = ul
        .abs()
        .max(ur.abs())
        .max((a.tangent - b.tangent).abs())
        .max(((a.h + a.z) - (b.h + b.z)).abs());
    let scale = exterior.lt(zero, dry.lt(inside, scale, zero), scale);
    let scale = zero.lt(jump, scale, zero);
    let volume = if closed {
        exterior.lt(zero, zero, mass * scale)
    } else {
        mass * scale
    };
    // Zero-volume faces have no donor. Fold the pressure into their normal
    // residual before scaling, preserving the original arithmetic order.
    let moving = |yes, no| zero.lt(volume.abs(), yes, no);
    Flux {
        mass: volume,
        normal: moving(normal * scale, zero),
        tangent: tangent * scale,
        left: moving(pl * scale, zero - (normal - pl) * scale),
        right: moving(pr * scale, zero - (normal - pr) * scale),
    }
}

#[inline(always)]
fn factor<L: Lane>(r: &Residual, south: &Residual, c: &Cells, i: usize) -> L {
    let zero = L::splat(0.);
    let w = L::load(&r.west.mass, i);
    let n = L::load(&r.north.mass, i);
    let e = L::load(&r.west.mass, i + 1);
    let s = L::load(&south.north.mass, i);
    let outgoing = (zero - w).max(zero) + (zero - n).max(zero) + e.max(zero) + s.max(zero);
    let h = L::load(&c.h, i);
    let available = h * L::load(&c.area, i);
    let one = L::splat(1.);
    let ratio = available / zero.lt(outgoing, outgoing, one);
    h.lt(zero, L::splat(-1.), available.lt(outgoing, ratio, one))
}

#[inline(always)]
fn correct<L: Lane>(
    above: &Residual,
    r: &Residual,
    below: &Residual,
    i: usize,
    closed: bool,
) -> [L; 4] {
    let zero = L::splat(0.);
    let center = L::load(&r.factor, i);
    let mut loss = zero;
    let mut limit = {
        #[inline(always)]
        |f: Flux<L>, other: L, sign: L| {
            let outward = sign * f.mass;
            let donor = zero.lt(outward, center, other);
            let k = zero.lt(f.mass.abs(), donor, zero);
            if !closed {
                loss = loss + other.lt(zero, outward * center, zero);
            }
            (f.mass * k, f.normal * k, f.tangent * k)
        }
    };
    let w = r.west.load::<L>(i);
    let n = r.north.load::<L>(i);
    let e = r.west.load::<L>(i + 1);
    let s = below.north.load::<L>(i);
    let (wh, wx, wy) = limit(w, L::load(&r.factor, i - 1), L::splat(-1.));
    let (nh, ny, nx) = limit(n, L::load(&above.factor, i), L::splat(-1.));
    let (eh, ex, ey) = limit(e, L::load(&r.factor, i + 1), L::splat(1.));
    let (sh, sy, sx) = limit(s, L::load(&below.factor, i), L::splat(1.));
    // Pressure is cell-local. Only advected momentum and water share the
    // donor's factor. Accumulate in raster face order (west, north, east, south).
    let shear = |f: Flux<L>| zero.lt(f.mass.abs(), zero, f.tangent);
    let dx = L::load(&r.sx, i) - w.right + shear(n) + e.left - shear(s);
    let dy = L::load(&r.sy, i) + shear(w) - n.right - shear(e) + s.left;
    [
        wh + nh - eh - sh,
        dx + wx + nx - ex - sx,
        dy + wy + ny - ey - sy,
        loss,
    ]
}

pub(super) struct Water {
    pub h: Vec<f64>,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
}

pub(super) struct Step<'a> {
    pub width: usize,
    pub height: usize,
    pub cfg: &'a SweConfig,
    pub dx: &'a [f64],
    pub dy: &'a [f64],
    pub area: &'a [f64],
    pub z: &'a [f64],
    pub old: &'a Water,
    pub first: usize,
    pub next_h: &'a mut [f64],
    pub next_u: &'a mut [f64],
    pub next_v: &'a mut [f64],
    pub qx: &'a mut [f64],
    pub qy: &'a mut [f64],
    pub cum: &'a mut [f64],
    pub rain: f64,
    pub dt: f64,
    pub min_dt: f64,
    pub rainfall: f64,
    pub infiltrated: f64,
    pub outflow: f64,
}

impl Step<'_> {
    pub fn run(&mut self) {
        #[cfg(feature = "parallel")]
        if self.width * self.height >= 8192 && self.height >= 32 {
            use rayon::prelude::*;
            // Fixed bands make the budget reduction independent of worker count.
            // Each worker reads the full previous state but owns disjoint outputs.
            let band = 16.max(2048 / self.width);
            let len = band * self.width;
            let totals: Vec<_> = (
                self.next_h.par_chunks_mut(len),
                self.next_u.par_chunks_mut(len),
                self.next_v.par_chunks_mut(len),
                self.qx.par_chunks_mut(len),
                self.qy.par_chunks_mut(len),
                self.cum.par_chunks_mut(len),
            )
                .into_par_iter()
                .enumerate()
                .map(|(index, (next_h, next_u, next_v, qx, qy, cum))| {
                    let mut part = Step {
                        first: index * band,
                        next_h,
                        next_u,
                        next_v,
                        qx,
                        qy,
                        cum,
                        ..*self
                    };
                    lanes::run(&mut part);
                    (part.min_dt, part.rainfall, part.infiltrated, part.outflow)
                })
                .collect();
            self.min_dt = MAX_DT_S;
            for (limit, rain, infil, out) in totals {
                self.min_dt = self.min_dt.min(limit);
                self.rainfall += rain;
                self.infiltrated += infil;
                self.outflow += out;
            }
            return;
        }
        lanes::run(self);
    }

    // All reads for reconstruction use immutable old water. Only the owner
    // tile commits a cell, so overlapping halos never spend a donor twice.
    #[inline(always)]
    pub(super) fn advance<L: Lane>(&mut self) {
        let mut cells = [OUTSIDE, OUTSIDE, OUTSIDE];
        let mut rows = [EMPTY, EMPTY, EMPTY, EMPTY];
        let mut east = ZERO_FACE;
        let mut west = ZERO_FACE;
        let mut south = ZERO_FACE;
        let mut dx = [1.; PAD];
        let mut change = [[0.; PAD]; 4];
        let closed = self.cfg.boundary == BoundaryMode::ClosedReflective;
        let dt = L::splat(self.dt);
        let mut min_dt = L::splat(MAX_DT_S);
        let start_row = self.first.saturating_sub(2);
        let last_row = self.first + self.next_h.len() / self.width;
        for x in (0..self.width).step_by(TILE) {
            let n = TILE.min(self.width - x);
            let start = x.saturating_sub(3);
            let end = (x + n + 3).min(self.width);
            dx[3 + start - x..3 + end - x].copy_from_slice(&self.dx[start..end]);
            cells[(start_row + 2) % 3].load(self, start_row.wrapping_sub(1), x, n);
            cells[start_row % 3].load(self, start_row, x, n);
            south.h.fill(-1.);
            rows[(start_row + 3) % 4].factor.fill(-1.);
            // Pipeline: reconstruct row r, limit r-1 once its south face is
            // known, then commit r-2 once all four donor factors are known.
            for r in start_row..last_row + 2 {
                let cur = r % 4;
                let prev = (r + 3) % 4;
                let mid = (r + 2) % 4;
                let above = (r + 1) % 4;
                if r <= self.height {
                    cells[(r + 1) % 3].load(self, r + 1, x, n);
                    let input = [&cells[(r + 2) % 3], &cells[r % 3], &cells[(r + 1) % 3]];
                    let dy = L::splat(self.dy[r.min(self.height - 1)]);
                    let out = &mut rows[cur];
                    for i in (1..n + 5).step_by(L::N) {
                        let width = L::load(&dx, i);
                        let [w, e, north, s] = predict(input, i, width, dy, dt, out);
                        west.store(i, w);
                        east.store(i, e);
                        out.north
                            .store(i, interface(south.load(i), north, dt * width, closed));
                        south.store(i, s);
                    }
                    for i in (2..n + 5).step_by(L::N) {
                        out.west.store(
                            i,
                            interface(east.load(i - 1), west.load(i), dt * dy, closed),
                        );
                    }
                }
                if r == start_row {
                    continue;
                }
                if r <= self.height {
                    for i in (2..n + 4).step_by(L::N) {
                        let k = factor::<L>(&rows[prev], &rows[cur], &cells[(r + 2) % 3], i);
                        k.store(&mut rows[prev].factor, i);
                    }
                } else {
                    rows[prev].factor.fill(-1.);
                }
                if r < self.first + 2 {
                    continue;
                }
                for i in (3..n + 3).step_by(L::N) {
                    let delta = correct::<L>(&rows[above], &rows[mid], &rows[prev], i, closed);
                    for (dst, v) in change.iter_mut().zip(delta) {
                        v.store(dst, i);
                    }
                }
                let base = (r - 2 - self.first) * self.width + x;
                self.update(base, n, &mut change);
                // Reuse the hot corrector data to recover velocities and the
                // next step's CFL bound, including the dry-to-wet transition.
                let dy = L::splat(self.dy[r - 2]);
                let cfl = L::splat(self.cfg.cfl);
                let [depth, qx, qy, _] = &mut change;
                for i in (3..n + 3).step_by(L::N) {
                    let h = L::load(depth, i);
                    let safe = h.max(L::splat(H_DRY));
                    let u = (L::load(qx, i) / safe).speed();
                    let v = (L::load(qy, i) / safe).speed();
                    u.store(qx, i);
                    v.store(qy, i);
                    let wave = (safe * L::splat(GRAVITY)).sqrt();
                    let limit =
                        (cfl * L::load(&dx, i) / (u.abs() + wave)).min(cfl * dy / (v.abs() + wave));
                    min_dt = L::splat(H_DRY).lt(h, min_dt.min(limit), min_dt);
                }
                self.next_h[base..base + n].copy_from_slice(&depth[3..n + 3]);
                self.next_u[base..base + n].copy_from_slice(&qx[3..n + 3]);
                self.next_v[base..base + n].copy_from_slice(&qy[3..n + 3]);
            }
        }
        let mut limits = [MAX_DT_S; 8];
        min_dt.store(&mut limits, 0);
        self.min_dt = limits.into_iter().fold(MAX_DT_S, f64::min);
    }

    fn update(&mut self, base: usize, n: usize, change: &mut [Row; 4]) {
        let dt = self.dt;
        let rain = self.rain * dt;
        let infiltration = self.cfg.infiltration_mm_h / 3_600_000. * dt;
        let friction = GRAVITY * self.cfg.manning_n * self.cfg.manning_n;
        let [depth, qx, qy, loss] = change;
        for j in 3..n + 3 {
            let i = base + j - 3;
            let cell = self.first * self.width + i;
            let area = self.area[cell];
            if area == 0. {
                depth[j] = -1.;
                qx[j] = 0.;
                qy[j] = 0.;
                continue;
            }
            self.outflow += loss[j];
            let inv = 1. / area;
            let mut h = self.old.h[cell] + depth[j] * inv;
            let mut u = self.qx[i] + qx[j] * inv;
            let mut v = self.qy[i] + qy[j] * inv;
            if h < 0. {
                h = 0.;
                u = 0.;
                v = 0.;
            }
            self.rainfall += rain * area;
            let infiltrated = if let Some(ga) = self.cfg.green_ampt {
                let d = green_ampt_step(
                    self.cum[i],
                    h,
                    self.rain,
                    dt,
                    ga.ks_mm_h / 3_600_000.,
                    ga.suction_head_m * ga.moisture_deficit,
                );
                self.cum[i] += d;
                d
            } else {
                infiltration.min(h + rain)
            };
            self.infiltrated += infiltrated * area;
            h = (h + rain - infiltrated).max(0.);
            if h <= H_DRY {
                u = 0.;
                v = 0.;
            } else if friction > 0. && (u != 0. || v != 0.) {
                let mag = libm::hypot(u, v);
                let denom = 1. + friction * mag * dt / libm::pow(h, 7. / 3.);
                u /= denom;
                v /= denom;
            }
            self.qx[i] = u;
            self.qy[i] = v;
            depth[j] = h;
            qx[j] = u;
            qy[j] = v;
        }
        // Padding lanes must never tighten the timestep for a short tile.
        depth[n + 3..n + 10].fill(-1.);
    }
}

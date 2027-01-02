//! North-up grid view, subgrid conservation geometry, `SGP1` zero-copy header parser,
//! Horn derivatives, and IEEE-754 `f16` conversion helpers.

use alloc::vec;
use alloc::vec::Vec;

use crate::crc::crc32c;
use crate::HydroError;

/// Default IEEE-754 quiet NaN sentinel bits used for missing cells.
pub const DEFAULT_NODATA_BITS: u32 = 0x7FC0_0000;

/// Exact maximum cell count enforced by `SHF1` (`16384 x 16384`).
pub const MAX_CELLS: usize = 268_435_456;

/// Working-set limit for in-memory solvers (up to roughly 1 GiB of scratch).
/// The SHF1 codec retains its independent, larger wire limit.
pub const MAX_SOLVER_CELLS: usize = 4_194_304;

/// Exact valid ground area and cell extents preserved across integer-factor DEM downsampling.
#[derive(Clone, Debug, PartialEq)]
pub struct SubgridArea {
    pub cell_areas_m2: Vec<f64>,
    pub col_widths_m: Vec<f64>,
    pub row_heights_m: Vec<f64>,
}

/// Read-only north-up metric grid view supporting zero-copy interop with decoded `SGP1` tiles.
///
/// Row `0` is northmost (`+row` = South), column `0` is westmost (`+col` = East),
/// and `(origin_x_m, origin_y_m)` marks the northwest outer corner.
#[derive(Clone, Copy, Debug)]
pub struct GridView<'a> {
    pub width: u32,
    pub height: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub nodata_bits: u32,
    pub values: &'a [f32],
}

impl<'a> GridView<'a> {
    /// Validate grid dimensions, georeferencing metadata, and backing slice length.
    pub fn validate(&self) -> Result<(), HydroError> {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 {
            return Err(HydroError::InvalidDimensions);
        }
        let total = w.checked_mul(h).ok_or(HydroError::AllocationLimit)?;
        if total > MAX_SOLVER_CELLS {
            return Err(HydroError::AllocationLimit);
        }
        if self.values.len() != total {
            return Err(HydroError::LengthMismatch);
        }
        if !self.origin_x_m.is_finite()
            || !self.origin_y_m.is_finite()
            || !self.cell_size_x_m.is_finite()
            || !self.cell_size_y_m.is_finite()
            || self.cell_size_x_m <= 0.0
            || self.cell_size_y_m <= 0.0
        {
            return Err(HydroError::InvalidGeoreference);
        }
        Ok(())
    }

    /// Borrow a decoded `SGP1` tile slice with zero pixel copying when orientation is top-left.
    pub fn from_sgp1_tile(
        meta: &Sgp1HeaderView,
        tile_values: &'a [f32],
    ) -> Result<Self, HydroError> {
        if meta.origin_bottom_left {
            return Err(HydroError::UnsupportedOrientation);
        }
        let view = Self {
            width: meta.width,
            height: meta.height,
            origin_x_m: meta.origin_x_m,
            origin_y_m: meta.origin_y_m,
            cell_size_x_m: meta.cell_size_x_m,
            cell_size_y_m: meta.cell_size_y_m,
            nodata_bits: meta.nodata_bits,
            values: tile_values,
        };
        view.validate()?;
        Ok(view)
    }

    /// Return `true` when cell `idx` is finite and does not match `nodata_bits`.
    #[inline]
    pub fn is_valid(&self, idx: usize) -> bool {
        let v = self.values[idx];
        v.is_finite() && v.to_bits() != self.nodata_bits
    }

    /// Return cell center `(east_m, north_m)` in metric coordinates.
    #[inline]
    pub fn cell_center(&self, row: usize, col: usize) -> (f64, f64) {
        (
            self.origin_x_m + (col as f64 + 0.5) * f64::from(self.cell_size_x_m),
            self.origin_y_m - (row as f64 + 0.5) * f64::from(self.cell_size_y_m),
        )
    }

    /// Return cell ground area in `m²`.
    #[inline]
    pub fn cell_area_m2(&self) -> f64 {
        f64::from(self.cell_size_x_m) * f64::from(self.cell_size_y_m)
    }

    /// Compute Horn weighted parallel elevation derivative along East (`vertical = false`)
    /// or South (`vertical = true`). Weights renormalize across missing neighbors.
    pub(crate) fn horn_derivative(&self, row: usize, col: usize, vertical: bool) -> f64 {
        let w = self.width as usize;
        let h = self.height as usize;
        let ri = row as isize;
        let ci = col as isize;
        let sample = |dr: isize, dc: isize| -> Option<f64> {
            let nr = ri + dr;
            let nc = ci + dc;
            if nr < 0 || nc < 0 || nr >= h as isize || nc >= w as isize {
                return None;
            }
            let idx = (nr as usize) * w + (nc as usize);
            self.is_valid(idx).then(|| f64::from(self.values[idx]))
        };

        let mut sum = 0.0;
        let mut weight = 0.0;
        for k in -1..=1 {
            let get = |s: isize| -> Option<f64> {
                if vertical {
                    sample(s, k)
                } else {
                    sample(k, s)
                }
            };
            let diff = match (get(-1), get(0), get(1)) {
                (Some(a), _, Some(b)) => (b - a) * 0.5,
                (Some(a), Some(b), _) | (_, Some(a), Some(b)) => b - a,
                _ => continue,
            };
            let wt = if k == 0 { 2.0 } else { 1.0 };
            sum += wt * diff;
            weight += wt;
        }
        if weight == 0.0 {
            0.0
        } else {
            let step = if vertical {
                f64::from(self.cell_size_y_m)
            } else {
                f64::from(self.cell_size_x_m)
            };
            sum / (weight * step)
        }
    }
}

/// Owned north-up grid returned by downsampling or container decoding.
#[derive(Clone, Debug)]
pub struct OwnedGrid {
    pub width: u32,
    pub height: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub nodata_bits: u32,
    pub values: Vec<f32>,
    pub subgrid: Option<SubgridArea>,
}

impl OwnedGrid {
    /// Borrow this owned grid as a [`GridView`].
    pub fn as_view(&self) -> GridView<'_> {
        GridView {
            width: self.width,
            height: self.height,
            origin_x_m: self.origin_x_m,
            origin_y_m: self.origin_y_m,
            cell_size_x_m: self.cell_size_x_m,
            cell_size_y_m: self.cell_size_y_m,
            nodata_bits: self.nodata_bits,
            values: &self.values,
        }
    }
}

/// Parsed metadata from a 64-byte `SGP1` container header for zero-copy tile interop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sgp1HeaderView {
    pub version: u8,
    pub flags: u8,
    pub has_nodata: bool,
    pub origin_bottom_left: bool,
    pub tile_size: u32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub error_bound: f32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub nodata_bits: u32,
    pub tile_cols: u32,
    pub tile_rows: u32,
}

/// Parse and verify the 64-byte header of an `SGP1` raster stream without allocating.
pub fn parse_sgp1_grid_meta(sgp: &[u8]) -> Result<Sgp1HeaderView, HydroError> {
    if sgp.len() < 64 {
        return Err(HydroError::TruncatedInput);
    }
    if &sgp[0..4] != b"SGP1" {
        return Err(HydroError::InvalidMagic);
    }
    let stored_crc = u32::from_le_bytes([sgp[60], sgp[61], sgp[62], sgp[63]]);
    if crc32c(&sgp[0..60]) != stored_crc {
        return Err(HydroError::CrcMismatch);
    }
    let version = sgp[4];
    if !(1..=4).contains(&version) {
        return Err(HydroError::UnsupportedVersion(version));
    }
    let flags = sgp[5];
    if (flags & (1 << 4)) != 0 {
        return Err(HydroError::UnsupportedOrientation);
    }
    let tile_shift = sgp[7];
    if !(6..=8).contains(&tile_shift) {
        return Err(HydroError::InvalidParameter(
            "sgp1 tile_shift must be 6..=8",
        ));
    }
    let tile_size = 1u32 << tile_shift;
    let width = read_u32(sgp, 8);
    let height = read_u32(sgp, 12);
    let frame_count = read_u32(sgp, 16);
    let error_bound = read_f32(sgp, 20);
    let origin_x_m = read_f64(sgp, 24);
    let origin_y_m = read_f64(sgp, 32);
    let cell_size_x_m = read_f32(sgp, 40);
    let cell_size_y_m = read_f32(sgp, 44);
    let nodata_bits = read_u32(sgp, 48);
    let tile_cols = read_u32(sgp, 52);
    let tile_rows = read_u32(sgp, 56);

    if width == 0 || height == 0 || frame_count == 0 {
        return Err(HydroError::InvalidDimensions);
    }
    let cells = (width as usize)
        .checked_mul(height as usize)
        .ok_or(HydroError::AllocationLimit)?;
    if cells > MAX_CELLS {
        return Err(HydroError::AllocationLimit);
    }
    if !origin_x_m.is_finite()
        || !origin_y_m.is_finite()
        || !cell_size_x_m.is_finite()
        || !cell_size_y_m.is_finite()
        || cell_size_x_m <= 0.0
        || cell_size_y_m <= 0.0
    {
        return Err(HydroError::InvalidGeoreference);
    }
    if tile_cols != width.div_ceil(tile_size) || tile_rows != height.div_ceil(tile_size) {
        return Err(HydroError::InvalidParameter("sgp1 tile grid mismatch"));
    }

    Ok(Sgp1HeaderView {
        version,
        flags,
        has_nodata: (flags & 1) != 0,
        origin_bottom_left: (flags & 2) != 0,
        tile_size,
        width,
        height,
        frame_count,
        error_bound,
        origin_x_m,
        origin_y_m,
        cell_size_x_m,
        cell_size_y_m,
        nodata_bits,
        tile_cols,
        tile_rows,
    })
}

/// Downsample a DEM by integer block averaging while preserving exact valid cell areas
/// and remainder border extents in [`SubgridArea`].
pub fn downsample_dem(dem: &GridView<'_>, max_side: u32) -> Result<OwnedGrid, HydroError> {
    dem.validate()?;
    if max_side == 0 {
        return Err(HydroError::InvalidParameter("max_side must be > 0"));
    }
    if dem.width <= max_side && dem.height <= max_side {
        return Ok(OwnedGrid {
            width: dem.width,
            height: dem.height,
            origin_x_m: dem.origin_x_m,
            origin_y_m: dem.origin_y_m,
            cell_size_x_m: dem.cell_size_x_m,
            cell_size_y_m: dem.cell_size_y_m,
            nodata_bits: dem.nodata_bits,
            values: dem.values.to_vec(),
            subgrid: None,
        });
    }
    let w = dem.width as usize;
    let h = dem.height as usize;
    let factor = (dem.width.max(dem.height)).div_ceil(max_side) as usize;
    let out_w = w.div_ceil(factor);
    let out_h = h.div_ceil(factor);
    let cell_a = dem.cell_area_m2();

    let mut weighted_z = vec![0.0f64; out_w * out_h];
    let mut areas = vec![0.0f64; out_w * out_h];
    for r in 0..h {
        let dr = (r / factor) * out_w;
        let sr = r * w;
        for c in 0..w {
            let idx = sr + c;
            if dem.is_valid(idx) {
                let dst = dr + (c / factor);
                weighted_z[dst] += f64::from(dem.values[idx]) * cell_a;
                areas[dst] += cell_a;
            }
        }
    }

    let nodata_val = f32::from_bits(dem.nodata_bits);
    let mut values = vec![nodata_val; out_w * out_h];
    for i in 0..values.len() {
        if areas[i] > 0.0 {
            values[i] = (weighted_z[i] / areas[i]) as f32;
        }
    }

    let col_widths_m = (0..out_w)
        .map(|dc| {
            let start = dc * factor;
            let count = factor.min(w - start);
            count as f64 * f64::from(dem.cell_size_x_m)
        })
        .collect();
    let row_heights_m = (0..out_h)
        .map(|dr| {
            let start = dr * factor;
            let count = factor.min(h - start);
            count as f64 * f64::from(dem.cell_size_y_m)
        })
        .collect();

    let cell_size_x_m = dem.cell_size_x_m * factor as f32;
    let cell_size_y_m = dem.cell_size_y_m * factor as f32;
    if !cell_size_x_m.is_finite() || !cell_size_y_m.is_finite() {
        return Err(HydroError::InvalidParameter(
            "downsampled cell size overflow",
        ));
    }

    Ok(OwnedGrid {
        width: out_w as u32,
        height: out_h as u32,
        origin_x_m: dem.origin_x_m,
        origin_y_m: dem.origin_y_m,
        cell_size_x_m,
        cell_size_y_m,
        nodata_bits: dem.nodata_bits,
        values,
        subgrid: Some(SubgridArea {
            cell_areas_m2: areas,
            col_widths_m,
            row_heights_m,
        }),
    })
}

/// Convert `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even rounding.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if v.is_nan() {
        return sign | 0x7E00;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp < -10 {
        return sign;
    }
    let (base, significand, shift) = if exp <= 0 {
        (0u16, mant | 0x0080_0000, (14 - exp) as u32)
    } else {
        ((exp as u16) << 10, mant, 13u32)
    };
    let half = 1u32 << (shift - 1);
    let odd = (significand >> shift) & 1;
    let rounded = (significand + half - 1 + odd) >> shift;
    sign | (base + rounded as u16)
}

/// Pack a contiguous field as round-to-nearest-even binary16 words.
pub fn pack_f16(values: &[f32]) -> Vec<u16> {
    let mut out = vec![0; values.len()];
    crate::simd::half(&mut out, values);
    out
}

// Interleave four planes in bounded stack tiles, preserving the little-endian
// RGBA wire layout without a second full-size texture allocation.
pub(crate) fn rgba16f([r, g, b, a]: [&[f32]; 4]) -> Vec<u8> {
    const PIXELS: usize = 64;
    let mut input = [[0.0; 4]; PIXELS];
    let mut words = [0; PIXELS * 4];
    let mut bytes = Vec::with_capacity(r.len() * 8);
    for start in (0..r.len()).step_by(PIXELS) {
        let n = (r.len() - start).min(PIXELS);
        for (j, pixel) in input[..n].iter_mut().enumerate() {
            let i = start + j;
            *pixel = [r[i], g[i], b[i], a[i]];
        }
        crate::simd::half(&mut words[..4 * n], input[..n].as_flattened());
        for &word in &words[..4 * n] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    bytes
}

/// Convert IEEE-754 binary16 (`u16`) back to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let fexp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | fexp | (m << 13))
    } else if exp == 31 {
        let fmant = if mant == 0 {
            0
        } else {
            0x0040_0000 | (mant << 13)
        };
        f32::from_bits(sign | 0x7F80_0000 | fmant)
    } else {
        let fexp = (u32::from(exp) + 112) << 23;
        f32::from_bits(sign | fexp | (mant << 13))
    }
}

#[inline]
pub(crate) fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub(crate) fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
pub(crate) fn read_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub(crate) fn read_f64(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

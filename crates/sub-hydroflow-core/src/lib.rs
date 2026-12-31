//! `SubHydroFlow` — `#![no_std]` + `alloc` pure-Rust terrain hydrology, well-balanced
//! MUSCL-Hancock hydrostatic-reconstruction 2D shallow-water solver, 72-azimuth horizon/SVF
//! solar microclimate, steady depth-weighted Laplace river flowmap, Eikonal wave shoaling,
//! zero-copy `SGP1` tile interop, and `SHF1` container codec.

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]

#[cfg(feature = "std")]
extern crate std;
#[macro_use]
mod simd;

extern crate alloc;

pub mod crc;
pub mod drainage;
pub mod eikonal;
pub mod grid;
pub mod microclimate;
pub mod river;
pub mod swe;
pub mod synthetic;
pub mod wire;

use core::fmt;

pub use crc::{crc32c, crc32c_update};
pub use drainage::{
    analyze_drainage, monotone_f32_key, DrainageConfig, DrainageResult, D8_NODATA, D8_OUTLET,
    FLAT_FLOOR_RAD,
};
pub use eikonal::{airy_fixed_frequency, bake_eikonal_shoal, EikonalConfig, EikonalResult};
pub use grid::{
    downsample_dem, f16_to_f32, f32_to_f16, pack_f16, parse_sgp1_grid_meta, GridView, OwnedGrid,
    Sgp1HeaderView, SubgridArea, DEFAULT_NODATA_BITS, MAX_CELLS, MAX_SOLVER_CELLS,
};
pub use microclimate::{
    analyze_microclimate, beam_from_total_factor, clear_sky_diffuse_fraction, MicroclimateConfig,
    MicroclimateResult, DEFAULT_MAX_HORIZON_M, NEAR_HORIZON_M, NUM_AZIMUTHS, STAGNATION_SLOPE_RAD,
};
pub use river::{extract_river_splines, solve_river_flow, RiverConfig, RiverResult, RiverSpline};
pub use swe::{
    simulate_swe, BoundaryMode, GreenAmptParams, HyetographStep, SweConfig, SweResult, GRAVITY,
    H_DRY, MAX_DT_S, MAX_SPEED_MS,
};
pub use wire::{
    decode_shf1, encode_shf1, pack_f32_le, pack_u32_le, LayerEncoding, LayerEntry, LayerKind,
    LayerSlice, ShfContainer, ShfHeader, FLAG_HAS_NODATA, FLAG_HAS_SUBGRID_AREA, FLAG_TIME_SERIES,
    FLAG_USES_DINF, MAX_FRAMES, MAX_LAYERS, MAX_PAYLOAD_BYTES, MAX_SHF1_BYTES, SHF1_HEADER_BYTES,
    SHF1_LAYER_ENTRY_BYTES, SHF1_MAGIC, SHF1_VERSION,
};

/// Unified error type returned across `sub-hydroflow-core`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HydroError {
    InvalidMagic,
    UnsupportedVersion(u8),
    CrcMismatch,
    TruncatedInput,
    TrailingBytes,
    AllocationLimit,
    InvalidDimensions,
    InvalidGeoreference,
    LengthMismatch,
    UnsupportedOrientation,
    UnalignedOffset,
    DrainageCycle,
    InvalidLayerKind(u32),
    InvalidEncoding(u32),
    InvalidParameter(&'static str),
}

impl fmt::Display for HydroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid magic bytes"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported format version {v}"),
            Self::CrcMismatch => f.write_str("CRC32C checksum mismatch"),
            Self::TruncatedInput => f.write_str("truncated input buffer"),
            Self::TrailingBytes => f.write_str("unexpected trailing bytes"),
            Self::AllocationLimit => f.write_str("container exceeds allocation limit"),
            Self::InvalidDimensions => f.write_str("invalid grid dimensions"),
            Self::InvalidGeoreference => f.write_str("invalid georeference metadata"),
            Self::LengthMismatch => f.write_str("slice length does not match grid dimensions"),
            Self::UnsupportedOrientation => f.write_str("unsupported grid orientation"),
            Self::UnalignedOffset => f.write_str("layer payload offset is not 8-byte aligned"),
            Self::DrainageCycle => f.write_str("cycle detected in drainage direction graph"),
            Self::InvalidLayerKind(k) => write!(f, "invalid SHF1 layer kind {k}"),
            Self::InvalidEncoding(e) => write!(f, "invalid SHF1 layer encoding {e}"),
            Self::InvalidParameter(msg) => f.write_str(msg),
        }
    }
}

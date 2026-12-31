//! Little-endian `SHF1` container encoder/decoder with CRC32C header and payload checks.

use alloc::vec::Vec;

use crate::crc::crc32c;
use crate::grid::{read_f32, read_f64, read_u32, read_u64, MAX_CELLS};
use crate::swe::BoundaryMode;
use crate::HydroError;

/// `SHF1` 4-byte file magic.
pub const SHF1_MAGIC: [u8; 4] = *b"SHF1";
/// `SHF1` wire format version.
pub const SHF1_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const SHF1_HEADER_BYTES: usize = 64;
/// Fixed layer directory entry size in bytes (always 8-byte aligned).
pub const SHF1_LAYER_ENTRY_BYTES: usize = 24;
/// Maximum number of layers per `SHF1` container.
pub const MAX_LAYERS: usize = 64;
/// Maximum number of frames per `SHF1` container.
pub const MAX_FRAMES: u32 = 4096;
/// Maximum payload region size in bytes (`2 GiB`).
pub const MAX_PAYLOAD_BYTES: u64 = 2_147_483_648;

pub const MAX_SHF1_BYTES: u64 =
    MAX_PAYLOAD_BYTES + (SHF1_HEADER_BYTES + MAX_LAYERS * SHF1_LAYER_ENTRY_BYTES + 4) as u64;

pub const FLAG_HAS_NODATA: u8 = 1 << 0;
pub const FLAG_HAS_SUBGRID_AREA: u8 = 1 << 1;
pub const FLAG_TIME_SERIES: u8 = 1 << 2;
pub const FLAG_USES_DINF: u8 = 1 << 3;

/// Semantic kind of a stored `SHF1` raster layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum LayerKind {
    FilledDem = 0,
    DepDepth = 1,
    SlopeRad = 2,
    AspectDeg = 3,
    D8Dir = 4,
    DinfAngle = 5,
    FlowAccM2 = 6,
    Twi = 7,
    SubbasinId = 8,
    DivideMask = 9,
    SweDepthM = 10,
    SweVelX = 11,
    SweVelY = 12,
    Svf = 13,
    BeamFactor = 14,
    SolarFactor = 15,
    ColdAirPool = 16,
    RiverRgba16f = 17,
    EikonalRgba16f = 18,
}

impl LayerKind {
    pub fn from_u32(v: u32) -> Result<Self, HydroError> {
        match v {
            0 => Ok(Self::FilledDem),
            1 => Ok(Self::DepDepth),
            2 => Ok(Self::SlopeRad),
            3 => Ok(Self::AspectDeg),
            4 => Ok(Self::D8Dir),
            5 => Ok(Self::DinfAngle),
            6 => Ok(Self::FlowAccM2),
            7 => Ok(Self::Twi),
            8 => Ok(Self::SubbasinId),
            9 => Ok(Self::DivideMask),
            10 => Ok(Self::SweDepthM),
            11 => Ok(Self::SweVelX),
            12 => Ok(Self::SweVelY),
            13 => Ok(Self::Svf),
            14 => Ok(Self::BeamFactor),
            15 => Ok(Self::SolarFactor),
            16 => Ok(Self::ColdAirPool),
            17 => Ok(Self::RiverRgba16f),
            18 => Ok(Self::EikonalRgba16f),
            _ => Err(HydroError::InvalidLayerKind(v)),
        }
    }
}

/// Binary encoding of a stored `SHF1` layer payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum LayerEncoding {
    RawF32 = 0,
    RawRgba16f = 1,
    RawU8 = 2,
    Sgp1Embedded = 3,
}

impl LayerEncoding {
    pub fn from_u32(v: u32) -> Result<Self, HydroError> {
        match v {
            0 => Ok(Self::RawF32),
            1 => Ok(Self::RawRgba16f),
            2 => Ok(Self::RawU8),
            3 => Ok(Self::Sgp1Embedded),
            _ => Err(HydroError::InvalidEncoding(v)),
        }
    }
}

/// Parsed 64-byte `SHF1` container header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShfHeader {
    pub flags: u8,
    pub boundary_mode: BoundaryMode,
    pub width: u32,
    pub height: u32,
    pub layer_count: u32,
    pub frame_count: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub nodata_bits: u32,
    pub payload_len: u64,
}

/// Layer directory entry inside an `SHF1` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerEntry {
    pub kind: LayerKind,
    pub encoding: LayerEncoding,
    pub payload_offset: u64,
    pub payload_len: u64,
}

/// Borrowed layer slice passed into [`encode_shf1`].
#[derive(Clone, Copy, Debug)]
pub struct LayerSlice<'a> {
    pub kind: LayerKind,
    pub encoding: LayerEncoding,
    pub bytes: &'a [u8],
}

/// Payload-borrowing decoded `SHF1` container.
#[derive(Clone, Debug, PartialEq)]
pub struct ShfContainer<'a> {
    pub header: ShfHeader,
    pub entries: Vec<LayerEntry>,
    pub payload: &'a [u8],
}

impl ShfContainer<'_> {
    /// Borrow the raw bytes for a decoded layer index.
    pub fn layer_bytes(&self, index: usize) -> Option<&[u8]> {
        let entry = self.entries.get(index)?;
        let start = usize::try_from(entry.payload_offset).ok()?;
        let len = usize::try_from(entry.payload_len).ok()?;
        let end = start.checked_add(len)?;
        self.payload.get(start..end)
    }
}

fn align8(val: usize) -> Option<usize> {
    val.checked_add(7).map(|v| v & !7)
}

/// Encode `f32` samples as little-endian bytes for `SHF1` layer payloads.
pub fn pack_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode `u32` samples as little-endian bytes for `SHF1` layer payloads.
pub fn pack_u32_le(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn validate_layer(
    kind: LayerKind,
    encoding: LayerEncoding,
    bytes: &[u8],
    width: u32,
    height: u32,
    frames: u32,
) -> Result<(), HydroError> {
    let raw = match kind {
        LayerKind::D8Dir | LayerKind::DivideMask => LayerEncoding::RawU8,
        LayerKind::RiverRgba16f | LayerKind::EikonalRgba16f => LayerEncoding::RawRgba16f,
        _ => LayerEncoding::RawF32,
    };
    if encoding != raw && encoding != LayerEncoding::Sgp1Embedded {
        return Err(HydroError::InvalidEncoding(encoding as u32));
    }
    let stride = match encoding {
        LayerEncoding::RawF32 => 4,
        LayerEncoding::RawRgba16f => 8,
        LayerEncoding::RawU8 => 1,
        LayerEncoding::Sgp1Embedded => {
            let meta = crate::parse_sgp1_grid_meta(bytes)?;
            if meta.origin_bottom_left {
                return Err(HydroError::UnsupportedOrientation);
            }
            if bytes.len() <= 64
                || (meta.width, meta.height, meta.frame_count) != (width, height, frames)
            {
                return Err(HydroError::LengthMismatch);
            }
            return Ok(());
        }
    };
    let expected = u64::from(width) * u64::from(height) * u64::from(frames) * stride;
    if bytes.len() as u64 != expected {
        return Err(HydroError::LengthMismatch);
    }
    Ok(())
}

/// Encode an `SHF1` container with 64-byte header, 8-byte-aligned Layer Directory,
/// 8-byte-aligned layer payloads, and trailing CRC32C over `[64 .. 64 + dir_len + payload_len]`.
pub fn encode_shf1(header: &ShfHeader, layers: &[LayerSlice<'_>]) -> Result<Vec<u8>, HydroError> {
    if header.flags & !0x0f != 0 {
        return Err(HydroError::InvalidParameter("unsupported shf1 flags"));
    }
    let w = header.width as usize;
    let h = header.height as usize;
    if w == 0 || h == 0 {
        return Err(HydroError::InvalidDimensions);
    }
    let cells = w.checked_mul(h).ok_or(HydroError::AllocationLimit)?;
    if cells > MAX_CELLS {
        return Err(HydroError::AllocationLimit);
    }
    if layers.is_empty() || layers.len() > MAX_LAYERS {
        return Err(HydroError::InvalidParameter(
            "layer_count must be in 1..=64",
        ));
    }
    if header.frame_count == 0 || header.frame_count > MAX_FRAMES {
        return Err(HydroError::InvalidParameter(
            "frame_count must be in 1..=4096",
        ));
    }
    if !header.origin_x_m.is_finite()
        || !header.origin_y_m.is_finite()
        || !header.cell_size_x_m.is_finite()
        || !header.cell_size_y_m.is_finite()
        || header.cell_size_x_m <= 0.0
        || header.cell_size_y_m <= 0.0
    {
        return Err(HydroError::InvalidGeoreference);
    }

    let dir_len = layers.len() * SHF1_LAYER_ENTRY_BYTES;
    let mut payload_len = 0usize;
    let mut entries = Vec::with_capacity(layers.len());
    for layer in layers {
        validate_layer(
            layer.kind,
            layer.encoding,
            layer.bytes,
            header.width,
            header.height,
            header.frame_count,
        )?;
        let aligned_off = align8(payload_len).ok_or(HydroError::AllocationLimit)?;
        let next = aligned_off
            .checked_add(layer.bytes.len())
            .ok_or(HydroError::AllocationLimit)?;
        if next as u64 > MAX_PAYLOAD_BYTES {
            return Err(HydroError::AllocationLimit);
        }
        entries.push(LayerEntry {
            kind: layer.kind,
            encoding: layer.encoding,
            payload_offset: aligned_off as u64,
            payload_len: layer.bytes.len() as u64,
        });
        payload_len = next;
    }

    let total_len = SHF1_HEADER_BYTES + dir_len + payload_len + 4;
    let mut buf = Vec::new();
    buf.try_reserve_exact(total_len)
        .map_err(|_| HydroError::AllocationLimit)?;
    buf.extend_from_slice(&SHF1_MAGIC);
    buf.push(SHF1_VERSION);
    buf.push(header.flags);
    buf.push(header.boundary_mode as u8);
    buf.push(0u8);
    buf.extend_from_slice(&header.width.to_le_bytes());
    buf.extend_from_slice(&header.height.to_le_bytes());
    buf.extend_from_slice(&(layers.len() as u32).to_le_bytes());
    buf.extend_from_slice(&header.frame_count.to_le_bytes());
    buf.extend_from_slice(&header.origin_x_m.to_le_bytes());
    buf.extend_from_slice(&header.origin_y_m.to_le_bytes());
    buf.extend_from_slice(&header.cell_size_x_m.to_le_bytes());
    buf.extend_from_slice(&header.cell_size_y_m.to_le_bytes());
    buf.extend_from_slice(&header.nodata_bits.to_le_bytes());
    buf.extend_from_slice(&(payload_len as u64).to_le_bytes());
    let h_crc = crc32c(&buf[0..60]);
    buf.extend_from_slice(&h_crc.to_le_bytes());
    debug_assert_eq!(buf.len(), SHF1_HEADER_BYTES);

    for entry in &entries {
        buf.extend_from_slice(&(entry.kind as u32).to_le_bytes());
        buf.extend_from_slice(&(entry.encoding as u32).to_le_bytes());
        buf.extend_from_slice(&entry.payload_offset.to_le_bytes());
        buf.extend_from_slice(&entry.payload_len.to_le_bytes());
    }

    let payload_start = buf.len();
    for (entry, layer) in entries.iter().zip(layers.iter()) {
        let target = payload_start + entry.payload_offset as usize;
        while buf.len() < target {
            buf.push(0);
        }
        buf.extend_from_slice(layer.bytes);
    }

    let p_crc = crc32c(&buf[SHF1_HEADER_BYTES..]);
    buf.extend_from_slice(&p_crc.to_le_bytes());
    Ok(buf)
}

/// Validate the fixed header before reading the variable-length body.
pub fn parse_shf1_header(bytes: &[u8]) -> Result<ShfHeader, HydroError> {
    if bytes.len() < SHF1_HEADER_BYTES {
        return Err(HydroError::TruncatedInput);
    }
    if bytes[0..4] != SHF1_MAGIC {
        return Err(HydroError::InvalidMagic);
    }
    let stored_hcrc = read_u32(bytes, 60);
    if crc32c(&bytes[0..60]) != stored_hcrc {
        return Err(HydroError::CrcMismatch);
    }
    let version = bytes[4];
    if version != SHF1_VERSION {
        return Err(HydroError::UnsupportedVersion(version));
    }
    let flags = bytes[5];
    if (flags & !0x0F) != 0 {
        return Err(HydroError::InvalidParameter("unsupported shf1 flags"));
    }
    let boundary_mode = match bytes[6] {
        0 => BoundaryMode::OpenOutflow,
        1 => BoundaryMode::ClosedReflective,
        _ => return Err(HydroError::InvalidParameter("invalid boundary_mode")),
    };
    if bytes[7] != 0 {
        return Err(HydroError::InvalidParameter(
            "non-zero reserved header byte",
        ));
    }

    let width = read_u32(bytes, 8);
    let height = read_u32(bytes, 12);
    let layer_count = read_u32(bytes, 16);
    let frame_count = read_u32(bytes, 20);
    let origin_x_m = read_f64(bytes, 24);
    let origin_y_m = read_f64(bytes, 32);
    let cell_size_x_m = read_f32(bytes, 40);
    let cell_size_y_m = read_f32(bytes, 44);
    let nodata_bits = read_u32(bytes, 48);
    let payload_len = read_u64(bytes, 52);

    if width == 0 || height == 0 {
        return Err(HydroError::InvalidDimensions);
    }
    let cells = (width as usize)
        .checked_mul(height as usize)
        .ok_or(HydroError::AllocationLimit)?;
    if cells > MAX_CELLS {
        return Err(HydroError::AllocationLimit);
    }
    if layer_count == 0 || layer_count as usize > MAX_LAYERS {
        return Err(HydroError::AllocationLimit);
    }
    if frame_count == 0 || frame_count > MAX_FRAMES {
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
    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(HydroError::AllocationLimit);
    }

    Ok(ShfHeader {
        flags,
        boundary_mode,
        width,
        height,
        layer_count,
        frame_count,
        origin_x_m,
        origin_y_m,
        cell_size_x_m,
        cell_size_y_m,
        nodata_bits,
        payload_len,
    })
}

impl ShfHeader {
    /// Total encoded length including the directory and both CRCs.
    pub fn encoded_len(&self) -> Result<usize, HydroError> {
        let layer_count = self.layer_count;
        let payload_len = self.payload_len;
        let dir_len = (layer_count as usize)
            .checked_mul(SHF1_LAYER_ENTRY_BYTES)
            .ok_or(HydroError::AllocationLimit)?;
        let trailer_pos = SHF1_HEADER_BYTES
            .checked_add(dir_len)
            .and_then(|v| v.checked_add(usize::try_from(payload_len).ok()?))
            .ok_or(HydroError::AllocationLimit)?;
        trailer_pos
            .checked_add(4)
            .ok_or(HydroError::AllocationLimit)
    }
}

/// Fully verify and borrow an SHF1 container.
pub fn decode_shf1(bytes: &[u8]) -> Result<ShfContainer<'_>, HydroError> {
    let header = parse_shf1_header(bytes)?;
    let ShfHeader {
        width,
        height,
        layer_count,
        frame_count,
        payload_len,
        ..
    } = header;
    let expected_total = header.encoded_len()?;
    let trailer_pos = expected_total - 4;
    let dir_len = layer_count as usize * SHF1_LAYER_ENTRY_BYTES;
    if bytes.len() < expected_total {
        return Err(HydroError::TruncatedInput);
    }
    if bytes.len() > expected_total {
        return Err(HydroError::TrailingBytes);
    }

    let stored_pcrc = read_u32(bytes, trailer_pos);
    if crc32c(&bytes[SHF1_HEADER_BYTES..trailer_pos]) != stored_pcrc {
        return Err(HydroError::CrcMismatch);
    }

    let payload = &bytes[SHF1_HEADER_BYTES + dir_len..trailer_pos];
    let mut entries: Vec<LayerEntry> = Vec::with_capacity(layer_count as usize);
    for idx in 0..layer_count as usize {
        let base = SHF1_HEADER_BYTES + idx * SHF1_LAYER_ENTRY_BYTES;
        let kind = LayerKind::from_u32(read_u32(bytes, base))?;
        let encoding = LayerEncoding::from_u32(read_u32(bytes, base + 4))?;
        let off = read_u64(bytes, base + 8);
        let len = read_u64(bytes, base + 16);
        if (off & 7) != 0 {
            return Err(HydroError::UnalignedOffset);
        }
        let end = off.checked_add(len).ok_or(HydroError::AllocationLimit)?;
        if end > payload_len {
            return Err(HydroError::TruncatedInput);
        }
        if entries
            .iter()
            .any(|e| off < e.payload_offset + e.payload_len && e.payload_offset < end)
        {
            return Err(HydroError::InvalidParameter("overlapping SHF1 layers"));
        }
        validate_layer(
            kind,
            encoding,
            &payload[off as usize..end as usize],
            width,
            height,
            frame_count,
        )?;
        entries.push(LayerEntry {
            kind,
            encoding,
            payload_offset: off,
            payload_len: len,
        });
    }

    Ok(ShfContainer {
        header,
        entries,
        payload,
    })
}

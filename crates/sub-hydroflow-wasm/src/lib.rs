//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for `SubHydroFlow`.

#![forbid(unsafe_code)]

use sub_hydroflow_core::*;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

fn json_f64(cfg_json: &str, key: &str, default: f64) -> f64 {
    let needle = format!("\"{key}\"");
    let Some(pos) = cfg_json.find(&needle) else {
        return default;
    };
    let rest = &cfg_json[pos + needle.len()..];
    let Some(colon) = rest.find(':') else {
        return default;
    };
    let val = rest[colon + 1..].trim_start();
    let end = val
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(val.len());
    val[..end].parse::<f64>().unwrap_or(default)
}

/// Validate a 64-byte `SGP1` 2D grid header and return its metadata as JSON.
#[wasm_bindgen]
pub fn parse_sgp1_header_json(sgp: &[u8]) -> Result<String, JsValue> {
    let meta = parse_sgp1_grid_meta(sgp).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(format!(
        "{{\"version\":{},\"width\":{},\"height\":{},\"tile_size\":{},\"cell_size_x_m\":{},\"cell_size_y_m\":{},\"origin_bottom_left\":{}}}",
        meta.version,
        meta.width,
        meta.height,
        meta.tile_size,
        meta.cell_size_x_m,
        meta.cell_size_y_m,
        meta.origin_bottom_left
    ))
}

/// Run Priority-Flood depression filling, D8/D-infinity routing, and TWI on decoded `f32` DEM cells.
#[wasm_bindgen]
pub fn analyze_drainage_f32(
    dem: &[f32],
    w: u32,
    h: u32,
    cell_m: f32,
    cfg_json: &str,
) -> Result<Vec<u8>, JsValue> {
    let view = GridView {
        width: w,
        height: h,
        origin_x_m: 0.0,
        origin_y_m: f64::from(h) * f64::from(cell_m),
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: dem,
    };
    let epsilon_m = json_f64(cfg_json, "epsilon_m", 0.0) as f32;
    let res = analyze_drainage(
        &view,
        None,
        &DrainageConfig {
            epsilon_m,
            compute_dinf: true,
            tile_size: 0,
        },
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let filled_b = pack_f32_le(&res.filled);
    let dep_b = pack_f32_le(&res.depression_depth_m);
    let twi_b = pack_f32_le(&res.twi);
    let hdr = ShfHeader {
        flags: FLAG_HAS_NODATA | FLAG_USES_DINF,
        boundary_mode: BoundaryMode::OpenOutflow,
        width: w,
        height: h,
        layer_count: 3,
        frame_count: 1,
        origin_x_m: 0.0,
        origin_y_m: view.origin_y_m,
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        payload_len: 0,
    };
    encode_shf1(
        &hdr,
        &[
            LayerSlice {
                kind: LayerKind::FilledDem,
                encoding: LayerEncoding::RawF32,
                bytes: &filled_b,
            },
            LayerSlice {
                kind: LayerKind::DepDepth,
                encoding: LayerEncoding::RawF32,
                bytes: &dep_b,
            },
            LayerSlice {
                kind: LayerKind::Twi,
                encoding: LayerEncoding::RawF32,
                bytes: &twi_b,
            },
        ],
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn simulate_swe_step_f32(
    dem: &[f32],
    w: u32,
    h: u32,
    cell_m: f32,
    cfg_json: &str,
) -> Result<Vec<u8>, JsValue> {
    let view = GridView {
        width: w,
        height: h,
        origin_x_m: 0.0,
        origin_y_m: f64::from(h) * f64::from(cell_m),
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: dem,
    };
    let duration_s = json_f64(cfg_json, "duration_s", 5.0);
    let manning_n = json_f64(cfg_json, "manning_n", 0.035);
    let rainfall_mm_h = json_f64(cfg_json, "rainfall_mm_h", 25.0);
    let cfg = SweConfig {
        rainfall_mm_h,
        duration_s,
        manning_n,
        ..SweConfig::default()
    };
    let res = simulate_swe(&view, &cfg).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let depth_b = pack_f32_le(&res.depth_m);
    let hdr = ShfHeader {
        flags: FLAG_HAS_NODATA,
        boundary_mode: BoundaryMode::OpenOutflow,
        width: w,
        height: h,
        layer_count: 1,
        frame_count: 1,
        origin_x_m: 0.0,
        origin_y_m: view.origin_y_m,
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        payload_len: 0,
    };
    encode_shf1(
        &hdr,
        &[LayerSlice {
            kind: LayerKind::SweDepthM,
            encoding: LayerEncoding::RawF32,
            bytes: &depth_b,
        }],
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn analyze_microclimate_f32(
    dem: &[f32],
    w: u32,
    h: u32,
    cell_m: f32,
    cfg_json: &str,
) -> Result<Vec<u8>, JsValue> {
    let view = GridView {
        width: w,
        height: h,
        origin_x_m: 0.0,
        origin_y_m: f64::from(h) * f64::from(cell_m),
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: dem,
    };
    let lat = json_f64(cfg_json, "latitude_deg", 45.0);
    let max_h = json_f64(cfg_json, "max_horizon_m", DEFAULT_MAX_HORIZON_M);
    let res = analyze_microclimate(
        &view,
        &MicroclimateConfig {
            latitude_deg: lat,
            max_horizon_m: max_h,
            use_depression_depth: true,
        },
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let svf_b = pack_f32_le(&res.svf);
    let beam_b = pack_f32_le(&res.beam_factor);
    let hdr = ShfHeader {
        flags: FLAG_HAS_NODATA,
        boundary_mode: BoundaryMode::OpenOutflow,
        width: w,
        height: h,
        layer_count: 2,
        frame_count: 1,
        origin_x_m: 0.0,
        origin_y_m: view.origin_y_m,
        cell_size_x_m: cell_m,
        cell_size_y_m: cell_m,
        nodata_bits: DEFAULT_NODATA_BITS,
        payload_len: 0,
    };
    encode_shf1(
        &hdr,
        &[
            LayerSlice {
                kind: LayerKind::Svf,
                encoding: LayerEncoding::RawF32,
                bytes: &svf_b,
            },
            LayerSlice {
                kind: LayerKind::BeamFactor,
                encoding: LayerEncoding::RawF32,
                bytes: &beam_b,
            },
        ],
    )
    .map_err(|e| JsValue::from_str(&e.to_string()))
}

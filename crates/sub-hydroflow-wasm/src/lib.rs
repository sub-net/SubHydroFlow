//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for `SubHydroFlow`.

#![forbid(unsafe_code)]

use sub_hydroflow_core::*;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

// Configs are flat JSON objects with known ASCII keys and finite numeric values.
// Reject duplicate/unknown fields and malformed numbers instead of silently defaulting.
fn config<const N: usize>(text: &str, fields: [(&str, f64); N]) -> Result<[f64; N], &'static str> {
    let trim = |c: char| matches!(c, ' ' | '\t' | '\n' | '\r');
    let body = text
        .trim_matches(trim)
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or("expected JSON object")?;
    let mut values = fields.map(|(_, v)| v);
    let mut seen = [false; N];
    if body.trim_matches(trim).is_empty() {
        return Ok(values);
    }
    for field in body.split(',') {
        let (key, value) = field.split_once(':').ok_or("expected key and number")?;
        let name = key
            .trim_matches(trim)
            .strip_prefix('"')
            .and_then(|k| k.strip_suffix('"'))
            .ok_or("expected quoted key")?;
        let i = fields
            .iter()
            .position(|&(k, _)| k == name)
            .ok_or("unknown key")?;
        if seen[i] {
            return Err("duplicate key");
        }
        seen[i] = true;
        let number = value.trim_matches(trim);
        let unsigned = number.strip_prefix('-').unwrap_or(number);
        let mantissa = unsigned.split(['e', 'E']).next().unwrap();
        let int = mantissa.split('.').next().unwrap();
        if int.is_empty()
            || !int.bytes().all(|b| b.is_ascii_digit())
            || (int.starts_with('0') && int.len() > 1)
            || mantissa.ends_with('.')
        {
            return Err("invalid JSON number");
        }
        let v = number.parse::<f64>().map_err(|_| "invalid JSON number")?;
        if !v.is_finite() {
            return Err("nonfinite number");
        }
        values[i] = v;
    }
    Ok(values)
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
    let [epsilon] = config(cfg_json, [("epsilon_m", 0.0)]).map_err(JsValue::from_str)?;
    let epsilon_m = epsilon as f32;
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
    let [duration_s, manning_n, rainfall_mm_h] = config(
        cfg_json,
        [
            ("duration_s", 5.0),
            ("manning_n", 0.035),
            ("rainfall_mm_h", 25.0),
        ],
    )
    .map_err(JsValue::from_str)?;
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
    let [lat, max_h] = config(
        cfg_json,
        [
            ("latitude_deg", 45.0),
            ("max_horizon_m", DEFAULT_MAX_HORIZON_M),
        ],
    )
    .map_err(JsValue::from_str)?;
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

#[test]
fn config_rejects_malformed_and_duplicate_fields() {
    let parse = |s| config(s, [("x", 1.0)]);
    assert_eq!(parse(r#" { "x" : -2.5e-2 } "#), Ok([-0.025]));
    assert_eq!(parse("{}"), Ok([1.0]));
    for s in [
        "",
        r#"{"x":+1}"#,
        r#"{"x":01}"#,
        r#"{"x":1.}"#,
        r#"{"x":1e999}"#,
        r#"{"x":1,}"#,
        r#"{"x":1,"x":2}"#,
        r#"{"nested":{"x":2}}"#,
    ] {
        assert!(parse(s).is_err(), "{s}");
    }
}

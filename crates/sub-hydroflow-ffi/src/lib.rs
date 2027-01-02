//! Panic-safe C99 FFI bindings for `sub-hydroflow-core`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_hydroflow_core::*;

pub const SUB_HYDROFLOW_OK: i32 = 0;
pub const SUB_HYDROFLOW_ERR_NULL: i32 = -1;
pub const SUB_HYDROFLOW_ERR_ARG: i32 = -2;
pub const SUB_HYDROFLOW_ERR_CODEC: i32 = -3;
pub const SUB_HYDROFLOW_ERR_MATH: i32 = -4;
pub const SUB_HYDROFLOW_ERR_PANIC: i32 = -5;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubHydroGridDesc {
    pub width: u32,
    pub height: u32,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub cell_size_x_m: f32,
    pub cell_size_y_m: f32,
    pub nodata_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubHydroBuffer {
    pub data: *mut u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubHydroHeaderInfo {
    pub width: u32,
    pub height: u32,
    pub layer_count: u32,
    pub frame_count: u32,
    pub payload_len: u64,
}

enum ErrorSlot {
    Empty,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<ErrorSlot> = const { RefCell::new(ErrorSlot::Empty) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(SUB_HYDROFLOW_OK) };
}

fn clear_error() {
    let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = SUB_HYDROFLOW_OK);
    let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = ErrorSlot::Empty);
}

fn set_error(code: i32, msg: String) -> i32 {
    let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = code);
    let clean = msg.replace('\0', " ");
    let slot = CString::new(clean)
        .map(ErrorSlot::Owned)
        .unwrap_or(ErrorSlot::Static(b"SubHydroFlow FFI error\0"));
    let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = slot);
    code
}

fn map_err(e: HydroError) -> i32 {
    let code = match e {
        HydroError::InvalidMagic
        | HydroError::UnsupportedVersion(_)
        | HydroError::CrcMismatch
        | HydroError::TruncatedInput
        | HydroError::TrailingBytes
        | HydroError::AllocationLimit
        | HydroError::UnalignedOffset
        | HydroError::InvalidLayerKind(_)
        | HydroError::InvalidEncoding(_) => SUB_HYDROFLOW_ERR_CODEC,
        HydroError::DrainageCycle => SUB_HYDROFLOW_ERR_MATH,
        HydroError::InvalidDimensions
        | HydroError::InvalidGeoreference
        | HydroError::LengthMismatch
        | HydroError::UnsupportedOrientation
        | HydroError::InvalidParameter(_) => SUB_HYDROFLOW_ERR_ARG,
    };
    set_error(code, e.to_string())
}

unsafe fn write_buf(out: *mut SubHydroBuffer, vec: Vec<u8>) {
    let mut boxed = vec.into_boxed_slice();
    let len = boxed.len();
    let ptr = if len == 0 {
        ptr::null_mut()
    } else {
        let p = boxed.as_mut_ptr();
        let _ = Box::into_raw(boxed);
        p
    };
    // SAFETY: callers validate alignment and guarantee exclusive writable output storage.
    unsafe {
        *out = SubHydroBuffer { data: ptr, len };
    }
}

fn run_guarded(f: impl FnOnce() -> i32) -> i32 {
    clear_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => {
            let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = SUB_HYDROFLOW_ERR_PANIC);
            let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = ErrorSlot::Static(PANIC_CSTR));
            SUB_HYDROFLOW_ERR_PANIC
        }
    }
}

#[no_mangle]
pub extern "C" fn sub_hydroflow_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn sub_hydroflow_error_code() -> i32 {
    LAST_CODE
        .try_with(|c| *c.borrow())
        .unwrap_or(SUB_HYDROFLOW_OK)
}

#[no_mangle]
pub extern "C" fn sub_hydroflow_error() -> *const c_char {
    LAST_ERROR
        .try_with(|slot| match &*slot.borrow() {
            ErrorSlot::Empty => EMPTY_CSTR.as_ptr().cast(),
            ErrorSlot::Static(s) => s.as_ptr().cast(),
            ErrorSlot::Owned(c) => c.as_ptr(),
        })
        .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast())
}

/// # Safety
/// Pass an unmodified successful result exactly once, after all borrows end,
/// or a null, zero-length buffer.
#[no_mangle]
pub unsafe extern "C" fn sub_hydroflow_free(buf: SubHydroBuffer) {
    if !buf.data.is_null() && buf.len > 0 && buf.len <= isize::MAX as usize {
        // SAFETY: the caller returns the original unique Box allocation with its exact length.
        unsafe {
            let slice_ptr = ptr::slice_from_raw_parts_mut(buf.data, buf.len);
            let _ = Box::from_raw(slice_ptr);
        }
    }
}

fn valid_range<T>(ptr: *const T, len: usize) -> bool {
    !ptr.is_null()
        && ptr.is_aligned()
        && len <= isize::MAX as usize / size_of::<T>()
        && (ptr as usize).checked_add(len * size_of::<T>()).is_some()
}

fn bad_range() -> i32 {
    set_error(
        SUB_HYDROFLOW_ERR_ARG,
        "invalid dimensions, length or pointer alignment".into(),
    )
}

unsafe fn grid_from_ffi<'a>(
    desc: *const SubHydroGridDesc,
    data: *const f32,
    len: usize,
) -> Result<GridView<'a>, i32> {
    if desc.is_null() || data.is_null() {
        return Err(set_error(
            SUB_HYDROFLOW_ERR_NULL,
            "null pointer argument".into(),
        ));
    }
    if !valid_range(desc, 1) || !valid_range(data, len) || len == 0 || len > MAX_SOLVER_CELLS {
        return Err(bad_range());
    }
    // SAFETY: aligned, non-null descriptor with caller-guaranteed readable storage.
    let d = unsafe { *desc };
    if (d.width as usize).checked_mul(d.height as usize) != Some(len) {
        return Err(bad_range());
    }
    // SAFETY: length, byte bounds and alignment checked above. The caller guarantees
    // one initialized allocation, immutable and alive throughout the call.
    let slice = unsafe { slice::from_raw_parts(data, len) };
    Ok(GridView {
        width: d.width,
        height: d.height,
        origin_x_m: d.origin_x_m,
        origin_y_m: d.origin_y_m,
        cell_size_x_m: d.cell_size_x_m,
        cell_size_y_m: d.cell_size_y_m,
        nodata_bits: d.nodata_bits,
        values: slice,
    })
}

/// # Safety
/// Supply one readable descriptor and width × height initialized floats in a
/// single allocation. Inputs must be aligned, immutable and live throughout
/// the call. Output must be a separate, aligned, writable buffer descriptor.
/// On success return its unchanged contents once to sub_hydroflow_free.
#[no_mangle]
pub unsafe extern "C" fn sub_hydroflow_drain(
    desc: *const SubHydroGridDesc,
    dem: *const f32,
    dem_len: usize,
    epsilon_m: f32,
    out_shf1: *mut SubHydroBuffer,
) -> i32 {
    run_guarded(|| {
        if out_shf1.is_null() {
            return set_error(SUB_HYDROFLOW_ERR_NULL, "out_shf1 is null".into());
        }
        if !valid_range(out_shf1, 1) {
            return bad_range();
        }
        // SAFETY: the caller guarantees readable, immutable inputs disjoint from output.
        let view = match unsafe { grid_from_ffi(desc, dem, dem_len) } {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let res = match analyze_drainage(
            &view,
            None,
            &DrainageConfig {
                epsilon_m,
                compute_dinf: true,
                tile_size: 0,
            },
        ) {
            Ok(r) => r,
            Err(e) => return map_err(e),
        };
        let filled_b = pack_f32_le(&res.filled);
        let twi_b = pack_f32_le(&res.twi);
        let hdr = ShfHeader {
            flags: FLAG_HAS_NODATA | FLAG_USES_DINF,
            boundary_mode: BoundaryMode::OpenOutflow,
            width: view.width,
            height: view.height,
            layer_count: 2,
            frame_count: 1,
            origin_x_m: view.origin_x_m,
            origin_y_m: view.origin_y_m,
            cell_size_x_m: view.cell_size_x_m,
            cell_size_y_m: view.cell_size_y_m,
            nodata_bits: view.nodata_bits,
            payload_len: 0,
        };
        match encode_shf1(
            &hdr,
            &[
                LayerSlice {
                    kind: LayerKind::FilledDem,
                    encoding: LayerEncoding::RawF32,
                    bytes: &filled_b,
                },
                LayerSlice {
                    kind: LayerKind::Twi,
                    encoding: LayerEncoding::RawF32,
                    bytes: &twi_b,
                },
            ],
        ) {
            Ok(blob) => {
                // SAFETY: checked aligned pointer to one exclusive output slot.
                unsafe {
                    write_buf(out_shf1, blob);
                }
                SUB_HYDROFLOW_OK
            }
            Err(e) => map_err(e),
        }
    })
}

/// # Safety
/// Supply one readable descriptor and width × height initialized floats in a
/// single allocation. Inputs must be aligned, immutable and live throughout
/// the call. Output must be a separate, aligned, writable buffer descriptor.
/// On success return its unchanged contents once to sub_hydroflow_free.
/// Non-null initial_depth_m must supply dem_len readable doubles under the same rules.
#[no_mangle]
pub unsafe extern "C" fn sub_hydroflow_swe(
    desc: *const SubHydroGridDesc,
    dem: *const f32,
    dem_len: usize,
    initial_depth_m: *const f64,
    duration_s: f64,
    manning_n: f64,
    closed_walls: i32,
    out_shf1: *mut SubHydroBuffer,
) -> i32 {
    run_guarded(|| {
        if out_shf1.is_null() {
            return set_error(SUB_HYDROFLOW_ERR_NULL, "out_shf1 is null".into());
        }
        if !valid_range(out_shf1, 1) {
            return bad_range();
        }
        // SAFETY: the caller guarantees readable, immutable inputs disjoint from output.
        let view = match unsafe { grid_from_ffi(desc, dem, dem_len) } {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let init = if initial_depth_m.is_null() {
            None
        } else {
            if !valid_range(initial_depth_m, dem_len) {
                return bad_range();
            }
            // SAFETY: aligned, bounded length matches DEM. Caller guarantees immutable
            // storage for dem_len initialized doubles distinct from the output.
            Some(unsafe { slice::from_raw_parts(initial_depth_m, dem_len) }.to_vec())
        };
        let bm = if closed_walls != 0 {
            BoundaryMode::ClosedReflective
        } else {
            BoundaryMode::OpenOutflow
        };
        let cfg = SweConfig {
            duration_s,
            manning_n,
            boundary: bm,
            initial_depth_m: init,
            ..SweConfig::default()
        };
        let res = match simulate_swe(&view, &cfg) {
            Ok(r) => r,
            Err(e) => return map_err(e),
        };
        let depth_b = pack_f32_le(&res.depth_m);
        let hdr = ShfHeader {
            flags: FLAG_HAS_NODATA,
            boundary_mode: bm,
            width: view.width,
            height: view.height,
            layer_count: 1,
            frame_count: 1,
            origin_x_m: view.origin_x_m,
            origin_y_m: view.origin_y_m,
            cell_size_x_m: view.cell_size_x_m,
            cell_size_y_m: view.cell_size_y_m,
            nodata_bits: view.nodata_bits,
            payload_len: 0,
        };
        match encode_shf1(
            &hdr,
            &[LayerSlice {
                kind: LayerKind::SweDepthM,
                encoding: LayerEncoding::RawF32,
                bytes: &depth_b,
            }],
        ) {
            Ok(blob) => {
                // SAFETY: checked aligned pointer to one exclusive output slot.
                unsafe {
                    write_buf(out_shf1, blob);
                }
                SUB_HYDROFLOW_OK
            }
            Err(e) => map_err(e),
        }
    })
}

/// # Safety
/// Supply one readable descriptor and width × height initialized floats in a
/// single allocation. Inputs must be aligned, immutable and live throughout
/// the call. Output must be a separate, aligned, writable buffer descriptor.
/// On success return its unchanged contents once to sub_hydroflow_free.
#[no_mangle]
pub unsafe extern "C" fn sub_hydroflow_microclimate(
    desc: *const SubHydroGridDesc,
    dem: *const f32,
    dem_len: usize,
    latitude_deg: f64,
    max_horizon_m: f64,
    out_shf1: *mut SubHydroBuffer,
) -> i32 {
    run_guarded(|| {
        if out_shf1.is_null() {
            return set_error(SUB_HYDROFLOW_ERR_NULL, "out_shf1 is null".into());
        }
        if !valid_range(out_shf1, 1) {
            return bad_range();
        }
        // SAFETY: the caller guarantees readable, immutable inputs disjoint from output.
        let view = match unsafe { grid_from_ffi(desc, dem, dem_len) } {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let res = match analyze_microclimate(
            &view,
            &MicroclimateConfig {
                latitude_deg,
                max_horizon_m,
                use_depression_depth: true,
            },
        ) {
            Ok(r) => r,
            Err(e) => return map_err(e),
        };
        let svf_b = pack_f32_le(&res.svf);
        let hdr = ShfHeader {
            flags: FLAG_HAS_NODATA,
            boundary_mode: BoundaryMode::OpenOutflow,
            width: view.width,
            height: view.height,
            layer_count: 1,
            frame_count: 1,
            origin_x_m: view.origin_x_m,
            origin_y_m: view.origin_y_m,
            cell_size_x_m: view.cell_size_x_m,
            cell_size_y_m: view.cell_size_y_m,
            nodata_bits: view.nodata_bits,
            payload_len: 0,
        };
        match encode_shf1(
            &hdr,
            &[LayerSlice {
                kind: LayerKind::Svf,
                encoding: LayerEncoding::RawF32,
                bytes: &svf_b,
            }],
        ) {
            Ok(blob) => {
                // SAFETY: checked aligned pointer to one exclusive output slot.
                unsafe {
                    write_buf(out_shf1, blob);
                }
                SUB_HYDROFLOW_OK
            }
            Err(e) => map_err(e),
        }
    })
}

/// # Safety
/// Supply one readable descriptor and width × height initialized floats in a
/// single allocation. Inputs must be aligned, immutable and live throughout
/// the call. Output must be a separate, aligned, writable buffer descriptor.
/// On success return its unchanged contents once to sub_hydroflow_free.
#[no_mangle]
pub unsafe extern "C" fn sub_hydroflow_river(
    desc: *const SubHydroGridDesc,
    bed: *const f32,
    bed_len: usize,
    discharge_scale: f32,
    out_shf1: *mut SubHydroBuffer,
) -> i32 {
    run_guarded(|| {
        if out_shf1.is_null() {
            return set_error(SUB_HYDROFLOW_ERR_NULL, "out_shf1 is null".into());
        }
        if !valid_range(out_shf1, 1) {
            return bad_range();
        }
        // SAFETY: the caller guarantees readable, immutable inputs disjoint from output.
        let view = match unsafe { grid_from_ffi(desc, bed, bed_len) } {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let res = match solve_river_flow(
            &view,
            &RiverConfig {
                discharge_scale,
                obstacle_height_m: 0.061,
            },
        ) {
            Ok(r) => r,
            Err(e) => return map_err(e),
        };
        let hdr = ShfHeader {
            flags: 0,
            boundary_mode: BoundaryMode::ClosedReflective,
            width: view.width,
            height: view.height,
            layer_count: 1,
            frame_count: 1,
            origin_x_m: view.origin_x_m,
            origin_y_m: view.origin_y_m,
            cell_size_x_m: view.cell_size_x_m,
            cell_size_y_m: view.cell_size_y_m,
            nodata_bits: view.nodata_bits,
            payload_len: 0,
        };
        match encode_shf1(
            &hdr,
            &[LayerSlice {
                kind: LayerKind::RiverRgba16f,
                encoding: LayerEncoding::RawRgba16f,
                bytes: &res.rgba16f,
            }],
        ) {
            Ok(blob) => {
                // SAFETY: checked aligned pointer to one exclusive output slot.
                unsafe {
                    write_buf(out_shf1, blob);
                }
                SUB_HYDROFLOW_OK
            }
            Err(e) => map_err(e),
        }
    })
}

/// # Safety
/// Supply one readable descriptor and width × height initialized floats in a
/// single allocation. Inputs must be aligned, immutable and live throughout
/// the call. Output must be a separate, aligned, writable buffer descriptor.
/// On success return its unchanged contents once to sub_hydroflow_free.
#[no_mangle]
pub unsafe extern "C" fn sub_hydroflow_eikonal(
    desc: *const SubHydroGridDesc,
    bed: *const f32,
    bed_len: usize,
    water_level_m: f32,
    wavelength_m: f32,
    out_shf1: *mut SubHydroBuffer,
) -> i32 {
    run_guarded(|| {
        if out_shf1.is_null() {
            return set_error(SUB_HYDROFLOW_ERR_NULL, "out_shf1 is null".into());
        }
        if !valid_range(out_shf1, 1) {
            return bad_range();
        }
        // SAFETY: the caller guarantees readable, immutable inputs disjoint from output.
        let view = match unsafe { grid_from_ffi(desc, bed, bed_len) } {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let cfg = EikonalConfig {
            wavelength_m,
            ..EikonalConfig::default()
        };
        let res = match bake_eikonal_shoal(&view, water_level_m, &cfg) {
            Ok(r) => r,
            Err(e) => return map_err(e),
        };
        let hdr = ShfHeader {
            flags: 0,
            boundary_mode: BoundaryMode::OpenOutflow,
            width: view.width,
            height: view.height,
            layer_count: 1,
            frame_count: 1,
            origin_x_m: view.origin_x_m,
            origin_y_m: view.origin_y_m,
            cell_size_x_m: view.cell_size_x_m,
            cell_size_y_m: view.cell_size_y_m,
            nodata_bits: view.nodata_bits,
            payload_len: 0,
        };
        match encode_shf1(
            &hdr,
            &[LayerSlice {
                kind: LayerKind::EikonalRgba16f,
                encoding: LayerEncoding::RawRgba16f,
                bytes: &res.rgba16f,
            }],
        ) {
            Ok(blob) => {
                // SAFETY: checked aligned pointer to one exclusive output slot.
                unsafe {
                    write_buf(out_shf1, blob);
                }
                SUB_HYDROFLOW_OK
            }
            Err(e) => map_err(e),
        }
    })
}

/// # Safety
/// Provide len initialized, readable, immutable bytes in one allocation for
/// the call and a separate, aligned, writable output header.
#[no_mangle]
pub unsafe extern "C" fn sub_hydroflow_decode_shf1(
    bytes: *const u8,
    len: usize,
    out_info: *mut SubHydroHeaderInfo,
) -> i32 {
    run_guarded(|| {
        if bytes.is_null() || out_info.is_null() {
            return set_error(SUB_HYDROFLOW_ERR_NULL, "null pointer argument".into());
        }
        if !valid_range(bytes, len) || !valid_range(out_info, 1) || len as u64 > MAX_SHF1_BYTES {
            return bad_range();
        }
        // SAFETY: bounded byte range, readable in one allocation by the caller contract.
        let slice = unsafe { slice::from_raw_parts(bytes, len) };
        let cont = match decode_shf1(slice) {
            Ok(c) => c,
            Err(e) => return map_err(e),
        };
        // SAFETY: validated alignment, caller supplies one exclusive writable header slot.
        unsafe {
            ptr::write(
                out_info,
                SubHydroHeaderInfo {
                    width: cont.header.width,
                    height: cont.header.height,
                    layer_count: cont.header.layer_count,
                    frame_count: cont.header.frame_count,
                    payload_len: cont.header.payload_len,
                },
            );
        }
        SUB_HYDROFLOW_OK
    })
}

#[test]
fn reject_invalid_ranges_before_slice_construction() {
    let desc = SubHydroGridDesc {
        width: 1,
        height: 1,
        origin_x_m: 0.0,
        origin_y_m: 0.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
    };
    let mut out = SubHydroBuffer {
        data: ptr::null_mut(),
        len: 0,
    };
    let data = [1.0f32; 2];
    let misaligned = data.as_ptr().cast::<u8>().wrapping_add(1);
    let mut header = SubHydroHeaderInfo::default();
    // SAFETY: live disjoint fixtures. Invalid lengths and misaligned pointers
    // are deliberately supplied only to guards that reject them before access.
    unsafe {
        for len in [
            0,
            2,
            MAX_SOLVER_CELLS + 1,
            isize::MAX as usize / 4 + 1,
            usize::MAX,
        ] {
            assert_eq!(
                sub_hydroflow_drain(&desc, data.as_ptr(), len, 0.0, &mut out),
                SUB_HYDROFLOW_ERR_ARG
            );
        }
        assert_eq!(
            sub_hydroflow_drain(&desc, misaligned.cast(), 1, 0.0, &mut out),
            SUB_HYDROFLOW_ERR_ARG
        );
        assert_eq!(
            sub_hydroflow_drain(misaligned.cast(), data.as_ptr(), 1, 0.0, &mut out),
            SUB_HYDROFLOW_ERR_ARG
        );
        assert_eq!(
            sub_hydroflow_drain(&desc, data.as_ptr(), 1, 0.0, misaligned.cast_mut().cast()),
            SUB_HYDROFLOW_ERR_ARG
        );
        assert_eq!(
            sub_hydroflow_swe(
                &desc,
                data.as_ptr(),
                1,
                misaligned.cast(),
                1.0,
                0.0,
                1,
                &mut out
            ),
            SUB_HYDROFLOW_ERR_ARG
        );
        assert_eq!(
            sub_hydroflow_decode_shf1(misaligned, usize::MAX, &mut header),
            SUB_HYDROFLOW_ERR_ARG
        );
    }
    assert!(out.data.is_null());
}

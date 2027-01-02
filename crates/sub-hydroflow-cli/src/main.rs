use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use sub_hydroflow_core::synthetic::{
    alpine_streambed_dem, bumpy_lake_dem, crater_basin_dem, hemispherical_bowl_dem,
};
use sub_hydroflow_core::*;

fn usage() -> ! {
    eprintln!(
        "sub-hydroflow {} — terrain hydrology, MUSCL-Hancock 2D SWE, horizon/SVF, river psi, Eikonal\n\
         Usage:\n\
         \tsub-hydroflow drain --synthetic [--size N] [--output FILE] [--json]\n\
         \tsub-hydroflow swe --synthetic [--size N] [--duration S] [--output FILE] [--json]\n\
         \tsub-hydroflow microclimate --synthetic [--size N] [--output FILE] [--json]\n\
         \tsub-hydroflow river --synthetic [--width W] [--height H] [--output FILE] [--json]\n\
         \tsub-hydroflow eikonal --synthetic [--size N] [--output FILE] [--json]\n\
         \tsub-hydroflow info --input FILE [--json]\n\
         \tsub-hydroflow verify --input FILE\n\
         \tsub-hydroflow bench [--json] [--original]",
        env!("CARGO_PKG_VERSION")
    );
    process::exit(2);
}

fn next_val(args: &[String], idx: &mut usize, flag: &str) -> String {
    *idx += 1;
    args.get(*idx).cloned().unwrap_or_else(|| {
        eprintln!("error: missing value for {flag}");
        process::exit(2);
    })
}

fn check_size(w: u32, h: u32) {
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > MAX_SOLVER_CELLS as u64 {
        usage();
    }
}

fn read_bounded(mut reader: impl Read, file_len: Option<u64>) -> io::Result<Vec<u8>> {
    let mut fixed = [0; SHF1_HEADER_BYTES];
    reader.read_exact(&mut fixed)?;
    let total = wire::parse_shf1_header(&fixed)
        .and_then(|header| header.encoded_len())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if total as u64 > MAX_SHF1_BYTES || file_len.is_some_and(|len| len != total as u64) {
        return Err(io::Error::other("invalid SHF1 file length"));
    }
    let mut bytes = fixed.to_vec();
    let mut chunk = [0; 65536];
    while bytes.len() < total {
        let n = chunk.len().min(total - bytes.len());
        reader.read_exact(&mut chunk[..n])?;
        bytes.try_reserve_exact(n).map_err(io::Error::other)?;
        bytes.extend_from_slice(&chunk[..n]);
    }
    if reader.read(&mut chunk[..1])? != 0 {
        return Err(io::Error::other("trailing SHF1 bytes"));
    }
    Ok(bytes)
}

fn read_shf(path: &PathBuf) -> io::Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let meta = file.metadata()?;
    let len = meta.is_file().then_some(meta.len());
    if len.is_some_and(|n| n > MAX_SHF1_BYTES) {
        return Err(io::Error::other("SHF1 too large"));
    }
    read_bounded(file, len)
}

fn checked<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1)
    })
}

fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write;
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid output path"))?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let pid = process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp = None;
    for attempt in 0..16u32 {
        let cand = parent.join(format!(
            ".{}.tmp.{pid}.{stamp}.{attempt}",
            file_name.to_string_lossy()
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => {
                tmp = Some((cand, f));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let (tmp_path, mut file) =
        tmp.ok_or_else(|| io::Error::other("failed to allocate unique temp file"))?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

fn write_out(path: &Option<PathBuf>, bytes: &[u8]) {
    if let Some(p) = path {
        if let Err(e) = write_atomic(p, bytes) {
            eprintln!("error: failed to write {}: {e}", p.display());
            process::exit(1);
        }
    }
}

fn cmd_drain(args: &[String]) {
    let mut size: u32 = 128;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--synthetic" => {}
            "--size" => {
                size = next_val(args, &mut i, "--size")
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--output" => out = Some(PathBuf::from(next_val(args, &mut i, "--output"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    check_size(size, size);
    let dem = crater_basin_dem(size, size, 1.0);
    let res =
        analyze_drainage(&dem.as_view(), None, &DrainageConfig::default()).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(1);
        });
    let filled_b = pack_f32_le(&res.filled);
    let dep_b = pack_f32_le(&res.depression_depth_m);
    let twi_b = pack_f32_le(&res.twi);
    let hdr = ShfHeader {
        flags: FLAG_HAS_NODATA | FLAG_USES_DINF,
        boundary_mode: BoundaryMode::OpenOutflow,
        width: size,
        height: size,
        layer_count: 3,
        frame_count: 1,
        origin_x_m: dem.origin_x_m,
        origin_y_m: dem.origin_y_m,
        cell_size_x_m: dem.cell_size_x_m,
        cell_size_y_m: dem.cell_size_y_m,
        nodata_bits: dem.nodata_bits,
        payload_len: 0,
    };
    let blob = checked(encode_shf1(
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
    ));
    write_out(&out, &blob);
    if json {
        println!(
            "{{\"width\":{size},\"height\":{size},\"depression_volume_m3\":{:.4},\"bytes\":{}}}",
            res.depression_volume_m3,
            blob.len()
        );
    } else {
        println!(
            "drain: {size}x{size} depression_volume_m3={:.3} bytes={}",
            res.depression_volume_m3,
            blob.len()
        );
    }
}

fn cmd_swe(args: &[String]) {
    let mut size: u32 = 64;
    let mut duration_s: f64 = 10.0;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--synthetic" => {}
            "--size" => {
                size = next_val(args, &mut i, "--size")
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--duration" => {
                duration_s = next_val(args, &mut i, "--duration")
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--output" => out = Some(PathBuf::from(next_val(args, &mut i, "--output"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    check_size(size, size);
    if !duration_s.is_finite() || duration_s < 0.0 {
        usage();
    }
    let dem = bumpy_lake_dem(size, size, 1.0);
    let init_h: Vec<f64> = dem
        .values
        .iter()
        .map(|&z| (5.0 - f64::from(z)).max(0.0))
        .collect();
    let cfg = SweConfig {
        duration_s,
        max_steps: 2000,
        manning_n: 0.03,
        boundary: BoundaryMode::ClosedReflective,
        initial_depth_m: Some(init_h),
        ..SweConfig::default()
    };
    let res = simulate_swe(&dem.as_view(), &cfg).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1);
    });
    let depth_b = pack_f32_le(&res.depth_m);
    let vx_b = pack_f32_le(&res.vel_x_ms);
    let vy_b = pack_f32_le(&res.vel_y_ms);
    let hdr = ShfHeader {
        flags: FLAG_HAS_NODATA,
        boundary_mode: BoundaryMode::ClosedReflective,
        width: size,
        height: size,
        layer_count: 3,
        frame_count: 1,
        origin_x_m: dem.origin_x_m,
        origin_y_m: dem.origin_y_m,
        cell_size_x_m: dem.cell_size_x_m,
        cell_size_y_m: dem.cell_size_y_m,
        nodata_bits: dem.nodata_bits,
        payload_len: 0,
    };
    let blob = checked(encode_shf1(
        &hdr,
        &[
            LayerSlice {
                kind: LayerKind::SweDepthM,
                encoding: LayerEncoding::RawF32,
                bytes: &depth_b,
            },
            LayerSlice {
                kind: LayerKind::SweVelX,
                encoding: LayerEncoding::RawF32,
                bytes: &vx_b,
            },
            LayerSlice {
                kind: LayerKind::SweVelY,
                encoding: LayerEncoding::RawF32,
                bytes: &vy_b,
            },
        ],
    ));
    write_out(&out, &blob);
    if json {
        println!(
            "{{\"width\":{size},\"height\":{size},\"steps\":{},\"max_depth_m\":{:.6},\"max_velocity_ms\":{:.6e}}}",
            res.steps, res.max_depth_m, res.max_velocity_ms
        );
    } else {
        println!(
            "swe: {size}x{size} steps={} max_depth_m={:.4} max_velocity_ms={:.3e}",
            res.steps, res.max_depth_m, res.max_velocity_ms
        );
    }
}

fn cmd_microclimate(args: &[String]) {
    let mut size: u32 = 64;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut use_gpu = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--synthetic" => {}
            "--gpu" => use_gpu = true,
            "--size" => {
                size = next_val(args, &mut i, "--size")
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--output" => out = Some(PathBuf::from(next_val(args, &mut i, "--output"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    check_size(size, size);
    let dem = crater_basin_dem(size, size, 1.0);
    #[cfg(feature = "gpu")]
    if use_gpu {
        let ctx = sub_hydroflow_wgpu::GpuContext::new().unwrap_or_else(|e| {
            eprintln!("error: gpu init failed: {e}");
            process::exit(1);
        });
        let svf = ctx
            .compute_horizon_svf_grid(&dem.as_view(), DEFAULT_MAX_HORIZON_M as f32)
            .unwrap_or_else(|e| {
                eprintln!("error: gpu horizon failed: {e}");
                process::exit(1);
            });
        let mean_svf = svf.iter().map(|&v| f64::from(v)).sum::<f64>() / svf.len().max(1) as f64;
        if json {
            println!(
                "{{\"width\":{size},\"height\":{size},\"gpu\":true,\"mean_svf\":{mean_svf:.5}}}"
            );
        } else {
            println!("microclimate (gpu): {size}x{size} mean_svf={mean_svf:.4}");
        }
        return;
    }
    #[cfg(not(feature = "gpu"))]
    if use_gpu {
        eprintln!("error: binary built without --features gpu");
        process::exit(2);
    }
    let res = checked(analyze_microclimate(
        &dem.as_view(),
        &MicroclimateConfig::default(),
    ));
    let svf_b = pack_f32_le(&res.svf);
    let beam_b = pack_f32_le(&res.beam_factor);
    let hdr = ShfHeader {
        flags: FLAG_HAS_NODATA,
        boundary_mode: BoundaryMode::OpenOutflow,
        width: size,
        height: size,
        layer_count: 2,
        frame_count: 1,
        origin_x_m: dem.origin_x_m,
        origin_y_m: dem.origin_y_m,
        cell_size_x_m: dem.cell_size_x_m,
        cell_size_y_m: dem.cell_size_y_m,
        nodata_bits: dem.nodata_bits,
        payload_len: 0,
    };
    let blob = checked(encode_shf1(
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
    ));
    write_out(&out, &blob);
    if json {
        println!(
            "{{\"width\":{size},\"height\":{size},\"mean_svf\":{:.5},\"mean_beam_factor\":{:.5}}}",
            res.mean_svf, res.mean_beam_factor
        );
    } else {
        println!(
            "microclimate: {size}x{size} mean_svf={:.4} mean_beam_factor={:.4}",
            res.mean_svf, res.mean_beam_factor
        );
    }
}

fn cmd_river(args: &[String]) {
    let mut width: u32 = 64;
    let mut height: u32 = 64;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--synthetic" => {}
            "--width" => {
                width = next_val(args, &mut i, "--width")
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--height" => {
                height = next_val(args, &mut i, "--height")
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--output" => out = Some(PathBuf::from(next_val(args, &mut i, "--output"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    check_size(width, height);
    if width < 4 || height < 4 {
        usage();
    }
    let bed = alpine_streambed_dem(width, height, 1.0);
    let res = checked(solve_river_flow(&bed.as_view(), &RiverConfig::default()));
    let hdr = ShfHeader {
        flags: 0,
        boundary_mode: BoundaryMode::ClosedReflective,
        width,
        height,
        layer_count: 1,
        frame_count: 1,
        origin_x_m: 0.0,
        origin_y_m: f64::from(height),
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        payload_len: 0,
    };
    let blob = checked(encode_shf1(
        &hdr,
        &[LayerSlice {
            kind: LayerKind::RiverRgba16f,
            encoding: LayerEncoding::RawRgba16f,
            bytes: &res.rgba16f,
        }],
    ));
    write_out(&out, &blob);
    if json {
        println!(
            "{{\"width\":{width},\"height\":{height},\"mean_wet_speed_mps\":{:.4},\"max_speed_mps\":{:.4}}}",
            res.mean_wet_speed_mps, res.max_speed_mps
        );
    } else {
        println!(
            "river: {width}x{height} mean_wet_speed_mps={:.3} max_speed_mps={:.3}",
            res.mean_wet_speed_mps, res.max_speed_mps
        );
    }
}

fn cmd_eikonal(args: &[String]) {
    let mut size: u32 = 64;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--synthetic" => {}
            "--size" => {
                size = next_val(args, &mut i, "--size")
                    .parse()
                    .unwrap_or_else(|_| usage())
            }
            "--output" => out = Some(PathBuf::from(next_val(args, &mut i, "--output"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    check_size(size, size);
    let bed = hemispherical_bowl_dem(size, size, 1.0, 4.0, size as f32 * 0.45);
    let res = checked(bake_eikonal_shoal(
        &bed.as_view(),
        5.0,
        &EikonalConfig::default(),
    ));
    let hdr = ShfHeader {
        flags: 0,
        boundary_mode: BoundaryMode::OpenOutflow,
        width: size,
        height: size,
        layer_count: 1,
        frame_count: 1,
        origin_x_m: 0.0,
        origin_y_m: f64::from(size),
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        payload_len: 0,
    };
    let blob = checked(encode_shf1(
        &hdr,
        &[LayerSlice {
            kind: LayerKind::EikonalRgba16f,
            encoding: LayerEncoding::RawRgba16f,
            bytes: &res.rgba16f,
        }],
    ));
    write_out(&out, &blob);
    if json {
        println!(
            "{{\"width\":{size},\"height\":{size},\"sweeps\":{}}}",
            res.sweeps_run
        );
    } else {
        println!("eikonal: {size}x{size} sweeps={}", res.sweeps_run);
    }
}

fn cmd_info_verify(args: &[String], verify_only: bool) {
    let mut input: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input = Some(PathBuf::from(next_val(args, &mut i, "--input"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    let path = input.unwrap_or_else(|| {
        eprintln!("error: --input is required");
        process::exit(2);
    });
    let bytes = read_shf(&path).unwrap_or_else(|e| {
        eprintln!("error: failed to read {}: {e}", path.display());
        process::exit(1);
    });
    let cont = decode_shf1(&bytes).unwrap_or_else(|e| {
        eprintln!("error: invalid SHF1: {e}");
        process::exit(1);
    });
    if verify_only {
        println!(
            "verify: OK ({} layers, {}x{})",
            cont.entries.len(),
            cont.header.width,
            cont.header.height
        );
    } else if json {
        println!(
            "{{\"width\":{},\"height\":{},\"layers\":{},\"frames\":{},\"payload_bytes\":{}}}",
            cont.header.width,
            cont.header.height,
            cont.header.layer_count,
            cont.header.frame_count,
            cont.header.payload_len
        );
    } else {
        println!(
            "SHF1 v1: {}x{} layers={} frames={} payload={} bytes",
            cont.header.width,
            cont.header.height,
            cont.header.layer_count,
            cont.header.frame_count,
            cont.header.payload_len
        );
    }
}

fn cmd_bench(args: &[String]) {
    let json = args.iter().any(|a| a == "--json");

    let pf_dem = crater_basin_dem(512, 512, 1.0);
    let t0 = Instant::now();
    let _ = checked(analyze_drainage(
        &pf_dem.as_view(),
        None,
        &DrainageConfig::default(),
    ));
    let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let swe_dem = bumpy_lake_dem(128, 128, 1.0);
    let init_h: Vec<f64> = swe_dem
        .values
        .iter()
        .map(|&z| (5.0 - f64::from(z)).max(0.0))
        .collect();
    let t1 = Instant::now();
    let swe_res = checked(simulate_swe(
        &swe_dem.as_view(),
        &SweConfig {
            duration_s: 100.0,
            max_steps: 200,
            manning_n: 0.03,
            boundary: BoundaryMode::ClosedReflective,
            initial_depth_m: Some(init_h),
            ..SweConfig::default()
        },
    ));
    let swe_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mc_dem = crater_basin_dem(256, 256, 1.0);
    let t2 = Instant::now();
    let _ = checked(analyze_microclimate(
        &mc_dem.as_view(),
        &MicroclimateConfig::default(),
    ));
    let mc_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let rv_dem = alpine_streambed_dem(128, 64, 1.0);
    let t3 = Instant::now();
    let _ = checked(solve_river_flow(&rv_dem.as_view(), &RiverConfig::default()));
    let rv_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let ek_dem = hemispherical_bowl_dem(256, 256, 1.0, 4.0, 100.0);
    let t4 = Instant::now();
    let _ = checked(bake_eikonal_shoal(
        &ek_dem.as_view(),
        5.0,
        &EikonalConfig::default(),
    ));
    let ek_ms = t4.elapsed().as_secs_f64() * 1000.0;

    // Keep an identical five-case workload available for wall-time comparisons.
    let mut extra = String::new();
    if !args.iter().any(|a| a == "--original") {
        use std::{fmt::Write, hint::black_box};
        let mut record = |key: &str, start: Instant| {
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if json {
                checked(write!(extra, ",\"{key}_ms\":{ms:.3}"));
            } else {
                checked(write!(extra, " {key}={ms:.3}ms"));
            }
        };
        let start = Instant::now();
        black_box(checked(analyze_drainage(
            &pf_dem.as_view(),
            None,
            &DrainageConfig {
                tile_size: 64,
                ..Default::default()
            },
        )));
        record("priority_flood_tiled_512", start);
        let big = crater_basin_dem(1024, 1024, 1.0);
        let start = Instant::now();
        black_box(checked(analyze_drainage(
            &big.as_view(),
            None,
            &DrainageConfig {
                tile_size: 128,
                ..Default::default()
            },
        )));
        record("priority_flood_tiled_1024", start);
        let mut holes = mc_dem;
        for v in holes.values.iter_mut().step_by(19) {
            *v = f32::NAN;
        }
        let start = Instant::now();
        black_box(checked(analyze_microclimate(
            &holes.as_view(),
            &MicroclimateConfig::default(),
        )));
        record("microclimate_nodata_256", start);
        let mut front = swe_dem;
        front.values.fill(0.0);
        let initial = (0..128 * 128)
            .map(|i| if i % 128 < 64 { 1.0 } else { 0.0 })
            .collect();
        let start = Instant::now();
        let result = checked(simulate_swe(
            &front.as_view(),
            &SweConfig {
                initial_depth_m: Some(initial),
                max_steps: 200,
                duration_s: 100.0,
                boundary: BoundaryMode::ClosedReflective,
                ..Default::default()
            },
        ));
        record("swe_wet_dry_128x200", start);
        assert_eq!(result.steps, 200);
        assert!((result.total_final_m3 - result.total_initial_m3).abs() <= 1e-6);
        let bytes = pack_f32_le(&big.values);
        let start = Instant::now();
        black_box(crc32c(black_box(&bytes)));
        record("crc32c_4mib", start);
        let start = Instant::now();
        black_box(pack_f16(&big.values));
        record("f16_pack_1024", start);
    }

    if json {
        println!(
            "{{\"priority_flood_512_ms\":{pf_ms:.3},\"swe_128x{}_ms\":{swe_ms:.3},\"swe_steps\":{},\"microclimate_256_ms\":{mc_ms:.3},\"river_128x64_ms\":{rv_ms:.3},\"eikonal_256_ms\":{ek_ms:.3}{extra}}}",
            swe_res.steps, swe_res.steps
        );
    } else {
        println!("bench: pf_512={pf_ms:.2}ms swe_128x{}={swe_ms:.2}ms micro_256={mc_ms:.2}ms river_128x64={rv_ms:.2}ms eikonal_256={ek_ms:.2}ms{extra}", swe_res.steps);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    match args[1].as_str() {
        "--version" | "-V" => println!("sub-hydroflow {}", env!("CARGO_PKG_VERSION")),
        "--help" | "-h" => usage(),
        "drain" => cmd_drain(&args[2..]),
        "swe" => cmd_swe(&args[2..]),
        "microclimate" => cmd_microclimate(&args[2..]),
        "river" => cmd_river(&args[2..]),
        "eikonal" => cmd_eikonal(&args[2..]),
        "info" => cmd_info_verify(&args[2..], false),
        "verify" => cmd_info_verify(&args[2..], true),
        "bench" => cmd_bench(&args[2..]),
        other => {
            eprintln!("error: unknown command '{other}'");
            usage();
        }
    }
}

#[test]
fn reject_oversized_stream_even_if_metadata_is_unavailable() {
    let mut bytes = encode_shf1(
        &ShfHeader {
            flags: 0,
            boundary_mode: BoundaryMode::OpenOutflow,
            width: 1,
            height: 1,
            layer_count: 1,
            frame_count: 1,
            origin_x_m: 0.0,
            origin_y_m: 0.0,
            cell_size_x_m: 1.0,
            cell_size_y_m: 1.0,
            nodata_bits: 0,
            payload_len: 0,
        },
        &[LayerSlice {
            kind: LayerKind::FilledDem,
            encoding: LayerEncoding::RawF32,
            bytes: &[0; 4],
        }],
    )
    .unwrap();
    assert_eq!(read_bounded(&bytes[..], None).unwrap(), bytes);
    assert!(read_bounded(&bytes[..], Some(MAX_SHF1_BYTES + 1)).is_err());
    bytes.push(0);
    assert!(read_bounded(&bytes[..], None).is_err());
}

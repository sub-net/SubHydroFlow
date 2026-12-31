use sub_hydroflow_core::synthetic::{
    alpine_streambed_dem, bumpy_lake_dem, crater_basin_dem, hemispherical_bowl_dem,
};
use sub_hydroflow_core::*;

#[test]
fn priority_flood_removes_sinks_and_conserves_area() {
    let dem = crater_basin_dem(64, 64, 1.0);
    let view = dem.as_view();
    let res = analyze_drainage(&view, None, &DrainageConfig::default()).expect("drainage");
    assert!(res.depression_volume_m3 > 0.0);

    let mut outlet_acc = 0.0f64;
    for i in 0..res.d8_dir.len() {
        let dir = res.d8_dir[i];
        if dir == D8_OUTLET {
            outlet_acc += f64::from(res.flow_acc_m2[i]);
        } else {
            assert!(dir < 8);
            // Filled surface never steps uphill.
            let dx: isize = [1, 1, 0, -1, -1, -1, 0, 1][dir as usize];
            let dy: isize = [0, 1, 1, 1, 0, -1, -1, -1][dir as usize];
            let c = (i % 64) as isize + dx;
            let r = (i / 64) as isize + dy;
            let j = (r as usize) * 64 + (c as usize);
            assert!(res.filled[j] <= res.filled[i]);
        }
    }
    let expected = (64 * 64) as f64;
    assert!(
        (outlet_acc - expected).abs() < 1e-2,
        "outlet_acc={outlet_acc} expected={expected}"
    );

    // Tiled mode matches serial filled elevations bit-for-bit when epsilon_m == 0.
    let tiled = analyze_drainage(
        &view,
        None,
        &DrainageConfig {
            epsilon_m: 0.0,
            compute_dinf: false,
            tile_size: 16,
        },
    )
    .expect("tiled");
    for i in 0..res.filled.len() {
        assert_eq!(res.filled[i].to_bits(), tiled.filled[i].to_bits());
    }
}

#[test]
fn priority_flood_negative_elevations_and_flat_plateau() {
    let w = 16usize;
    let h = 16usize;
    let mut vals = vec![-10.0f32; w * h];
    vals[8 * w + 8] = -25.0;
    vals[7 * w + 8] = -15.0;
    let view = GridView {
        width: w as u32,
        height: h as u32,
        origin_x_m: 0.0,
        origin_y_m: 16.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: &vals,
    };
    let res = analyze_drainage(&view, None, &DrainageConfig::default()).expect("negative dem");
    assert_eq!(res.filled[8 * w + 8], -10.0);
    assert_eq!(res.filled[7 * w + 8], -10.0);
}

#[test]
fn asymmetric_orientation_landmarks() {
    let w = 9usize;
    let h = 9usize;
    // South-sloping plane: higher in North (row 0), lower in South (row 8).
    let mut vals = vec![0.0f32; w * h];
    for r in 0..h {
        for c in 0..w {
            vals[r * w + c] = 50.0 - r as f32 * 2.0;
        }
    }
    // Add three asymmetric marker bumps so orientation flips cannot pass.
    vals[1] += 0.1;
    vals[2 * w] += 0.2;
    vals[w + 3] += 0.15;
    let view = GridView {
        width: w as u32,
        height: h as u32,
        origin_x_m: 100.0,
        origin_y_m: 200.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: &vals,
    };
    let dr = analyze_drainage(&view, None, &DrainageConfig::default()).expect("drain");
    // Unperturbed interior cell (row 5, col 5) flows straight South (dir == 2, aspect == 180 deg).
    assert_eq!(dr.d8_dir[5 * w + 5], 2);
    assert!((dr.aspect_deg[5 * w + 5] - 180.0).abs() < 1.0);
}

#[test]
fn swe_lake_at_rest_equilibrium() {
    let dem = bumpy_lake_dem(32, 32, 1.0);
    let eta = 5.0f64;
    let init_h: Vec<f64> = dem
        .values
        .iter()
        .map(|&z| (eta - f64::from(z)).max(0.0))
        .collect();
    let cfg = SweConfig {
        rainfall_mm_h: 0.0,
        duration_s: 30.0,
        max_steps: 1000,
        manning_n: 0.03,
        boundary: BoundaryMode::ClosedReflective,
        initial_depth_m: Some(init_h),
        ..SweConfig::default()
    };
    let res = simulate_swe(&dem.as_view(), &cfg).expect("swe lake");
    let max_q = res
        .depth_m
        .iter()
        .zip(res.vel_x_ms.iter())
        .zip(res.vel_y_ms.iter())
        .map(|((&h, &vx), &vy)| {
            (f64::from(h) * f64::from(vx))
                .abs()
                .max((f64::from(h) * f64::from(vy)).abs())
        })
        .fold(0.0f64, f64::max);
    assert!(max_q <= 1e-12, "lake-at-rest violated: max_q={max_q:e}");
}

#[test]
fn swe_dam_break_positivity_and_mass_conservation() {
    let w = 48u32;
    let h = 16u32;
    let vals = vec![0.0f32; (w * h) as usize];
    let mut init_h = vec![0.05f64; (w * h) as usize];
    for r in 0..h as usize {
        for c in 0..(w / 2) as usize {
            init_h[r * w as usize + c] = 1.5;
        }
    }
    let view = GridView {
        width: w,
        height: h,
        origin_x_m: 0.0,
        origin_y_m: h as f64,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: &vals,
    };
    let cfg = SweConfig {
        rainfall_mm_h: 0.0,
        duration_s: 5.0,
        max_steps: 500,
        manning_n: 0.0,
        boundary: BoundaryMode::ClosedReflective,
        initial_depth_m: Some(init_h),
        ..SweConfig::default()
    };
    let res = simulate_swe(&view, &cfg).expect("dam break");
    assert!(res.depth_m.iter().all(|&d| d.is_finite() && d >= 0.0));
    let rel_err = (res.total_final_m3 - res.total_initial_m3).abs() / res.total_initial_m3;
    assert!(rel_err <= 1e-6, "mass conservation rel_err={rel_err:e}");
}

#[test]
fn swe_second_order_smooth_wave_convergence() {
    // Compare grid refinement error on a smooth wet periodic-like interior wave against a fine ref.
    let run = |n: u32| -> Vec<f64> {
        let span = 20.0f64;
        let dx = (span / f64::from(n)) as f32;
        let vals = vec![0.0f32; (n * n) as usize];
        let mut init_h = vec![0.0f64; (n * n) as usize];
        for r in 0..n as usize {
            for c in 0..n as usize {
                let x = (c as f64 + 0.5) * f64::from(dx) - 10.0;
                init_h[r * n as usize + c] = 1.0 + 0.08 * (-x * x / 6.0).exp();
            }
        }
        let view = GridView {
            width: n,
            height: n,
            origin_x_m: 0.0,
            origin_y_m: span,
            cell_size_x_m: dx,
            cell_size_y_m: dx,
            nodata_bits: DEFAULT_NODATA_BITS,
            values: &vals,
        };
        let cfg = SweConfig {
            duration_s: 0.6,
            manning_n: 0.0,
            cfl: 0.4,
            boundary: BoundaryMode::ClosedReflective,
            initial_depth_m: Some(init_h),
            ..SweConfig::default()
        };
        let res = simulate_swe(&view, &cfg).expect("wave");
        let row = (n / 2) as usize * n as usize;
        (0..n as usize)
            .map(|c| f64::from(res.depth_m[row + c]))
            .collect()
    };

    let c1 = run(20);
    let c2 = run(40);
    let cref = run(80);

    let l2_err = |coarse: &[f64], ref_f: &[f64]| -> f64 {
        let ratio = ref_f.len() / coarse.len();
        let mut sum = 0.0f64;
        for (i, &cv) in coarse.iter().enumerate() {
            let mut rv = 0.0;
            for k in 0..ratio {
                rv += ref_f[i * ratio + k];
            }
            rv /= ratio as f64;
            let d = cv - rv;
            sum += d * d;
        }
        (sum / coarse.len() as f64).sqrt()
    };

    let e1 = l2_err(&c1, &cref);
    let e2 = l2_err(&c2, &cref);
    let order = (e1 / e2).log2();
    assert!(
        order >= 1.80,
        "expected ~2nd order convergence, got {order:.3} (e1={e1:e}, e2={e2:e})"
    );
}

#[test]
fn microclimate_svf_flat_and_south_vs_north_aspect() {
    let flat = vec![10.0f32; 32 * 32];
    let fview = GridView {
        width: 32,
        height: 32,
        origin_x_m: 0.0,
        origin_y_m: 32.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: &flat,
    };
    let fm = analyze_microclimate(&fview, &MicroclimateConfig::default()).expect("flat micro");
    assert!((fm.svf[16 * 32 + 16] - 1.0).abs() < 1e-5);
    assert!((fm.beam_factor[16 * 32 + 16] - 1.0).abs() < 0.01);

    let bowl = hemispherical_bowl_dem(65, 65, 1.0, 10.0, 15.0);
    let bm = analyze_microclimate(
        &bowl.as_view(),
        &MicroclimateConfig {
            latitude_deg: 45.0,
            max_horizon_m: 40.0,
            use_depression_depth: false,
        },
    )
    .expect("bowl micro");
    let center_svf = bm.svf[32 * 65 + 32];
    let tan_a = 10.0f32 / 15.0;
    let analytic = 1.0 / (1.0 + tan_a * tan_a);
    assert!(
        (center_svf - analytic).abs() < 0.04,
        "got {center_svf}, expected ~{analytic}"
    );

    // South-facing slope beats north-facing slope in Northern Hemisphere.
    let mut south_vals = vec![0.0f32; 16 * 16];
    let mut north_vals = vec![0.0f32; 16 * 16];
    for r in 0..16 {
        for c in 0..16 {
            south_vals[r * 16 + c] = 40.0 - r as f32 * 0.5;
            north_vals[r * 16 + c] = r as f32 * 0.5;
        }
    }
    let sview = GridView {
        values: &south_vals,
        width: 16,
        height: 16,
        origin_x_m: 0.0,
        origin_y_m: 16.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
    };
    let nview = GridView {
        values: &north_vals,
        ..sview
    };
    let sm = analyze_microclimate(
        &sview,
        &MicroclimateConfig {
            latitude_deg: 47.0,
            max_horizon_m: 40.0,
            use_depression_depth: false,
        },
    )
    .expect("south");
    let nm = analyze_microclimate(
        &nview,
        &MicroclimateConfig {
            latitude_deg: 47.0,
            max_horizon_m: 40.0,
            use_depression_depth: false,
        },
    )
    .expect("north");
    assert!(sm.beam_factor[8 * 16 + 8] > nm.beam_factor[8 * 16 + 8]);
}

#[test]
fn river_flowmap_and_eikonal_flat_bed() {
    let bed = alpine_streambed_dem(64, 32, 1.0);
    let rres = solve_river_flow(&bed.as_view(), &RiverConfig::default()).expect("river");
    assert_eq!(rres.rgba16f.len(), 64 * 32 * 8);
    assert!(rres.mean_wet_speed_mps > 0.0);
    for i in 0..rres.obstacle_mask.len() {
        if rres.obstacle_mask[i] == 1 {
            assert_eq!(rres.vx[i], 0.0);
            assert_eq!(rres.vz[i], 0.0);
        }
    }

    // Flat deep bed yields near-zero phase delay everywhere.
    let deep = vec![-30.0f32; 32 * 32];
    let dview = GridView {
        width: 32,
        height: 32,
        origin_x_m: 0.0,
        origin_y_m: 32.0,
        cell_size_x_m: 2.0,
        cell_size_y_m: 2.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        values: &deep,
    };
    let eres = bake_eikonal_shoal(&dview, 0.0, &EikonalConfig::default()).expect("eikonal");
    let max_delay = eres.delay_m.iter().copied().fold(0.0f32, f32::max);
    assert!(max_delay <= 1e-4, "max_delay={max_delay}");
}

#[test]
fn sgp1_header_interop_and_shf1_roundtrip_plus_adversarial() {
    // Synthesize a valid 64-byte SGP1 v4 header for zero-copy GridView metadata parsing.
    let mut sgp = [0u8; 64];
    sgp[0..4].copy_from_slice(b"SGP1");
    sgp[4] = 4;
    sgp[5] = 0; // ORIGIN_TOP_LEFT
    sgp[7] = 7; // tile_size = 128
    sgp[8..12].copy_from_slice(&4u32.to_le_bytes());
    sgp[12..16].copy_from_slice(&4u32.to_le_bytes());
    sgp[16..20].copy_from_slice(&1u32.to_le_bytes());
    sgp[20..24].copy_from_slice(&0.001f32.to_le_bytes());
    sgp[24..32].copy_from_slice(&10.0f64.to_le_bytes());
    sgp[32..40].copy_from_slice(&20.0f64.to_le_bytes());
    sgp[40..44].copy_from_slice(&1.0f32.to_le_bytes());
    sgp[44..48].copy_from_slice(&1.0f32.to_le_bytes());
    sgp[48..52].copy_from_slice(&DEFAULT_NODATA_BITS.to_le_bytes());
    sgp[52..56].copy_from_slice(&1u32.to_le_bytes());
    sgp[56..60].copy_from_slice(&1u32.to_le_bytes());
    let crc = crc32c(&sgp[0..60]);
    sgp[60..64].copy_from_slice(&crc.to_le_bytes());
    let meta = parse_sgp1_grid_meta(&sgp).expect("sgp1 meta");
    let tile = [1.0f32; 16];
    let gview = GridView::from_sgp1_tile(&meta, &tile).expect("zero-copy view");
    assert_eq!(gview.values.as_ptr(), tile.as_ptr());

    // Reject SGP1 v5 volumetric 3D flag in 2D GridView parser.
    let mut sgp_v5 = sgp;
    sgp_v5[4] = 5;
    sgp_v5[5] = 1 << 4;
    let crc_v5 = crc32c(&sgp_v5[0..60]);
    sgp_v5[60..64].copy_from_slice(&crc_v5.to_le_bytes());
    assert!(parse_sgp1_grid_meta(&sgp_v5).is_err());

    // SHF1 round-trip with multiple layers.
    let dem_bytes = pack_f32_le(&tile);
    let mask_bytes = [1u8; 16];
    let hdr = ShfHeader {
        flags: FLAG_HAS_NODATA,
        boundary_mode: BoundaryMode::OpenOutflow,
        width: 4,
        height: 4,
        layer_count: 2,
        frame_count: 1,
        origin_x_m: 10.0,
        origin_y_m: 20.0,
        cell_size_x_m: 1.0,
        cell_size_y_m: 1.0,
        nodata_bits: DEFAULT_NODATA_BITS,
        payload_len: 0,
    };
    let encoded = encode_shf1(
        &hdr,
        &[
            LayerSlice {
                kind: LayerKind::FilledDem,
                encoding: LayerEncoding::RawF32,
                bytes: &dem_bytes,
            },
            LayerSlice {
                kind: LayerKind::DivideMask,
                encoding: LayerEncoding::RawU8,
                bytes: &mask_bytes,
            },
        ],
    )
    .expect("encode shf1");
    let decoded = decode_shf1(&encoded).expect("decode shf1");
    assert_eq!(decoded.entries.len(), 2);
    assert_eq!(decoded.layer_bytes(0).unwrap(), dem_bytes.as_slice());
    assert_eq!(decoded.layer_bytes(1).unwrap(), mask_bytes.as_slice());

    assert_eq!(decoded.payload.as_ptr(), encoded[112..].as_ptr());
    for (pos, value) in [
        (80, 0u64),
        (80, 4),
        (96, 0),
        (96, 8),
        (96, u64::MAX - 7),
        (104, 17),
    ] {
        let mut bad = encoded.clone();
        bad[pos..pos + 8].copy_from_slice(&value.to_le_bytes());
        let end = bad.len() - 4;
        let crc = crc32c(&bad[64..end]);
        bad[end..].copy_from_slice(&crc.to_le_bytes());
        assert!(decode_shf1(&bad).is_err(), "{pos} / {value}");
    }
    let layer = LayerSlice {
        kind: LayerKind::FilledDem,
        encoding: LayerEncoding::RawF32,
        bytes: &dem_bytes,
    };
    for invalid in [
        ShfHeader { flags: 0x80, ..hdr },
        ShfHeader {
            frame_count: 2,
            ..hdr
        },
        ShfHeader {
            width: u32::MAX,
            height: u32::MAX,
            ..hdr
        },
    ] {
        assert!(encode_shf1(&invalid, &[layer]).is_err());
    }
    for encoding in [
        LayerEncoding::RawF32,
        LayerEncoding::RawU8,
        LayerEncoding::RawRgba16f,
        LayerEncoding::Sgp1Embedded,
    ] {
        assert!(encode_shf1(
            &hdr,
            &[LayerSlice {
                encoding,
                bytes: &[],
                ..layer
            }]
        )
        .is_err());
    }

    // Adversarial checks.
    assert_eq!(decode_shf1(&encoded[..10]), Err(HydroError::TruncatedInput));
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_eq!(decode_shf1(&bad_magic), Err(HydroError::InvalidMagic));
    let mut bad_pcrc = encoded.clone();
    let last = bad_pcrc.len() - 1;
    bad_pcrc[last] ^= 0xFF;
    assert_eq!(decode_shf1(&bad_pcrc), Err(HydroError::CrcMismatch));
    let mut bad_dir = encoded.clone();
    bad_dir[64 + 8..64 + 16].copy_from_slice(&3u64.to_le_bytes()); // unaligned
    let dir_end = bad_dir.len() - 4;
    let new_pcrc = crc32c(&bad_dir[64..dir_end]);
    bad_dir[dir_end..].copy_from_slice(&new_pcrc.to_le_bytes());
    assert_eq!(decode_shf1(&bad_dir), Err(HydroError::UnalignedOffset));
}

#[test]
fn dinf_outlets_receive_all_contributions_on_flats_and_pits() {
    for n in [5, 32] {
        let mut dem = crater_basin_dem(n, n, 1.0);
        if n == 5 {
            dem.values.fill(1.0);
        }
        let dr = analyze_drainage(&dem.as_view(), None, &DrainageConfig::default()).unwrap();
        let sum: f64 = dr
            .dinf_flow_acc_m2
            .iter()
            .zip(&dr.d8_dir)
            .filter(|(_, d)| **d == D8_OUTLET)
            .map(|(&a, _)| f64::from(a))
            .sum();
        assert!((sum - f64::from(n * n)).abs() < 1e-4, "{sum}");
    }
}

#[test]
fn negative_spill_is_raised_and_overflow_fails() {
    let mut dem = crater_basin_dem(3, 3, 1.0);
    let cfg = DrainageConfig {
        epsilon_m: 1e-12,
        ..Default::default()
    };
    dem.values.fill(-100.0);
    dem.values[4] = -101.0;
    assert_eq!(
        analyze_drainage(&dem.as_view(), None, &cfg).unwrap().filled[4],
        (-100f32).next_up()
    );
    dem.values.fill(f32::MAX);
    assert!(analyze_drainage(&dem.as_view(), None, &cfg).is_err());
}

#[test]
fn wet_front_conserves_each_shared_transfer() {
    let mut dem = crater_basin_dem(3, 3, 1.0);
    dem.values.fill(0.0);
    let mut init = vec![0.0; 9];
    init[4] = 1.0;
    for (steps, boundary) in [
        (1, BoundaryMode::ClosedReflective),
        (100, BoundaryMode::ClosedReflective),
        (100, BoundaryMode::OpenOutflow),
    ] {
        let r = simulate_swe(
            &dem.as_view(),
            &SweConfig {
                boundary,
                max_steps: steps,
                initial_depth_m: Some(init.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!((r.total_final_m3 + r.total_outflow_m3 - 1.0).abs() < 1e-10);
        if steps == 1 {
            for j in [1, 3, 5, 7] {
                assert_eq!(r.depth_m[j], 0.25);
            }
        }
    }
}

#[test]
fn ponded_infiltration_integrates_declining_capacity() {
    let dem = crater_basin_dem(1, 1, 1.0);
    let r = simulate_swe(
        &dem.as_view(),
        &SweConfig {
            duration_s: 0.1,
            initial_depth_m: Some(vec![0.5]),
            green_ampt: Some(GreenAmptParams {
                suction_head_m: 0.2,
                moisture_deficit: 0.5,
                ks_mm_h: 36.0,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let f = r.total_infiltrated_m3;
    assert!((f - 0.1 * (f / 0.1).ln_1p() - 1e-6).abs() < 1e-14);
    assert!((r.total_final_m3 + f - 0.5).abs() < 1e-12);
}

#[test]
fn reject_nonfinite_water_and_wave_directions() {
    let dem = crater_basin_dem(1, 1, 1.0);
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(simulate_swe(
            &dem.as_view(),
            &SweConfig {
                initial_depth_m: Some(vec![v]),
                ..Default::default()
            }
        )
        .is_err());
        assert!(bake_eikonal_shoal(
            &dem.as_view(),
            0.0,
            &EikonalConfig {
                wave_dir: [1.0, v as f32],
                ..Default::default()
            }
        )
        .is_err());
    }
}

#[test]
fn oversized_solver_grids_fail_before_allocating() {
    let dem = crater_basin_dem(1, 1, 1.0);
    let grid = GridView {
        width: MAX_SOLVER_CELLS as u32 + 1,
        ..dem.as_view()
    };
    assert_eq!(grid.validate(), Err(HydroError::AllocationLimit));
    assert!(extract_river_splines(&[], &[], usize::MAX, 2).is_empty());
}

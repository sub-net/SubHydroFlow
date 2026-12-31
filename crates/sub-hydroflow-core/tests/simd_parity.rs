use sub_hydroflow_core::*;
#[test]
fn priority_flood_matches_serial_bits_across_seams() {
    for (w, h, side) in [(73, 59, 8), (33, 33, 16), (88, 19, 17), (13, 81, 8)] {
        let mut dem = synthetic::crater_basin_dem(w, h, 1.0);
        let mut mask = vec![false; dem.values.len()];
        for case in 0..3 {
            if case == 1 {
                for (i, z) in dem.values.iter_mut().enumerate() {
                    *z = (((i * 7919) ^ (i * 29)) % 31) as f32 - 21.0;
                    if i % 197 == 0 {
                        *z = f32::from_bits(0x7fc00042);
                    }
                }
                mask[3 * w as usize + 4] = true;
            }
            if case == 2 {
                dem.values.fill(-0.0);
                dem.values[17] = 0.0;
            }
            let solve = |tile_size| {
                analyze_drainage(
                    &dem.as_view(),
                    Some(&mask),
                    &DrainageConfig {
                        tile_size,
                        compute_dinf: false,
                        ..Default::default()
                    },
                )
                .unwrap()
            };
            let a = solve(0);
            let b = solve(side);
            assert_eq!(a.d8_dir, b.d8_dir);
            for (i, (a, b)) in a.filled.iter().zip(b.filled).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{w} {case} {i}");
            }
        }
    }
}

#[test]
fn wet_front_crosses_reconstruction_tile_with_nodata_and_rain() {
    let mut dem = synthetic::bumpy_lake_dem(267, 7, 1.0);
    dem.values[256 + 267] = f32::NAN;
    let init = dem
        .values
        .iter()
        .enumerate()
        .map(|(i, _)| if i % 267 <= 255 { 0.75 } else { 0.0 })
        .collect();
    let result = simulate_swe(
        &dem.as_view(),
        &SweConfig {
            duration_s: 1.0,
            boundary: BoundaryMode::ClosedReflective,
            rainfall_mm_h: 15.0,
            infiltration_mm_h: 5.0,
            initial_depth_m: Some(init),
            ..Default::default()
        },
    )
    .unwrap();
    let budget = result.total_initial_m3 + result.total_rainfall_m3 - result.total_infiltrated_m3;
    assert!((result.total_final_m3 - budget).abs() <= 1e-6);
    assert!(result.depth_m[256 + 267].is_nan());
    assert!(result.depth_m[256 + 267 * 4] > 0.01);
}

#[test]
fn shared_donor_at_tile_and_band_corner() {
    // One donor touches both the eastern tile and southern worker band.
    let w = 137;
    let h = 67;
    let mut dem = synthetic::bumpy_lake_dem(w as u32, h as u32, 1.);
    dem.values.fill(0.);
    let i = 15 * w + 127;
    let mut init = vec![0.; w * h];
    init[i] = 1.;
    let r = simulate_swe(
        &dem.as_view(),
        &SweConfig {
            initial_depth_m: Some(init),
            boundary: BoundaryMode::ClosedReflective,
            max_steps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.depth_m[i] < 1e-12);
    for j in [i - 1, i + 1, i - w, i + w] {
        assert_eq!(r.depth_m[j], 0.25);
    }
    assert!(r.vel_x_ms[i - 1] < 0. && r.vel_x_ms[i + 1] > 0.);
    assert!(r.vel_y_ms[i - w] < 0. && r.vel_y_ms[i + w] > 0.);
    assert!((r.total_final_m3 - 1.).abs() < 1e-12);
}

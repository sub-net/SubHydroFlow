# SubHydroFlow

`SubHydroFlow` is a pure-Rust `#![no_std]` + `alloc` library for terrain hydrology, second-order shallow-water overland flow, topographic solar microclimate, steady river flowmaps, and Eikonal wave shoaling.

## Features

- **Priority-Flood depression filling** with monotone `f32` keys, plain-queue interior filling (`O(m lg m)`), optional epsilon lifting, and tiled parallel merging.
- **D8 and D-infinity flow routing**, Horn slope and aspect, Kahn topological accumulation, Topographic Wetness Index (`TWI`), and watershed boundaries.
- **Well-balanced MUSCL-Hancock hydrostatic-reconstruction 2D shallow-water solver** with single HLL interface flux, adaptive CFL, semi-implicit Manning friction, rainfall hyetographs, and modified Green-Ampt infiltration.
- **72-azimuth topographic horizon analysis** for sky-view factor (`SVF`), separated clear-sky direct beam and total solar factors, and multiscale cold-air pooling.
- **Depth-weighted Laplace river flowmap (`psi`)** via coarse-to-fine multigrid Red-Black SOR, Zhang-Suen centerline extraction, and `RGBA16F` output.
- **Eikonal wave shoaling** solving finite-depth Airy dispersion with 4-direction Gauss-Seidel Fast Sweeping into `RGBA16F`.
- **Zero-copy `SGP1` tile metadata interop** and little-endian `SHF1` container encoding with CRC32C header and payload checks.
- **Portable GPU backend (`sub-hydroflow-wgpu`)** validated under `naga::valid::Capabilities::empty()`.
- **C99 FFI (`libsub_hydroflow.so.0`)**, **`wasm-bindgen` bindings**, and **`sub-hydroflow` CLI**.

## Execution and limits

Rust 1.89 or newer is required for stable AVX-512 intrinsics. The CLI enables
`std`, `simd` and Rayon by default. On x86-64 we dispatch row kernels to
AVX-512F, AVX2, SSE4.1 or SSE2. The SWE predictor, HLL fluxes, donor
limiter and CFL calculation use eight, four or two f64 lanes on AVX-512F,
AVX2 or SSE2 respectively. NEON and WASM SIMD128 use two f64 lanes.
CRC32C uses SSE4.2 with PCLMULQDQ or AVX-512 VPCLMULQDQ folding on long
inputs, and the CRC extension on AArch64. Binary16 packing uses AVX2/F16C
or AVX-512F/BW/VL with GFNI to preserve signed canonical NaNs. Bare-metal builds
select features at compile time. AArch64 NEON and wasm32 SIMD128 accelerate
the same row operations. Disable `simd` for the unsafe-free scalar core.

In-memory grid operations accept up to 4,194,304 cells. SHF1 retains its
independent 268,435,456-cell and 2 GiB payload limits. Raw layers contain
one complete raster per frame. The decoded payload borrows the input.
Tiled Priority-Flood merges catchments through minimum saddle heights.
A positive epsilon requires the serial height queue because the rise
depends on the path length.

For WebGPU, await `GpuContext::compute_horizon_svf_grid_async` or
`GpuContext::swe_step`. The latter advances one uniform-grid CFL step
with constant rain and infiltration. The CPU solver handles adaptive
timesteps, subgrid areas and Green-Ampt infiltration.

## Verification and timing

Run `sub-hydroflow bench --json --original` for the five original workloads.
Omit `--original` to include a moving wet front, nodata, tiled 512 and 1024
grids, CRC32C and half-float packing. The original SWE case starts at rest.
The wet-front case starts with a half-filled closed channel. Both run all
200 steps on the full 2D grid. We stream 128-column tiles with three halo
cells on each side so neighbouring donors see the same fluxes. With Rayon,
large grids split into row bands and combine water budgets in band order.

Parity tests require identical CRCs, filled elevation bits and row results.
SWE tests compare depth and both velocity fields against the scalar
solver across tile and row-band boundaries. GPU tests compare f32 SVF
within 2e-6 and single-step depth and discharge within 2e-5 using an
available software adapter.

## License

Source-available under the **MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`)**. See [`LICENSE`](LICENSE).

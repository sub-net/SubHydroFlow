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

## License

Source-available under the **MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`)**. See [`LICENSE`](LICENSE).

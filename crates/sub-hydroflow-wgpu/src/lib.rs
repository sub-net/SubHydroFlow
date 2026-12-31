//! Portable baseline `wgpu` WGSL compute backend for `SubHydroFlow`.
//!
//! Every shader validates strictly under `naga::valid::Capabilities::empty()`
//! (no `f64`, no subgroups, no storage texture atomics, `<= 5` storage buffers).

#![forbid(unsafe_code)]

use std::fmt;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const SWE_RECONSTRUCT_PREDICT_WGSL: &str = include_str!("shaders/swe_reconstruct_predict.wgsl");
pub const SWE_FLUX_UPDATE_WGSL: &str = include_str!("shaders/swe_flux_update.wgsl");
pub const SWE_FRICTION_INFIL_WGSL: &str = include_str!("shaders/swe_friction_infil.wgsl");
pub const HORIZON_SVF_72_WGSL: &str = include_str!("shaders/horizon_svf_72.wgsl");
pub const RIVER_RB_SOR_WGSL: &str = include_str!("shaders/river_rb_sor.wgsl");

/// All bundled WGSL compute modules `(filename, source)`.
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("swe_reconstruct_predict.wgsl", SWE_RECONSTRUCT_PREDICT_WGSL),
    ("swe_flux_update.wgsl", SWE_FLUX_UPDATE_WGSL),
    ("swe_friction_infil.wgsl", SWE_FRICTION_INFIL_WGSL),
    ("horizon_svf_72.wgsl", HORIZON_SVF_72_WGSL),
    ("river_rb_sor.wgsl", RIVER_RB_SOR_WGSL),
];

/// Error returned by [`GpuContext`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WgpuError {
    NoAdapter,
    DeviceRequest(String),
    InvalidInput(&'static str),
    ReadbackFailed(&'static str),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => f.write_str("no compatible wgpu adapter found"),
            Self::DeviceRequest(e) => write!(f, "wgpu device request failed: {e}"),
            Self::InvalidInput(m) => f.write_str(m),
            Self::ReadbackFailed(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for WgpuError {}

use sub_hydroflow_core::{BoundaryMode, GridView, GRAVITY, H_DRY, NUM_AZIMUTHS};
#[derive(Clone, Copy, Debug)]
pub struct SweStep {
    pub dt_s: f32,
    pub boundary: BoundaryMode,
    pub manning_n: f32,
    pub rain_ms: f32,
    pub infiltration_ms: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SweParams {
    dims: [u32; 4],
    constants: [f32; 4],
    extra: [f32; 4],
}
/// Reusable `wgpu` device and queue handle.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: String,
}

impl GpuContext {
    /// Request a default hardware or software adapter asynchronously.
    pub async fn new_async() -> Result<Self, WgpuError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: cfg!(test),
            })
            .await
            .ok_or(WgpuError::NoAdapter)?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sub-hydroflow-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| WgpuError::DeviceRequest(e.to_string()))?;
        Ok(Self {
            device,
            queue,
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, WgpuError> {
        pollster::block_on(Self::new_async())
    }

    fn input(&self, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: data,
                usage,
            })
    }
    fn scratch(&self, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }
    fn check(&self, dem: &GridView<'_>, stride: u64) -> Result<(), WgpuError> {
        dem.validate()
            .map_err(|_| WgpuError::InvalidInput("invalid grid"))?;
        let limits = self.device.limits();
        if dem.width.max(dem.height).div_ceil(8) > limits.max_compute_workgroups_per_dimension
            || stride * dem.values.len() as u64 > u64::from(limits.max_storage_buffer_binding_size)
        {
            return Err(WgpuError::InvalidInput("grid exceeds GPU limits"));
        }
        Ok(())
    }
    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dem: &GridView<'_>,
        src: &str,
        entry: &str,
        buffers: &[&wgpu::Buffer],
    ) {
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(dem.width.div_ceil(8), dem.height.div_ceil(8), 1);
    }
    async fn read<T: Pod>(
        &self,
        mut encoder: wgpu::CommandEncoder,
        out: &wgpu::Buffer,
    ) -> Result<Vec<T>, WgpuError> {
        use std::{
            sync::{Arc, Mutex},
            task::{Poll, Waker},
        };
        let stage = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(out, 0, &stage, 0, out.size());
        self.queue.submit(Some(encoder.finish()));
        let slice = stage.slice(..);
        let state = Arc::new(Mutex::new((None, None::<Waker>)));
        let callback = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let wake = {
                let mut pair = callback.lock().unwrap();
                pair.0 = Some(res);
                pair.1.take()
            };
            if let Some(w) = wake {
                w.wake();
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        // Browser WebGPU drives callbacks on the event loop. Never block its thread.
        std::future::poll_fn(|cx| {
            let mut pair = state.lock().unwrap();
            if let Some(res) = pair.0.take() {
                Poll::Ready(res)
            } else {
                pair.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
        .map_err(|_| WgpuError::ReadbackFailed("map_async failed"))?;
        let result = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        stage.unmap();
        Ok(result)
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_horizon_svf_grid(
        &self,
        dem: &GridView<'_>,
        max_horizon_m: f32,
    ) -> Result<Vec<f32>, WgpuError> {
        pollster::block_on(self.compute_horizon_svf_grid_async(dem, max_horizon_m))
    }
    pub async fn compute_horizon_svf_grid_async(
        &self,
        dem: &GridView<'_>,
        max_horizon_m: f32,
    ) -> Result<Vec<f32>, WgpuError> {
        self.check(dem, 4)?;
        if !max_horizon_m.is_finite() || max_horizon_m <= 0.0 {
            return Err(WgpuError::InvalidInput("invalid horizon"));
        }
        let rays = sub_hydroflow_core::microclimate::horizon_rays(
            dem.cell_size_x_m.into(),
            dem.cell_size_y_m.into(),
            max_horizon_m.into(),
        );
        let mut steps = Vec::new();
        for ray in rays {
            for (dc, dr, inv) in ray {
                steps.push([dc as i32, dr as i32, inv.to_bits() as i32, 0]);
            }
            steps.push([0; 4]);
        }
        let params = self.input(
            bytemuck::cast_slice(&[dem.width, dem.height, NUM_AZIMUTHS as u32, dem.nodata_bits]),
            wgpu::BufferUsages::UNIFORM,
        );
        let heights = self.input(
            bytemuck::cast_slice(dem.values),
            wgpu::BufferUsages::STORAGE,
        );
        let table = self.input(bytemuck::cast_slice(&steps), wgpu::BufferUsages::STORAGE);
        let out = self.scratch(heights.size());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.dispatch(
            &mut encoder,
            dem,
            HORIZON_SVF_72_WGSL,
            "main",
            &[&params, &heights, &out, &table],
        );
        self.read(encoder, &out).await
    }
    /// Advance (depth, east discharge, south discharge, cumulative infiltration).
    /// Caller supplies a CFL-safe timestep. Nodata state is left untouched.
    pub async fn swe_step(
        &self,
        dem: &GridView<'_>,
        state: &[[f32; 4]],
        step: SweStep,
    ) -> Result<Vec<[f32; 4]>, WgpuError> {
        self.check(dem, 64)?;
        if state.len() != dem.values.len()
            || !step.dt_s.is_finite()
            || step.dt_s <= 0.0
            || [step.rain_ms, step.infiltration_ms, step.manning_n]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || state
                .iter()
                .enumerate()
                .any(|(i, s)| dem.is_valid(i) && (s[0] < 0.0 || s.iter().any(|v| !v.is_finite())))
        {
            return Err(WgpuError::InvalidInput("invalid SWE step"));
        }
        let params = SweParams {
            dims: [dem.width, dem.height, step.boundary as u32, dem.nodata_bits],
            constants: [
                dem.cell_size_x_m,
                dem.cell_size_y_m,
                step.dt_s,
                GRAVITY as f32,
            ],
            extra: [
                H_DRY as f32,
                step.manning_n,
                step.rain_ms,
                step.infiltration_ms,
            ],
        };
        let p = self.input(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
        let z = self.input(
            bytemuck::cast_slice(dem.values),
            wgpu::BufferUsages::STORAGE,
        );
        let input = self.input(bytemuck::cast_slice(state), wgpu::BufferUsages::STORAGE);
        let faces = self.scratch(4 * input.size());
        let limit = self.scratch(z.size());
        let out = self.scratch(input.size());
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.dispatch(
            &mut enc,
            dem,
            SWE_RECONSTRUCT_PREDICT_WGSL,
            "main",
            &[&p, &z, &input, &faces],
        );
        self.dispatch(
            &mut enc,
            dem,
            SWE_FLUX_UPDATE_WGSL,
            "limiter",
            &[&p, &z, &input, &faces, &limit],
        );
        self.dispatch(
            &mut enc,
            dem,
            SWE_FLUX_UPDATE_WGSL,
            "main",
            &[&p, &z, &input, &faces, &limit, &out],
        );
        self.dispatch(
            &mut enc,
            dem,
            SWE_FRICTION_INFIL_WGSL,
            "main",
            &[&p, &out, &z],
        );
        self.read(enc, &out).await
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_wgsl_shaders_validate_under_empty_capabilities() {
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        for &(name, src) in SHADER_MODULES {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
                panic!("WGSL parse failed for {name}: {}", e.emit_to_string(src))
            });
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_matches_cpu_for_nodata_rays_and_swe_faces() {
        use sub_hydroflow_core::*;
        let ctx = match GpuContext::new() {
            Err(WgpuError::NoAdapter) => {
                eprintln!("no GPU adapter");
                return;
            }
            other => other.unwrap(),
        };
        eprintln!("testing {}", ctx.adapter_name);
        let mut dem = synthetic::bumpy_lake_dem(13, 9, 1.0);
        dem.cell_size_y_m = 1.5;
        dem.nodata_bits = (-9999f32).to_bits();
        dem.values[4] = -9999.0;
        dem.values[31] = f32::NAN;
        dem.values[60] = f32::INFINITY;
        for (i, z) in [(1, 5.0), (52, 8.0), (89, 10.0)] {
            dem.values[i] = z;
        }
        let view = dem.as_view();
        let cpu = analyze_microclimate(&view, &MicroclimateConfig::default()).unwrap();
        let gpu = ctx
            .compute_horizon_svf_grid(&view, DEFAULT_MAX_HORIZON_M as f32)
            .unwrap();
        for (i, v) in gpu.iter().enumerate() {
            if view.is_valid(i) {
                assert!((v - cpu.svf[i]).abs() < 2e-6, "{i}: {v} vs {}", cpu.svf[i]);
            } else {
                assert!(v.is_nan());
            }
        }
        for case in 0..3 {
            if case == 2 {
                dem.values.fill(0.0);
                dem.cell_size_y_m = 1.0;
            }
            let view = dem.as_view();
            let state: Vec<_> = dem
                .values
                .iter()
                .enumerate()
                .map(|(i, &z)| {
                    let h = match case {
                        0 => {
                            if view.is_valid(i) {
                                12.0 - z
                            } else {
                                0.0
                            }
                        }
                        1 => 0.2 + 0.03 * (i % 13) as f32 + 0.1 * (i / 13) as f32,
                        _ => f32::from(i == 58),
                    };
                    [h, 0.0, 0.0, 0.0]
                })
                .collect();
            let cfg = SweConfig {
                initial_depth_m: Some(state.iter().map(|s| f64::from(s[0])).collect()),
                boundary: BoundaryMode::ClosedReflective,
                max_steps: 1,
                manning_n: 0.0,
                ..Default::default()
            };
            let cpu = simulate_swe(&view, &cfg).unwrap();
            let step = SweStep {
                dt_s: cpu.simulated_s as f32,
                boundary: cfg.boundary,
                manning_n: 0.0,
                rain_ms: 0.0,
                infiltration_ms: 0.0,
            };
            let gpu = pollster::block_on(ctx.swe_step(&view, &state, step)).unwrap();
            for (i, s) in gpu.iter().enumerate() {
                if !view.is_valid(i) {
                    continue;
                }
                let h = cpu.depth_m[i];
                for (a, b) in s.iter().zip([h, h * cpu.vel_x_ms[i], h * cpu.vel_y_ms[i]]) {
                    assert!((a - b).abs() < 2e-5, "case {case}, cell {i}: {a} vs {b}");
                }
            }
        }
    }
}

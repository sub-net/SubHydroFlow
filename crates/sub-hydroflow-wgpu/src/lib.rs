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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HorizonParams {
    dims: [u32; 4],
    scales: [f32; 4],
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
                force_fallback_adapter: false,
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

    /// Execute `horizon_svf_72.wgsl` directly on a [`sub_hydroflow_core::GridView`].
    pub fn compute_horizon_svf_grid(
        &self,
        dem: &sub_hydroflow_core::GridView<'_>,
        max_horizon_m: f32,
    ) -> Result<Vec<f32>, WgpuError> {
        dem.validate()
            .map_err(|_| WgpuError::InvalidInput("invalid GridView"))?;
        self.compute_horizon_svf(
            dem.values,
            dem.width,
            dem.height,
            dem.cell_size_x_m,
            dem.cell_size_y_m,
            max_horizon_m,
        )
    }

    /// Execute the portable `horizon_svf_72.wgsl` compute pass and read back `SVF` values.
    pub fn compute_horizon_svf(
        &self,
        dem: &[f32],
        width: u32,
        height: u32,
        cell_x: f32,
        cell_y: f32,
        max_horizon_m: f32,
    ) -> Result<Vec<f32>, WgpuError> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .ok_or(WgpuError::InvalidInput("grid dimension overflow"))?;
        if len == 0 || dem.len() != len {
            return Err(WgpuError::InvalidInput("dem length mismatch"));
        }
        let params = HorizonParams {
            dims: [width, height, 72, 24],
            scales: [cell_x, cell_y, max_horizon_m, 0.0],
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("horizon-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let dem_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("horizon-dem"),
                contents: bytemuck::cast_slice(dem),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_bytes = (len * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("horizon-svf-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stage_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("horizon-svf-stage"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("horizon_svf_72"),
                source: wgpu::ShaderSource::Wgsl(HORIZON_SVF_72_WGSL.into()),
            });
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("horizon-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("horizon-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dem_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let pl = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("horizon-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("horizon-pipe"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("horizon-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("horizon-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = stage_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| WgpuError::ReadbackFailed("channel dropped"))?
            .map_err(|_| WgpuError::ReadbackFailed("map_async failed"))?;
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        stage_buf.unmap();
        Ok(out)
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
}

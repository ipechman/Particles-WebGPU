//! Shared compute pipelines for interactive Vulkan/D3D12 and offline rendering.

mod buffers;
mod readback;
mod session;
pub use buffers::Size;
pub use session::{Band, Session};
mod params;
#[cfg(test)]
mod tests;

use anyhow::{Result, bail};
use std::sync::Arc;
use wgpu::*;

const SOURCE: &str = concat!(
    include_str!("../../shaders/points.wgsl"),
    "\n",
    include_str!("../../shaders/light.wgsl"),
    "\n",
    include_str!("../../shaders/post.wgsl")
);

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
pub enum Backend {
    #[default]
    Auto,
    Vulkan,
    Dx12,
}
impl Backend {
    pub fn flags(self) -> Backends {
        match self {
            Backend::Auto => Backends::VULKAN | Backends::DX12,
            Backend::Vulkan => Backends::VULKAN,
            Backend::Dx12 => Backends::DX12,
        }
    }
}

/// Prefer the discrete GPU. For two backends of the same device class,
/// use D3D12 on Windows while retaining the Vulkan fallback.
pub fn select_adapter(
    adapters: &[Adapter],
    surface: Option<&Surface<'_>>,
) -> Result<Adapter, String> {
    adapters
        .iter()
        .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .max_by_key(|a| {
            let info = a.get_info();
            let class = match info.device_type {
                DeviceType::DiscreteGpu => 4,
                DeviceType::IntegratedGpu => 3,
                DeviceType::VirtualGpu => 2,
                DeviceType::Other => 1,
                DeviceType::Cpu => 0,
            };
            (class, info.backend == wgpu::Backend::Dx12)
        })
        .cloned()
        .ok_or_else(|| "No compatible DirectX 12 or Vulkan adapter".to_string())
}

pub fn descriptor(adapter: &Adapter) -> DeviceDescriptor<'static> {
    let available = adapter.limits();
    DeviceDescriptor {
        label: Some("Particles"),
        required_features: adapter.features() & Features::TIMESTAMP_QUERY,
        required_limits: Limits {
            max_buffer_size: available.max_buffer_size.min(1 << 30),
            max_storage_buffer_binding_size: available.max_storage_buffer_binding_size.min(1 << 30),
            max_texture_dimension_2d: available.max_texture_dimension_2d.min(16384),
            ..Default::default()
        },
        ..Default::default()
    }
}

#[derive(Clone)]
pub struct Gpu {
    pub device: Device,
    pub queue: Queue,
    pub name: String,
    kernels: Arc<Kernels>,
}

struct Kernels {
    sample: ComputePipeline,
    gaps: ComputePipeline,
    reserve: ComputePipeline,
    fill: ComputePipeline,
    shade: ComputePipeline,
    display: ComputePipeline,
    export: ComputePipeline,
}

impl Gpu {
    pub fn headless(backend: Backend) -> Result<Self> {
        let instance = Instance::new(InstanceDescriptor {
            backends: backend.flags(),
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(backend.flags()));
        let adapter = select_adapter(&adapters, None).map_err(anyhow::Error::msg)?;
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor(&adapter)))?;
        Self::new(&adapter, device, queue)
    }

    pub fn new(adapter: &Adapter, device: Device, queue: Queue) -> Result<Self> {
        let info = adapter.get_info();
        let name = format!("{} · {:?}", info.name, info.backend);
        let scope = device.push_error_scope(ErrorFilter::Validation);
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Fractal compute"),
            source: ShaderSource::Wgsl(SOURCE.into()),
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            bail!("{error}");
        }
        let scope = device.push_error_scope(ErrorFilter::Validation);
        let kernel = |entry| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let kernels = Arc::new(Kernels {
            sample: kernel("sample_points"),
            gaps: kernel("measure_gaps"),
            reserve: kernel("reserve_bricks"),
            fill: kernel("fill_bricks"),
            shade: kernel("shade"),
            display: kernel("display"),
            export: kernel("export_image"),
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            bail!("{error}");
        }
        Ok(Self {
            device,
            queue,
            name,
            kernels,
        })
    }

    pub fn wait(&self, submission: Option<SubmissionIndex>) -> Result<()> {
        self.device.poll(PollType::Wait {
            submission_index: submission,
            timeout: Some(std::time::Duration::from_secs(60)),
        })?;
        Ok(())
    }

    pub fn max_binding(&self) -> u64 {
        let lim = self.device.limits();
        lim.max_buffer_size.min(lim.max_storage_buffer_binding_size)
    }
}

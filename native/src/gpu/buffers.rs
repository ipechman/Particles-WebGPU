use super::{Gpu, params::Params};
use crate::settings::*;
use anyhow::{Result, ensure};
use wgpu::{BufferUsages as U, TextureUsages as T, *};

/// Only depth needs the entire output resolution. The offline shading,
/// path history, post and readback allocations are bounded to one band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub image: [u32; 2],
    pub rows: u32,
    pub grid: u32,
    pub chains: u32,
    pub offline: bool,
}

impl Size {
    pub fn preview(image: [u32; 2], s: &Sampling) -> Self {
        Self {
            image,
            rows: image[1],
            grid: s.grid,
            chains: s.chains,
            offline: false,
        }
    }
    pub fn export(image: [u32; 2], rows: u32, s: &Sampling) -> Self {
        Self {
            rows,
            offline: true,
            ..Self::preview(image, s)
        }
    }
    pub fn validate(&self, g: &Gpu) -> Result<()> {
        let [w, h] = self.image;
        let lim = g.device.limits().max_texture_dimension_2d.min(MAX_DIM);
        ensure!(
            (1..=lim).contains(&w)
                && (1..=MAX_DIM).contains(&h)
                && (1..=h.min(lim)).contains(&self.rows),
            "Requested image exceeds the adapter dimensions ({lim})"
        );
        let bytes = u64::from(w) * u64::from(h) * 4;
        ensure!(
            bytes <= g.max_binding(),
            "Depth requires {} MiB. Adapter allows {} MiB",
            bytes >> 20,
            g.max_binding() >> 20
        );
        ensure!(
            u64::from(w) * u64::from(self.rows) * 20 <= g.max_binding(),
            "Lighting history exceeds the adapter limit. Use a smaller viewport or a banded export"
        );
        ensure!(
            matches!(self.grid, 128 | 256 | 512 | 1024)
                && (GROUP..=MAX_CHAINS).contains(&self.chains),
            "Invalid allocation dimensions"
        );
        Ok(())
    }
    pub fn brick_count(&self) -> u32 {
        if self.grid <= 256 {
            0
        } else {
            (self.grid / 8).pow(3)
        }
    }
    fn bit_bytes(&self) -> u64 {
        if self.grid <= 256 {
            u64::from(self.grid).pow(3) / 8
        } else {
            u64::from(self.brick_count()).min(1 << 20) * 64
        }
    }
}

pub(super) struct Buffers {
    pub size: Size,
    pub uniform: Buffer,
    pub frames: Buffer,
    pub schedule: Buffer,
    pub depth: Buffer,
    pub bits: Buffer,
    pub pages: Buffer,
    pub coarse: Buffer,
    pub texture: Texture,
    pub view: TextureView,
    pub sample: BindGroup,
    pub gaps: BindGroup,
    pub reserve: BindGroup,
    pub fill: BindGroup,
    pub shade: BindGroup,
    pub post: BindGroup,
}

impl Buffers {
    pub fn new(g: &Gpu, size: Size) -> Result<Self> {
        size.validate(g)?;
        let d = &g.device;
        let k = &g.kernels;
        let [w, h] = size.image;
        let create = |label, size, usage| {
            d.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let upload = U::STORAGE | U::COPY_DST;
        let uniform = create(
            "Frame constants",
            size_of::<Params>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let frames = create("Local frames", MAX_LEAVES as u64 * 48, upload);
        let schedule = create(
            "Branch schedule",
            u64::from(size.chains.div_ceil(RUN)) * 4,
            upload,
        );
        let cloud = create("Packed chains", u64::from(size.chains) * 12, U::STORAGE);
        let depth = create(
            "Nearest hit",
            u64::from(w) * u64::from(h) * 4,
            upload | U::COPY_SRC,
        );
        let bits = create("Occupancy pool", size.bit_bytes(), upload);
        let pages = create(
            "Brick table",
            u64::from(size.brick_count() + 1) * 4,
            upload | U::COPY_SRC,
        );
        let coarse = create("Broad occupancy", 128 * 128 * 128 / 8, upload);
        let scores = create("Gap feedback", MAX_LEAVES as u64 * 4, U::STORAGE);
        let history = create(
            "Diffuse history",
            u64::from(w) * u64::from(size.rows) * 20,
            U::STORAGE,
        );
        let texture = |label, format, usage| {
            d.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width: w,
                    height: size.rows,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let shaded = texture(
            "Linear light",
            TextureFormat::Rgba16Float,
            T::STORAGE_BINDING | T::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let fmt = if size.offline {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8Unorm
        };
        let texture = texture(
            "Composite",
            fmt,
            T::STORAGE_BINDING | T::TEXTURE_BINDING | T::COPY_SRC,
        );
        let view = texture.create_view(&Default::default());
        let resources = [
            &uniform, &cloud, &frames, &schedule, &depth, &pages, &bits, &scores, &history,
        ];
        let bind = |name, p: &ComputePipeline, ids: &[u32]| {
            let entries = ids
                .iter()
                .map(|&binding| BindGroupEntry {
                    binding,
                    resource: match binding {
                        9 | 10 => BindingResource::TextureView(&shaded),
                        11 | 12 => BindingResource::TextureView(&view),
                        13 => coarse.as_entire_binding(),
                        _ => resources[binding as usize].as_entire_binding(),
                    },
                })
                .collect::<Vec<_>>();
            d.create_bind_group(&BindGroupDescriptor {
                label: Some(name),
                layout: &p.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let sample = bind(
            "Generate and project",
            &k.sample,
            &[0, 1, 2, 3, 4, 5, 6, 7, 13],
        );
        let gaps = bind("Pilot", &k.gaps, &[0, 1, 2, 4, 7]);
        let reserve = bind("Allocate", &k.reserve, &[5]);
        let fill = bind("Voxelize", &k.fill, &[0, 1, 2, 3, 5, 6, 7]);
        let shade = bind("Shade", &k.shade, &[0, 4, 5, 6, 8, 9, 13]);
        let post = if size.offline {
            bind("HDR", &k.export, &[0, 10, 12])
        } else {
            bind("Preview", &k.display, &[0, 10, 11])
        };
        Ok(Self {
            size,
            uniform,
            frames,
            schedule,
            depth,
            bits,
            pages,
            coarse,
            texture,
            view,
            sample,
            gaps,
            reserve,
            fill,
            shade,
            post,
        })
    }
}

use super::Session;
use anyhow::{Result, ensure};
use half::f16;
use rayon::prelude::*;
use wgpu::*;

impl Session {
    fn read<T>(
        &self,
        bytes: u64,
        copy: impl FnOnce(&mut CommandEncoder, &Buffer),
        decode: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        let gpu = &self.gpu;
        let staging = gpu.device.create_buffer(&BufferDescriptor {
            label: Some("Readback"),
            size: bytes,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        copy(&mut encoder, &staging);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        encoder.map_buffer_on_submit(&staging, MapMode::Read, .., move |status| {
            let _ = tx.send(status);
        });
        gpu.wait(Some(gpu.queue.submit([encoder.finish()])))?;
        rx.recv()??;
        let result = decode(&staging.slice(..).get_mapped_range());
        staging.unmap();
        Ok(result)
    }

    /// Read a small neighborhood only on an explicit user pick. Prefer
    /// the nearest nonempty screen pixel, ignoring bloom and the background.
    pub fn pick(&self, x: u32, y: u32) -> Result<Option<(u32, u32, f64)>> {
        let [w, h] = self.size().image;
        ensure!(x < w && y < h, "Cursor outside viewport");
        let x0 = x.saturating_sub(5);
        let y0 = y.saturating_sub(5);
        let cols = (x + 6).min(w) - x0;
        let rows = (y + 6).min(h) - y0;
        self.read(
            u64::from(cols * rows * 4),
            |enc, b| {
                for j in 0..rows {
                    enc.copy_buffer_to_buffer(
                        &self.buf.depth,
                        u64::from((y0 + j) * w + x0) * 4,
                        b,
                        u64::from(j * cols) * 4,
                        u64::from(cols) * 4,
                    );
                }
            },
            |bytes| {
                bytemuck::cast_slice::<u8, u32>(bytes)
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, d)| d != 0)
                    .map(|(i, d)| {
                        (
                            x0 + i as u32 % cols,
                            y0 + i as u32 / cols,
                            f64::from(f32::from_bits(!d)),
                        )
                    })
                    .min_by_key(|(px, py, _)| x.abs_diff(*px).pow(2) + y.abs_diff(*py).pow(2))
            },
        )
    }

    pub fn coverage(&self) -> Result<u64> {
        let n = self.buf.depth.size();
        self.read(
            n,
            |enc, b| enc.copy_buffer_to_buffer(&self.buf.depth, 0, b, 0, n),
            |data| {
                bytemuck::cast_slice::<u8, u32>(data)
                    .iter()
                    .filter(|&&d| d != 0)
                    .count() as u64
            },
        )
    }

    pub fn bricks(&self) -> Result<(u32, u32)> {
        if self.size().brick_count() == 0 {
            return Ok((0, 0));
        }
        self.read(
            4,
            |enc, b| enc.copy_buffer_to_buffer(&self.buf.pages, 0, b, 0, 4),
            |data| {
                (
                    u32::from_le_bytes(data.try_into().unwrap()),
                    (self.buf.bits.size() / 64) as u32,
                )
            },
        )
    }

    /// Return just the non-overlap rows in a rendered offline band.
    pub fn pixels(&self, skip: u32, rows: u32) -> Result<Vec<[f32; 4]>> {
        let size = self.size();
        ensure!(
            size.offline && rows > 0 && skip.saturating_add(rows) <= size.rows,
            "Invalid readback strip"
        );
        let width = size.image[0];
        let pitch = (width * 8).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        self.read(
            u64::from(pitch) * u64::from(rows),
            |enc, b| {
                enc.copy_texture_to_buffer(
                    TexelCopyTextureInfo {
                        texture: &self.buf.texture,
                        mip_level: 0,
                        origin: Origin3d {
                            x: 0,
                            y: skip,
                            z: 0,
                        },
                        aspect: TextureAspect::All,
                    },
                    TexelCopyBufferInfo {
                        buffer: b,
                        layout: TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(pitch),
                            rows_per_image: None,
                        },
                    },
                    Extent3d {
                        width,
                        height: rows,
                        depth_or_array_layers: 1,
                    },
                );
            },
            |bytes| {
                let mut result = vec![[0.; 4]; (width * rows) as usize];
                result
                    .par_chunks_exact_mut(width as usize)
                    .zip(bytes.par_chunks_exact(pitch as usize))
                    .for_each(|(out, row)| {
                        for (pixel, packed) in out
                            .iter_mut()
                            .zip(bytemuck::cast_slice::<u8, [u16; 4]>(row))
                        {
                            *pixel = packed.map(|v| f16::from_bits(v).to_f32());
                        }
                    });
                result
            },
        )
    }
}

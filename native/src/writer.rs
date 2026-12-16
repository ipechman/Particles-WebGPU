//! Streaming PNG and OpenEXR export. Only complete images reach the requested path.

use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, SyncSender},
    thread::{self, JoinHandle},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use half::f16;
use rayon::prelude::*;
use tempfile::NamedTempFile;

use crate::settings::MAX_DIM;

/// Receives complete rows of linear RGBA, top to bottom. PNG input should already
/// be tone mapped. EXR preserves linear HDR values up to the finite half range.
pub struct ImageWriter {
    path: PathBuf,
    width: usize,
    remaining: usize,
    format: Format,
    worker: Option<Worker>,
}

#[derive(Clone, Copy)]
enum Format {
    Png,
    Exr,
}

struct Worker {
    rows: SyncSender<Vec<u8>>,
    handle: JoinHandle<Result<NamedTempFile>>,
}

impl ImageWriter {
    pub fn new(path: &Path, width: u32, height: u32) -> Result<Self> {
        ensure!(
            (1..=MAX_DIM).contains(&width) && (1..=MAX_DIM).contains(&height),
            "Image dimensions must each be between 1 and {MAX_DIM}"
        );
        let path = std::path::absolute(path)?;
        let format = match path.extension().and_then(|s| s.to_str()) {
            Some(s) if s.eq_ignore_ascii_case("png") => Format::Png,
            Some(s) if s.eq_ignore_ascii_case("exr") => Format::Exr,
            _ => bail!("Use a .png or .exr file extension"),
        };
        ensure!(!path.try_exists()?, "{} already exists", path.display());
        let mut file = NamedTempFile::new_in(path.parent().context("Missing output folder")?)
            .with_context(|| format!("Could not create output beside {}", path.display()))?;

        // Bounded backpressure lets GPU readback and conversion overlap compression
        // without holding an entire export in memory.
        let (rows, rx) = mpsc::sync_channel(4);
        let handle = thread::Builder::new()
            .name("image encoder".into())
            .spawn(move || {
                let mut out = BufWriter::with_capacity(256 * 1024, file.as_file_mut());
                match format {
                    Format::Png => encode_png(&mut out, width, height, rx)?,
                    Format::Exr => encode_exr(&mut out, width, height, rx)?,
                }
                out.flush()?;
                drop(out);
                Ok(file)
            })?;
        Ok(Self {
            path,
            width: width as usize,
            remaining: height as usize,
            format,
            worker: Some(Worker { rows, handle }),
        })
    }

    /// Accepts one or more full rows without padding.
    pub fn write_rows(&mut self, pixels: &[[f32; 4]]) -> Result<()> {
        ensure!(
            !pixels.is_empty() && pixels.len().is_multiple_of(self.width),
            "Expected complete rows of {} pixels",
            self.width
        );
        ensure!(
            pixels.len() / self.width <= self.remaining,
            "Too many image rows"
        );
        let sender = &self.worker.as_ref().context("Encoder stopped")?.rows;
        let format = self.format;
        for batch in pixels.chunks(self.width * 16) {
            let rows: Vec<_> = if batch.len() >= 65536 {
                batch
                    .par_chunks_exact(self.width)
                    .map(|row| format.pack(row))
                    .collect()
            } else {
                batch
                    .chunks_exact(self.width)
                    .map(|row| format.pack(row))
                    .collect()
            };
            for row in rows {
                if sender.send(row).is_err() {
                    self.stop()?;
                    bail!("Encoder stopped before the image was complete");
                }
                self.remaining -= 1;
            }
        }
        Ok(())
    }

    /// Flush and publish without replacing a file created during the render.
    pub fn finish(mut self) -> Result<()> {
        ensure!(self.remaining == 0, "Missing {} image rows", self.remaining);
        let file = self.stop()?;
        file.as_file().sync_all()?;
        file.persist_noclobber(&self.path)
            .map_err(|e| e.error)
            .with_context(|| format!("Could not save {}", self.path.display()))?;
        Ok(())
    }

    fn stop(&mut self) -> Result<NamedTempFile> {
        let worker = self.worker.take().context("Encoder stopped")?;
        drop(worker.rows);
        worker
            .handle
            .join()
            .map_err(|_| anyhow!("Image encoder panicked"))?
    }
}

impl Drop for ImageWriter {
    fn drop(&mut self) {
        // A cancellation must join the worker and remove the temporary file
        // even if the last strip was already sent.
        if self.worker.is_some() {
            let _ = self.stop();
        }
    }
}

impl Format {
    fn pack(self, row: &[[f32; 4]]) -> Vec<u8> {
        match self {
            Self::Png => row
                .iter()
                .flat_map(|&[r, g, b, a]| [srgb(r), srgb(g), srgb(b), (a * 255.0 + 0.5) as u8])
                .collect(),
            Self::Exr => {
                // OpenEXR scanlines store one plane per channel in name order.
                // The exr crate converts native-endian samples on serialization.
                let mut data = Vec::with_capacity(row.len() * 8);
                for channel in (0..4).rev() {
                    for pixel in row {
                        let linear = pixel[channel].clamp(-65504.0, 65504.0);
                        data.extend_from_slice(&f16::from_f32(linear).to_ne_bytes());
                    }
                }
                data
            }
        }
    }
}

fn srgb(linear: f32) -> u8 {
    let encoded = if linear <= 0.0031308 {
        12.92 * linear
    } else if linear >= 1.0 {
        1.0
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    // Rust's float-to-integer cast saturates values outside the display gamut.
    (encoded * 255.0 + 0.5) as u8
}

fn encode_png(out: impl Write, width: u32, height: u32, rows: Receiver<Vec<u8>>) -> Result<()> {
    let mut encoder = png::Encoder::new(out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    // A small LZ search catches repeated spans in sparse point clouds. The
    // stream encoder's ultra-fast mode can otherwise expand full-size exports.
    encoder.set_deflate_compression(png::DeflateCompression::Level(1));
    let mut writer = encoder.write_header()?;
    let mut stream = writer.stream_writer_with_size(64 * 1024)?;
    for row in rows {
        stream.write_all(&row)?;
    }
    stream.finish()?;
    writer.finish()?;
    Ok(())
}

fn encode_exr(
    out: impl Write + std::io::Seek,
    width: u32,
    height: u32,
    rows: Receiver<Vec<u8>>,
) -> Result<()> {
    use exr::{
        block::{self, UncompressedBlock, writer::ChunksWriter},
        meta::{BlockDescription, header::Header},
        prelude::{ChannelDescription, Compression, LineOrder, SampleType},
    };
    let channels = ["A", "B", "G", "R"]
        .into_iter()
        .map(|name| ChannelDescription::named(name, SampleType::F16))
        .collect();
    let size = (width as usize, height as usize);
    let header = Header::new("Particles".into(), size, channels).with_encoding(
        Compression::RLE,
        BlockDescription::ScanLines,
        LineOrder::Increasing,
    );
    let headers = std::iter::once(header).collect();
    block::write(out, headers, true, |meta, writer| {
        // RLE has one row per chunk. The writer verifies that all offsets
        // were filled before replacing the header's placeholder table.
        let mut compressor = writer.sequential_blocks_compressor(&meta);
        for ((n, index), data) in meta.enumerate_ordered_header_block_indices().zip(rows) {
            compressor.compress_block(n, UncompressedBlock { index, data })?;
        }
        Ok(())
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::{self, File},
        io::BufReader,
    };
    use tempfile::tempdir;

    fn read_png(path: &Path) -> Result<Vec<u8>> {
        let mut png = png::Decoder::new(BufReader::new(File::open(path)?)).read_info()?;
        assert_eq!(png.info().srgb, Some(png::SrgbRenderingIntent::Perceptual));
        let mut bytes = vec![0; png.output_buffer_size().unwrap()];
        assert_eq!(png.next_frame(&mut bytes)?.color_type, png::ColorType::Rgba);
        png.finish()?;
        Ok(bytes)
    }

    #[test]
    fn png_encodes_srgb_and_linear_alpha() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("view.PNG");
        let mut writer = ImageWriter::new(&path, 2, 2)?;
        writer.write_rows(&[[0.0031308, 0.5, 0.0, 0.5], [-0.2, 10.0, 1.0, 1.0]])?;
        writer.write_rows(&[[0.25, 0.0, 1.0, 0.0], [1.0, 0.25, 0.0, 0.25]])?;
        assert!(!path.exists());
        writer.finish()?;
        assert_eq!(
            read_png(&path)?,
            [
                10, 188, 0, 128, 0, 255, 255, 255, 137, 0, 255, 0, 255, 137, 0, 64
            ]
        );
        Ok(())
    }

    #[test]
    fn exr_preserves_hdr_and_channel_order() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("view.exr");
        let mut writer = ImageWriter::new(&path, 2, 3)?;
        let mut input = [
            [0.25, 0.5, 2.0, 1.0],
            [-0.25, 64.0, 4000.0, 0.5],
            [12.0, 0.0, 0.125, 1.0],
            [60.0, 1.0, 14.0, 0.75],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 65536.0, 0.0, 1.0],
        ];
        writer.write_rows(&input[..4])?;
        writer.write_rows(&input[4..])?;
        writer.finish()?;
        let image = exr::prelude::read_first_rgba_layer_from_file(
            path,
            |size, _| vec![[0.0; 4]; size.area()],
            |pixels, pos, (r, g, b, a): (f32, f32, f32, f32)| {
                pixels[pos.y() * 2 + pos.x()] = [r, g, b, a];
            },
        )?;
        input[5][1] = 65504.0;
        assert_eq!(image.layer_data.channel_data.pixels, input);
        Ok(())
    }

    #[test]
    fn wide_parallel_strips_are_ordered() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("wide.png");
        let mut writer = ImageWriter::new(&path, 16384, 17)?;
        let pixels: Vec<_> = (0..17)
            .flat_map(|y| std::iter::repeat_n([1.0, 0.0, 0.0, y as f32 / 16.0], 16384))
            .collect();
        writer.write_rows(&pixels)?;
        writer.finish()?;
        let bytes = read_png(&path)?;
        assert_eq!(bytes.len(), pixels.len() * 4);
        for (y, row) in bytes.chunks_exact(16384 * 4).enumerate() {
            let alpha = ((y * 255 + 8) / 16) as u8;
            assert!(row.chunks_exact(4).all(|p| p == [255, 0, 0, alpha]));
        }
        Ok(())
    }

    #[test]
    fn errors_and_cancellation_leave_no_files() -> Result<()> {
        let dir = tempdir()?;
        assert!(ImageWriter::new(&dir.path().join("bad.jpeg"), 2, 2).is_err());
        for name in ["a.exr", "a.png"] {
            let path = dir.path().join(name);
            assert!(ImageWriter::new(&path, 0, 1).is_err());
            assert!(ImageWriter::new(&path, 1, u32::MAX).is_err());
            let mut writer = ImageWriter::new(&path, 2, 2)?;
            assert!(writer.write_rows(&[[0.0; 4]; 1]).is_err());
            assert!(writer.write_rows(&[[0.0; 4]; 6]).is_err());
            writer.write_rows(&[[0.0; 4]; 2])?;
            assert!(writer.finish().is_err());
            let mut writer = ImageWriter::new(&path, 2, 2)?;
            writer.write_rows(&[[0.0; 4]; 4])?;
            drop(writer);
            assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        }
        Ok(())
    }

    #[test]
    fn competing_export_cannot_replace_an_existing_file() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("scene.exr");
        let mut writer = ImageWriter::new(&path, 1, 1)?;
        writer.write_rows(&[[0.0; 4]])?;
        fs::write(&path, b"existing")?;
        assert!(writer.finish().is_err());
        assert!(ImageWriter::new(&path, 1, 1).is_err());
        assert_eq!(fs::read(&path)?, b"existing");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn short_writes_propagate_from_both_codecs() {
        use std::io::Cursor;

        let mut disk = [0; 64];
        let (tx, rx) = mpsc::channel();
        tx.send(vec![0; 8]).unwrap();
        drop(tx);
        assert!(encode_png(Cursor::new(&mut disk[..]), 2, 1, rx).is_err());

        let (tx, rx) = mpsc::channel();
        tx.send(vec![0; 16]).unwrap();
        drop(tx);
        assert!(encode_exr(Cursor::new(&mut disk[..]), 2, 1, rx).is_err());
    }
}

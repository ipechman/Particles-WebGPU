//! Nonblocking per-compute-pass GPU timings. These exclude copies, queue
//! latency and presentation. A busy readback ring drops samples, never frames.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

const SLOTS: usize = 4;
const MAX_PASSES: usize = 16;
const QUERIES: u32 = 2 * MAX_PASSES as u32;
const BYTES: u64 = (QUERIES * wgpu::QUERY_SIZE) as u64;

struct Slot {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readback: wgpu::Buffer,
    names: Vec<&'static str>,
    mapped: Arc<OnceLock<bool>>,
}

impl Slot {
    fn new(device: &wgpu::Device) -> Self {
        use wgpu::BufferUsages as Usage;
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Pass timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERIES,
            }),
            resolved: buffer("Resolved ticks", Usage::QUERY_RESOLVE | Usage::COPY_SRC),
            readback: buffer("Readback ticks", Usage::COPY_DST | Usage::MAP_READ),
            names: Vec::with_capacity(MAX_PASSES),
            mapped: Arc::default(),
        }
    }
}

pub struct Profiler {
    free: Vec<Slot>,
    active: Option<Slot>,
    pending: VecDeque<Slot>,
    ms_per_tick: f64,
}

impl Profiler {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let enabled = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let ms_per_tick = if enabled {
            f64::from(queue.get_timestamp_period()) * 1e-6
        } else {
            0.0
        };
        let count = if ms_per_tick > 0.0 { SLOTS } else { 0 };
        Self {
            free: (0..count).map(|_| Slot::new(device)).collect(),
            active: None,
            pending: VecDeque::with_capacity(count),
            ms_per_tick,
        }
    }

    pub fn begin(&mut self) {
        if self.active.is_none() {
            self.active = self.free.pop();
        }
    }

    /// Use directly as the compute pass descriptor's timestamp_writes.
    pub fn stamp(&mut self, name: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let slot = self.active.as_mut()?;
        if slot.names.len() == MAX_PASSES {
            return None;
        }
        let first = 2 * slot.names.len() as u32;
        slot.names.push(name);
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &slot.queries,
            beginning_of_pass_write_index: Some(first),
            end_of_pass_write_index: Some(first + 1),
        })
    }

    /// Append to the same encoder as the measured passes, before finish().
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(slot) = self.active.take() else {
            return;
        };
        let count = 2 * slot.names.len() as u32;
        if count == 0 {
            self.free.push(slot);
            return;
        }
        let size = u64::from(count * wgpu::QUERY_SIZE);
        encoder.resolve_query_set(&slot.queries, 0..count, &slot.resolved, 0);
        encoder.copy_buffer_to_buffer(&slot.resolved, 0, &slot.readback, 0, size);
        let mapped = Arc::clone(&slot.mapped);
        encoder.map_buffer_on_submit(&slot.readback, wgpu::MapMode::Read, ..size, move |r| {
            let _ = mapped.set(r.is_ok());
        });
        self.pending.push_back(slot);
    }

    /// Call after polling the device. Each returned capture is in milliseconds.
    pub fn poll(&mut self) -> Vec<Vec<(&'static str, f64)>> {
        let mut captures = Vec::new();
        for _ in 0..self.pending.len() {
            let mut slot = self.pending.pop_front().unwrap();
            // The callback owns the only other reference until it runs or
            // is dropped. Reuse the same completion cell without waiting.
            let Some(mapped) = Arc::get_mut(&mut slot.mapped) else {
                self.pending.push_back(slot);
                continue;
            };
            match mapped.take() {
                // If the encoder was dropped without submitting, no map began.
                None => {}
                // Retire a failed mapping. It cannot safely be unmapped or reused.
                Some(false) => continue,
                Some(true) => {
                    let size = 2 * slot.names.len() as u64 * u64::from(wgpu::QUERY_SIZE);
                    let bytes = slot.readback.get_mapped_range(..size);
                    if let Some(sample) = decode(&slot.names, &bytes, self.ms_per_tick) {
                        captures.push(sample);
                    }
                    drop(bytes);
                    slot.readback.unmap();
                }
            }
            slot.names.clear();
            self.free.push(slot);
        }
        captures
    }
}

fn decode(
    names: &[&'static str],
    bytes: &[u8],
    ms_per_tick: f64,
) -> Option<Vec<(&'static str, f64)>> {
    // Subtract before converting to float, since absolute ticks may exceed
    // 2^53. Discard the whole capture on a discontinuity or counter wrap.
    names
        .iter()
        .zip(bytes.chunks_exact(16))
        .map(|(&name, pair)| {
            let [start, end] = bytemuck::pod_read_unaligned::<[u64; 2]>(pair);
            Some((name, end.checked_sub(start)? as f64 * ms_per_tick))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_tick_precision_and_pass_order() {
        let ticks = [u64::MAX - 5, u64::MAX, 1, 3];
        let result = decode(&["a", "b"], bytemuck::bytes_of(&ticks), 0.125);
        assert_eq!(result, Some(vec![("a", 0.625), ("b", 0.25)]));
    }

    #[test]
    fn discards_discontinuous_samples() {
        let ticks = [0_u64, 13, 50, 1];
        assert_eq!(decode(&["a", "b"], bytemuck::bytes_of(&ticks), 1.0), None);
    }
}

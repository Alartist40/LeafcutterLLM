//! Uncached Direct SSD Streaming (`O_DIRECT` / `POSIX_FADV_DONTNEED`) & 128 KiB Range Coalescer.
//!
//! Ported from Magnitude's `seismic/io` streaming discipline so Leafcutter T2 can stream
//! 30B–100B+ GGUFs from NVMe without filling the OS page cache or triggering swap.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// 4 KiB sector alignment required by Linux `O_DIRECT`.
pub const DIRECT_ALIGN: u64 = 4096;
/// Maximum gap (128 KiB) between two adjacent ranges to merge into a single NVMe read.
pub const COALESCE_GAP_BYTES: u64 = 128 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub offset: u64,
    pub len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedSpan {
    pub aligned_offset: u64,
    pub aligned_len: usize,
    pub members: Vec<ByteRange>,
}

/// Sort and merge adjacent byte ranges separated by `<= max_gap` (default 128 KiB)
/// into sector-aligned spans for sequential NVMe throughput.
pub fn coalesce_ranges(mut ranges: Vec<ByteRange>, max_gap: u64) -> Vec<CoalescedSpan> {
    if ranges.is_empty() {
        return Vec::new();
    }
    ranges.sort_by_key(|r| (r.offset, r.len));
    let mut out: Vec<CoalescedSpan> = Vec::new();
    for r in ranges {
        if r.len == 0 {
            continue;
        }
        let aligned_start = (r.offset / DIRECT_ALIGN) * DIRECT_ALIGN;
        let end = r.offset.saturating_add(r.len as u64);
        let aligned_end = ((end + DIRECT_ALIGN - 1) / DIRECT_ALIGN) * DIRECT_ALIGN;
        if let Some(last) = out.last_mut() {
            let last_end = last.aligned_offset.saturating_add(last.aligned_len as u64);
            if aligned_start <= last_end.saturating_add(max_gap) {
                let new_end = last_end.max(aligned_end);
                last.aligned_len = (new_end - last.aligned_offset) as usize;
                last.members.push(r);
                continue;
            }
        }
        out.push(CoalescedSpan {
            aligned_offset: aligned_start,
            aligned_len: (aligned_end - aligned_start) as usize,
            members: vec![r],
        });
    }
    out
}

/// Uncached positional file reader (`O_DIRECT` on Linux with automatic page-cache fallback).
pub struct DirectStreamReader {
    path: PathBuf,
    file: File,
    #[allow(dead_code)]
    direct_mode: bool,
}

impl DirectStreamReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            const O_DIRECT_FLAG: i32 = 0o040000;
            if let Ok(file) = OpenOptions::new().read(true).custom_flags(O_DIRECT_FLAG).open(path) {
                return Ok(Self { path: path.to_path_buf(), file, direct_mode: true });
            }
        }
        let file = OpenOptions::new().read(true).open(path)?;
        Ok(Self { path: path.to_path_buf(), file, direct_mode: false })
    }

    /// Read a coalesced span and scatter into per-range output buffers without polluting OS page cache.
    pub fn read_coalesced(&mut self, span: &CoalescedSpan) -> io::Result<Vec<Vec<u8>>> {
        let min_needed = span
            .members
            .iter()
            .map(|m| (m.offset - span.aligned_offset) as usize + m.len)
            .max()
            .unwrap_or(0);
        let mut aligned_buf = vec![0u8; span.aligned_len];
        let res = self.read_up_to_at(span.aligned_offset, min_needed, &mut aligned_buf);
        if res.is_err() && self.direct_mode {
            // Filesystem or buffer alignment rejected O_DIRECT; reopen buffered and retry.
            self.direct_mode = false;
            self.file = OpenOptions::new().read(true).open(&self.path)?;
            self.read_up_to_at(span.aligned_offset, min_needed, &mut aligned_buf)?;
        } else {
            res?;
        }
        let mut results = Vec::with_capacity(span.members.len());
        for m in &span.members {
            let rel = (m.offset - span.aligned_offset) as usize;
            results.push(aligned_buf[rel..rel + m.len].to_vec());
        }
        if !self.direct_mode {
            self.evict_os_page_cache(span.aligned_offset, span.aligned_len);
        }
        Ok(results)
    }

    /// Explicitly evict read pages from the OS page cache (`POSIX_FADV_DONTNEED` on Linux)
    /// when `O_DIRECT` falls back to buffered mode — prevents AirLLM/Colibri/Kotoba shard streaming from swapping.
    pub fn evict_os_page_cache(&self, offset: u64, len: usize) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                let _ = libc::posix_fadvise(
                    self.file.as_raw_fd(),
                    offset as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (offset, len);
        }
    }

    fn read_up_to_at(&mut self, offset: u64, min_needed: usize, buf: &mut [u8]) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(offset))?;
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = self.file.read(&mut buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled < min_needed {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "EOF during direct stream read"));
        }
        Ok(())
    }
}

/// Multi-volume SSD/RAM shard streamer inspired by Magnitude `seismic-io` & AirLLM/Colibri.
/// Streams block ranges across split `.gguf` or `.safetensors` volumes (LLM, UNet, DiT, VAE, TTS, 3D)
/// with 128 KiB range coalescing and immediate cold-page eviction so oversized multimodal models fit in tight RAM.
pub struct MultiVolumeShardStreamer {
    volumes: Vec<DirectStreamReader>,
    pub total_bytes_streamed: u64,
    pub coalesced_ops: u64,
}

impl MultiVolumeShardStreamer {
    pub fn open_volumes(paths: &[PathBuf]) -> io::Result<Self> {
        let mut volumes = Vec::with_capacity(paths.len());
        for p in paths {
            volumes.push(DirectStreamReader::open(p)?);
        }
        Ok(Self {
            volumes,
            total_bytes_streamed: 0,
            coalesced_ops: 0,
        })
    }

    pub fn volume_count(&self) -> usize {
        self.volumes.len()
    }

    /// Read and coalesce a batch of `(offset, len)` slices from `volume_idx` in minimal NVMe operations.
    pub fn stream_volume_ranges(
        &mut self,
        volume_idx: usize,
        ranges: Vec<ByteRange>,
    ) -> io::Result<Vec<Vec<u8>>> {
        let reader = self.volumes.get_mut(volume_idx).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "shard volume index out of bounds")
        })?;
        let spans = coalesce_ranges(ranges, COALESCE_GAP_BYTES);
        let mut out = Vec::new();
        for sp in &spans {
            let mut chunks = reader.read_coalesced(sp)?;
            self.total_bytes_streamed += chunks.iter().map(|c| c.len() as u64).sum::<u64>();
            self.coalesced_ops += 1;
            out.append(&mut chunks);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coalesce_ranges_merges_within_128kib_gap() {
        let spans = coalesce_ranges(
            vec![
                ByteRange { offset: 100, len: 512 },
                ByteRange { offset: 32_000, len: 1024 }, // within 128 KiB gap -> merged
                ByteRange { offset: 500_000, len: 256 }, // > 128 KiB away -> separate
            ],
            COALESCE_GAP_BYTES,
        );
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].members.len(), 2);
        assert_eq!(spans[1].members.len(), 1);
    }

    #[test]
    fn test_direct_stream_reader_roundtrip() {
        let p = std::env::temp_dir().join("leafcutter_direct_io_test.bin");
        let payload: Vec<u8> = (0..16384u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &payload).unwrap();
        let spans = coalesce_ranges(
            vec![
                ByteRange { offset: 17, len: 120 },
                ByteRange { offset: 8195, len: 64 },
            ],
            COALESCE_GAP_BYTES,
        );
        let mut reader = DirectStreamReader::open(&p).unwrap();
        let chunks = reader.read_coalesced(&spans[0]).unwrap();
        assert_eq!(chunks[0], payload[17..137]);
        assert_eq!(chunks[1], payload[8195..8259]);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_multi_volume_shard_streamer_across_volumes() {
        let p0 = std::env::temp_dir().join("leafcutter_vol0_test.bin");
        let p1 = std::env::temp_dir().join("leafcutter_vol1_test.bin");
        std::fs::write(&p0, b"UNET_BLOCK_0_WEIGHTS_PADDING").unwrap();
        std::fs::write(&p1, b"VAE_DECODER_SHARD_1_WEIGHTS").unwrap();
        let mut mv = MultiVolumeShardStreamer::open_volumes(&[p0.clone(), p1.clone()]).unwrap();
        assert_eq!(mv.volume_count(), 2);
        let c0 = mv.stream_volume_ranges(0, vec![ByteRange { offset: 0, len: 12 }]).unwrap();
        let c1 = mv.stream_volume_ranges(1, vec![ByteRange { offset: 4, len: 7 }]).unwrap();
        assert_eq!(c0[0], b"UNET_BLOCK_0");
        assert_eq!(c1[0], b"DECODER");
        assert_eq!(mv.coalesced_ops, 2);
        let _ = std::fs::remove_file(&p0);
        let _ = std::fs::remove_file(&p1);
    }
}

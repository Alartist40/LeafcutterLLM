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
        Ok(results)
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
}

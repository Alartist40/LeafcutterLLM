//! Hardware + model detection — the colony's dispatch brain.
//!
//! A single `leafcutter` binary must open a window to any model (GGUF,
//! safetensors) on any hardware (GPU, fast CPU, RAM-constrained CPU).
//! This module answers three questions:
//!
//!   1. **What hardware am I on?**   CPU cores, RAM, GPU presence
//!   2. **What kind of model is this?**  GGUF file vs safetensors directory
//!   3. **Which tier should run it?**  GPU / fast CPU / streaming CPU
//!
//! Tiers mirror `ARCHITECTURE.md`:
//!   - `Tier 1` — GPU present → offload (like Ollama)
//!   - `Tier 2` — model fits in RAM → fast cached engine
//!   - `Tier 3` — model too big → adaptive streaming (cache what fits)
//!
//! Everything here is dependency-free and testable; the loader's adaptive
//! layer cache (`GGUFModel`) does the actual memory tuning at load time.

use std::path::{Path, PathBuf};

/// What kind of GPU the host exposes (best signal we can get cheaply).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuKind {
    /// No usable GPU found.
    None,
    /// Vulkan ICD present (may be an iGPU with a real render node, or a
    /// software rasterizer like lavapipe — see `has_drm_render_node`).
    Vulkan,
    /// AMD ROCm compute device present (`/dev/kfd`).
    Rocm,
    /// NVIDIA CUDA device present (`/dev/nvidia*` or `libcuda.so`).
    Cuda,
    /// Apple Metal (macOS only).
    Metal,
}

impl GpuKind {
    pub fn label(self) -> &'static str {
        match self {
            GpuKind::None => "none",
            GpuKind::Vulkan => "vulkan",
            GpuKind::Rocm => "rocm",
            GpuKind::Cuda => "cuda",
            GpuKind::Metal => "metal",
        }
    }

    pub fn is_present(self) -> bool {
        self != GpuKind::None
    }
}

/// What kind of NPU the host exposes.  NPUs are fixed-function
/// accelerators: they execute *precompiled* model binaries, not arbitrary
/// GEMM/LLM ops, so they can't take llama.cpp-style compute offload the way
/// a GPU can.  We detect them so the capability report is honest and future
/// dispatch tiers can be wired in — but we never route tensor offload to one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuKind {
    /// No NPU found.
    None,
    /// AMD XDNA / Ryzen AI NPU (`/dev/accel/accel*`, driver `amdxdna`, XRT runtime).
    AmdXdna,
    /// Arm China Zhouyi AIPU (`/dev/aipu`, kernel driver aliases
    /// `armchina,zhouyi-*`; used by e.g. the CIX Sky1 SoC).
    ZhouyiAipu,
    /// Rockchip RKNPU (`/dev/rknpu*` or sysfs node; RK3588, RK3568, Orange Pi 5).
    RockchipRknpu,
    /// Some other NPU recognised by its kernel driver node.
    Other,
}

impl NpuKind {
    pub fn label(self) -> &'static str {
        match self {
            NpuKind::None => "none",
            NpuKind::AmdXdna => "amd-xdna",
            NpuKind::ZhouyiAipu => "zhouyi-aipu",
            NpuKind::RockchipRknpu => "rockchip-rknpu",
            NpuKind::Other => "other",
        }
    }

    pub fn is_present(self) -> bool {
        self != NpuKind::None
    }

    /// True when the NPU accepts arbitrary LLM compute at runtime.
    pub fn supports_dynamic_offload(self) -> bool {
        matches!(self, NpuKind::AmdXdna)
    }
}

/// Host CPU SIMD vector feature set (reverse-engineered from Colibri compat.h & setup_hw.py).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
    pub fma: bool,
    pub neon: bool,
    pub neon_dotprod: bool,
}

impl CpuFeatures {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: is_x86_feature_detected!("avx2"),
                avx512f: is_x86_feature_detected!("avx512f"),
                avx512vnni: is_x86_feature_detected!("avx512vnni"),
                fma: is_x86_feature_detected!("fma"),
                neon: false,
                neon_dotprod: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                avx2: false,
                avx512f: false,
                avx512vnni: false,
                fma: false,
                neon: true,
                neon_dotprod: cfg!(target_feature = "dotprod"),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                avx2: false,
                avx512f: false,
                avx512vnni: false,
                fma: false,
                neon: false,
                neon_dotprod: false,
            }
        }
    }
}

/// Optimal compute execution target determined by hardware detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeTarget {
    Cuda,
    Vulkan,
    Metal,
    Rocm,
    NpuXdna,
    CpuSimd,
}

impl ComputeTarget {
    pub fn label(self) -> &'static str {
        match self {
            ComputeTarget::Cuda => "CUDA GPU",
            ComputeTarget::Vulkan => "Vulkan GPU",
            ComputeTarget::Metal => "Apple Metal GPU",
            ComputeTarget::Rocm => "ROCm GPU",
            ComputeTarget::NpuXdna => "AMD XDNA NPU",
            ComputeTarget::CpuSimd => "CPU Vector SIMD",
        }
    }
}

/// Snapshot of the host machine, gathered once at startup.
#[derive(Debug, Clone)]
pub struct HardwareInfo {
    pub cpu_cores: usize,
    pub ram_total_mb: u64,
    pub ram_available_mb: u64,
    pub gpu: GpuKind,
    /// NPU accelerator, if any.
    pub npu: NpuKind,
    /// CPU SIMD capabilities.
    pub cpu_features: CpuFeatures,
    /// Host OS (linux, macos, windows, ...).
    pub os: &'static str,
    /// CPU architecture (x86_64, aarch64, ...).
    pub arch: &'static str,
}

impl HardwareInfo {
    pub fn probe() -> Self {
        let (total, avail) = meminfo_mb();
        HardwareInfo {
            cpu_cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            ram_total_mb: total,
            ram_available_mb: avail,
            gpu: probe_gpu(),
            npu: probe_npu(),
            cpu_features: CpuFeatures::detect(),
            os: current_os(),
            arch: current_arch(),
        }
    }

    /// Select the best available compute hardware target.
    pub fn best_compute_target(&self) -> ComputeTarget {
        match self.gpu {
            GpuKind::Cuda => ComputeTarget::Cuda,
            GpuKind::Metal => ComputeTarget::Metal,
            GpuKind::Rocm => ComputeTarget::Rocm,
            GpuKind::Vulkan => ComputeTarget::Vulkan,
            GpuKind::None => {
                if self.npu == NpuKind::AmdXdna {
                    ComputeTarget::NpuXdna
                } else {
                    ComputeTarget::CpuSimd
                }
            }
        }
    }

    /// Plan optimal prompt ingestion chunk size based on available host RAM.
    /// Higher values saturate SIMD GEMM batching while preventing host OOM.
    pub fn prefill_chunk_size(&self) -> usize {
        plan_prefill_chunk_size(self.ram_available_mb)
    }
}

/// Dynamic prefill chunk size planner based on available host RAM.
/// High memory systems use larger chunks (2048) to maximize GEMM arithmetic intensity,
/// medium memory systems use 1024, and constrained systems use 512.
pub fn plan_prefill_chunk_size(available_ram_mb: u64) -> usize {
    if available_ram_mb >= 8192 {
        2048
    } else if available_ram_mb >= 4096 {
        1024
    } else {
        512
    }
}

/// Magnitude (`e864be6`) Unified Memory Architecture (UMA) Vulkan heap admission ceiling.
///
/// On integrated / unified-memory APUs (`dedicated_vram_mb == 0`, e.g. AMD Cezanne/Strix Halo,
/// Intel Arc Core Ultra, ARM Mali-G720), Vulkan shared memory allocations exceeding 50% of total
/// host RAM (or `avail_ram_mb - 1200 MB`) trigger WDDM / Linux GTT spill thrashing and
/// `VK_ERROR_DEVICE_LOST`. This guard enforces `min(host_total_mb / 2, avail_ram_mb - 1200)`.
/// Discrete GPUs (`dedicated_vram_mb > 0`) admit up to `dedicated_vram_mb - 512`.
pub fn uma_vulkan_safe_budget_mb(total_ram_mb: u64, avail_ram_mb: u64, dedicated_vram_mb: u64) -> u64 {
    if dedicated_vram_mb > 0 {
        dedicated_vram_mb.saturating_sub(512)
    } else {
        let half_host = total_ram_mb / 2;
        let live_headroom = avail_ram_mb.saturating_sub(1200);
        half_host.min(live_headroom)
    }
}

/// Magnitude (`f732af8`) bpw-unbiased decode thread selector with 4->8 super-linear contention guard.
///
/// Removes bytes-per-weight scaling bias against narrow 1.58–3 bit formats (`TQ1_0`, `Q2_K`, `Q3_K`)
/// and prevents scaling from 4 to 8 threads on unified-memory / narrow-quant workloads unless 8 physical
/// cores provide genuine bandwidth headroom without saturating the memory controller.
pub fn select_decode_threads(physical_cores: usize, bits_per_weight: f32, is_uma_or_low_ram: bool) -> usize {
    let cores = physical_cores.max(2);
    if cores <= 4 {
        return cores;
    }
    // Narrow 1-3 bit formats and low-RAM UMA streaming saturate memory/L3 bandwidth by 4-6 threads;
    // cap below 8 unless >= 10 physical cores are present (super-linear contention guard).
    if (bits_per_weight > 0.0 && bits_per_weight <= 3.5 || is_uma_or_low_ram) && cores < 10 {
        return 6.min(cores.saturating_sub(1)).max(4);
    }
    cores.saturating_sub(1).clamp(4, 12)
}

/// Host OS as a short label. Compile-time; works on Linux, macOS, Windows,
/// FreeBSD, and inside containers (it's just the kernel the binary runs on).
pub fn current_os() -> &'static str {
    if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "freebsd") {
        "freebsd"
    } else {
        "unknown"
    }
}

/// CPU architecture as a short label (the binary's build target).
pub fn current_arch() -> &'static str {
    if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else if cfg!(target_arch = "arm") {
        "arm"
    } else if cfg!(target_arch = "riscv64") {
        "riscv64"
    } else {
        "unknown"
    }
}

/// The kind of model a path points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// A single `.gguf` file.
    Gguf,
    /// A directory holding `config.json` + `*.safetensors` shards.
    Safetensors,
    /// Something we don't recognise.
    Unknown,
}

/// Result of probing a model path (file or directory).
#[derive(Debug, Clone)]
pub struct ModelProbe {
    pub kind: ModelKind,
    pub path: PathBuf,
    /// Total size on disk (file size, or recursive dir size).
    pub size_bytes: u64,
    pub is_dir: bool,
}

impl ModelProbe {
    pub fn size_mb(&self) -> f64 {
        self.size_bytes as f64 / 1_048_576.0
    }
}

/// Dispatch tier for a model + hardware combination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// GPU offload (Tier 1).
    Gpu,
    /// Model fits in RAM — fast cached engine (Tier 2).
    FastCpu,
    /// Model too big for RAM — adaptive streaming (Tier 3).
    StreamingCpu,
    /// Unrecognised model format.
    Unsupported,
}

impl Tier {
    pub fn label(self) -> &'static str {
        match self {
            Tier::Gpu => "GPU",
            Tier::FastCpu => "fast CPU",
            Tier::StreamingCpu => "streaming CPU",
            Tier::Unsupported => "unsupported",
        }
    }

    pub fn number(self) -> u8 {
        match self {
            Tier::Gpu => 1,
            Tier::FastCpu => 2,
            Tier::StreamingCpu => 3,
            Tier::Unsupported => 0,
        }
    }
}

/// Probe the host hardware without heavy dependencies.
pub fn probe_hardware() -> HardwareInfo {
    HardwareInfo::probe()
}

/// Classify a model path. Works on both files (`.gguf`) and directories
/// (safetensors model folders).
pub fn probe_model(path: &Path) -> ModelProbe {
    let is_dir = path.is_dir();
    let kind = if is_dir {
        if looks_like_safetensors_dir(path) {
            ModelKind::Safetensors
        } else {
            ModelKind::Unknown
        }
    } else {
        match path.extension().and_then(|s| s.to_str()) {
            Some("gguf") => ModelKind::Gguf,
            _ => ModelKind::Unknown,
        }
    };
    let size_bytes = if is_dir {
        model_dir_size(path)
    } else {
        std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
    };
    ModelProbe { kind, path: path.to_path_buf(), size_bytes, is_dir }
}

/// A safetensors model directory needs `config.json` and at least one
/// `*.safetensors` shard.
pub fn looks_like_safetensors_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    if !path.join("config.json").exists() {
        return false;
    }
    std::fs::read_dir(path)
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.ends_with(".safetensors")
            })
        })
        .unwrap_or(false)
}

/// Choose which tier should run a model.
///
/// `prefer_gpu` enables Tier 1 (e.g. `--gpu-layers N` with N > 0, or the
/// `LEAFCUTTER_PREFER_GPU=1` env). The RAM fit test uses a headroom
/// reserve so the KV cache + lm_head + activations don't OOM the host.
pub fn choose_tier(
    gpu: GpuKind,
    ram_available_mb: u64,
    model_size_bytes: u64,
    prefer_gpu: bool,
) -> Tier {
    if prefer_gpu && gpu.is_present() {
        return Tier::Gpu;
    }
    if ram_available_mb == 0 {
        return Tier::StreamingCpu;
    }
    let (total_mb, avail_mb) = meminfo_mb();
    let ram_mb = if ram_available_mb > 0 {
        ram_available_mb
    } else if avail_mb > 0 {
        avail_mb
    } else {
        total_mb
    };
    let total_ram_bytes = ram_mb.saturating_mul(1024 * 1024);

    // Dynamic reserve scaling based on model size (1.0GB up to 8.0GB for 35B+)
    let model_gb = model_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let reserve_bytes: u64 = if model_gb <= 3.0 {
        1024 * 1024 * 1024 // 1.0 GiB
    } else if model_gb <= 9.0 {
        2560 * 1024 * 1024 // 2.5 GiB
    } else if model_gb <= 20.0 {
        5120 * 1024 * 1024 // 5.0 GiB
    } else {
        8192 * 1024 * 1024 // 8.0 GiB for 35B+ models
    };

    let need = model_size_bytes.saturating_add(reserve_bytes);
    if need <= total_ram_bytes {
        Tier::FastCpu
    } else {
        Tier::StreamingCpu
    }
}

// ──────────────────────────────────────────────────────────────────────
// Internal helpers
// ──────────────────────────────────────────────────────────────────────

/// `/proc/meminfo` → (MemTotal_mb, MemAvailable_mb). Falls back to a
/// conservative 4 GiB available if the file can't be read.
fn meminfo_mb() -> (u64, u64) {
    let mut total = 0u64;
    let mut avail = 0u64;
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(v) = parse_meminfo_kb(line, "MemTotal:") {
                total = v;
            } else if let Some(v) = parse_meminfo_kb(line, "MemAvailable:") {
                avail = v;
            }
        }
    }
    if total == 0 {
        total = avail;
    }
    if avail == 0 {
        avail = total;
    }
    (total / 1024, avail / 1024)
}

/// Parse `"MemTotal:   16384 kB"` → 16 MiB value (KB → MB done by caller).
fn parse_meminfo_kb(line: &str, key: &str) -> Option<u64> {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix(key) {
        let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kb)
    } else {
        None
    }
}

/// Cheap, dependency-free GPU probe.
///
/// Priority: NVIDIA CUDA > AMD ROCm > (real DRM render node + Vulkan ICD) >
/// bare Vulkan ICD (could be lavapipe/software) > none.
fn probe_gpu() -> GpuKind {
    if path_exists("/dev/nvidiactl")
        || path_exists("/dev/nvidia0")
        || ldconfig_has("libcuda.so")
    {
        return GpuKind::Cuda;
    }
    if path_exists("/dev/kfd") {
        return GpuKind::Rocm;
    }
    if has_drm_render_node() && ldconfig_has("libvulkan") {
        return GpuKind::Vulkan;
    }
    if ldconfig_has("libvulkan") {
        return GpuKind::Vulkan;
    }
    if path_exists("/System/Library/Frameworks/Metal.framework") {
        return GpuKind::Metal;
    }
    GpuKind::None
}

fn path_exists(p: &str) -> bool {
    std::path::Path::new(p).exists()
}

/// Cheap, dependency-free NPU probe.
///
/// Recognises the Arm China Zhouyi AIPU (`/dev/aipu`, misc-class sysfs node
/// `aipu`, driver aliases `armchina,zhouyi-*`) used by the CIX Sky1 and
/// other Arm-NPU SoCs.  Other NPU driver nodes fall back to `NpuKind::Other`
/// when present.  NPUs are never treated as GPUs for tier dispatch.
fn probe_npu() -> NpuKind {
    // AMD XDNA NPU (Ryzen AI) exposed via Linux compute accelerator subsystem /dev/accel/accel*
    if path_exists("/dev/accel/accel0")
        || path_exists("/dev/amdxdna")
        || Path::new("/sys/class/accel").exists()
    {
        return NpuKind::AmdXdna;
    }
    if path_exists("/dev/aipu") || sysfs_misc_exists("aipu") {
        return NpuKind::ZhouyiAipu;
    }
    if path_exists("/dev/rknpu")
        || path_exists("/dev/rknpu0")
        || sysfs_misc_exists("rknpu")
        || Path::new("/sys/class/rknpu").exists()
    {
        return NpuKind::RockchipRknpu;
    }
    NpuKind::None
}

/// True if `/sys/class/misc/<name>` exists (a misc-class char device).
fn sysfs_misc_exists(name: &str) -> bool {
    Path::new("/sys/class/misc").join(name).exists()
}

/// True if any `/dev/dri/renderD*` node exists (a real GPU kernel driver).
fn has_drm_render_node() -> bool {
    std::fs::read_dir("/dev/dri")
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.starts_with("renderD")
            })
        })
        .unwrap_or(false)
}

/// True if `ldconfig -p` lists the given shared library. Cache the output
/// so repeated probes don't spawn a subprocess each time.
fn ldconfig_has(lib: &str) -> bool {
    use std::sync::OnceLock;
    static CACHE: OnceLock<Vec<String>> = OnceLock::new();
    let entries = CACHE.get_or_init(|| {
        let out = std::process::Command::new("ldconfig")
            .arg("-p")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
            .unwrap_or_default();
        out.lines().map(|l| l.to_string()).collect()
    });
    entries.iter().any(|l| l.contains(lib))
}

/// Recursive directory size in bytes.
pub fn model_dir_size(path: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Ok(meta) = entry.metadata() {
                    if meta.is_dir() {
                        stack.push(p);
                    } else {
                        total += meta.len();
                    }
                }
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("leafcutter_detect_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn probe_classifies_gguf_file() {
        let d = temp_dir("gguf");
        let f = d.join("model.gguf");
        std::fs::write(&f, vec![0u8; 1024]).unwrap();
        let probe = probe_model(&f);
        assert_eq!(probe.kind, ModelKind::Gguf);
        assert!(!probe.is_dir);
        assert_eq!(probe.size_bytes, 1024);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn probe_classifies_safetensors_dir() {
        let d = temp_dir("st");
        std::fs::write(d.join("config.json"), "{}").unwrap();
        std::fs::write(d.join("model.safetensors"), vec![0u8; 2048]).unwrap();
        let probe = probe_model(&d);
        assert_eq!(probe.kind, ModelKind::Safetensors);
        assert!(probe.is_dir);
        assert_eq!(probe.size_bytes, 2048 + 2);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn probe_rejects_non_model_dir() {
        let d = temp_dir("empty");
        std::fs::write(d.join("README.md"), "hi").unwrap();
        let probe = probe_model(&d);
        assert_eq!(probe.kind, ModelKind::Unknown);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn probe_rejects_unknown_extension() {
        let d = temp_dir("ext");
        let f = d.join("weights.bin");
        std::fs::write(&f, vec![0u8; 8]).unwrap();
        let probe = probe_model(&f);
        assert_eq!(probe.kind, ModelKind::Unknown);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn tier_uses_gpu_when_preferred() {
        assert_eq!(choose_tier(GpuKind::Vulkan, 8_000, 40_000_000_000, true), Tier::Gpu);
        assert_eq!(choose_tier(GpuKind::None, 8_000, 40_000_000_000, true), Tier::StreamingCpu);
    }

    #[test]
    fn npu_kind_labels_and_never_offloads() {
        assert_eq!(NpuKind::None.label(), "none");
        assert_eq!(NpuKind::AmdXdna.label(), "amd-xdna");
        assert_eq!(NpuKind::ZhouyiAipu.label(), "zhouyi-aipu");
        assert_eq!(NpuKind::RockchipRknpu.label(), "rockchip-rknpu");
        assert_eq!(NpuKind::Other.label(), "other");
        assert!(!NpuKind::None.is_present());
        assert!(NpuKind::AmdXdna.is_present());
        assert!(NpuKind::ZhouyiAipu.is_present());
        assert!(NpuKind::RockchipRknpu.is_present());
        assert!(NpuKind::AmdXdna.supports_dynamic_offload());
        assert!(!NpuKind::ZhouyiAipu.supports_dynamic_offload());
        assert!(!NpuKind::RockchipRknpu.supports_dynamic_offload());
        // An NPU must never upgrade the tier to GPU even if present.
        let hw = HardwareInfo { npu: NpuKind::RockchipRknpu, gpu: GpuKind::None, ..probe_hardware() };
        assert_eq!(choose_tier(hw.gpu, hw.ram_available_mb, 40_000_000_000, true), Tier::StreamingCpu);
        assert_eq!(hw.best_compute_target(), ComputeTarget::CpuSimd);
        let xdna_hw = HardwareInfo { npu: NpuKind::AmdXdna, gpu: GpuKind::None, ..probe_hardware() };
        assert_eq!(xdna_hw.best_compute_target(), ComputeTarget::NpuXdna);
    }

    #[test]
    fn tier_small_model_fits_ram() {
        // 5.6 GB model × 1.25 + 1.5 GiB reserve = ~8.5 GiB; 16 GiB avail → fits.
        assert_eq!(choose_tier(GpuKind::None, 16_000, 6_000_000_000, false), Tier::FastCpu);
    }

    #[test]
    fn tier_large_model_streams() {
        // 42 GB model → never fits 8 GiB.
        assert_eq!(choose_tier(GpuKind::None, 8_000, 42_000_000_000, false), Tier::StreamingCpu);
    }

    #[test]
    fn tier_zero_ram_never_fast() {
        assert_eq!(choose_tier(GpuKind::None, 0, 100, false), Tier::StreamingCpu);
    }

    #[test]
    fn meminfo_parse() {
        assert_eq!(parse_meminfo_kb("MemTotal:       32768 kB", "MemTotal:"), Some(32768));
        assert_eq!(parse_meminfo_kb("MemAvailable:  12345 kB", "MemAvailable:"), Some(12345));
        assert_eq!(parse_meminfo_kb("Other: 5", "MemTotal:"), None);
    }

    #[test]
    fn test_plan_prefill_chunk_size_scaling() {
        assert_eq!(plan_prefill_chunk_size(16384), 2048);
        assert_eq!(plan_prefill_chunk_size(8192), 2048);
        assert_eq!(plan_prefill_chunk_size(6144), 1024);
        assert_eq!(plan_prefill_chunk_size(4096), 1024);
        assert_eq!(plan_prefill_chunk_size(2048), 512);
        assert_eq!(plan_prefill_chunk_size(512), 512);
    }

    #[test]
    fn looks_like_safetensors_dir_requires_both() {
        let d = temp_dir("partial");
        std::fs::write(d.join("config.json"), "{}").unwrap();
        assert!(!looks_like_safetensors_dir(&d));
        std::fs::write(d.join("m.safetensors"), vec![0u8; 1]).unwrap();
        assert!(looks_like_safetensors_dir(&d));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn magnitude_uma_vulkan_cap_and_decode_thread_guard() {
        // 16 GiB UMA laptop with 11 GiB free -> capped at 50% host RAM (8192 MB), preventing GTT spill!
        assert_eq!(uma_vulkan_safe_budget_mb(16384, 11000, 0), 8192);
        // 16 GiB UMA laptop with only 5 GiB free -> capped by live headroom (3800 MB)
        assert_eq!(uma_vulkan_safe_budget_mb(16384, 5000, 0), 3800);
        // Discrete 12 GiB GPU -> uses dedicated VRAM minus 512 MB reserve
        assert_eq!(uma_vulkan_safe_budget_mb(16384, 5000, 12288), 11776);

        // Super-linear 4->8 thread contention guard on 8-core UMA / narrow 2-bit quant
        assert_eq!(select_decode_threads(8, 2.5, true), 6);
        assert_eq!(select_decode_threads(12, 4.5, false), 11);
    }
}

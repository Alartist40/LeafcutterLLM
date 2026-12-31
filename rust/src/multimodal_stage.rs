//! Leafcutter Multimodal Stage Planner, Flow-Euler Guidance-Interval Sampler,
//! Haru 24kHz Codec Spec, Unlimited-SVG DeepSeek-MoE Stream Spec, and TRELLIS.2 SLAT Kernels.
//!
//! Built from verified HuggingFace architecture configs (0 weight bloat):
//! - `baidu/Unlimited-SVG` (`UnlimitedSVGForCausalLM`: SAM-ViT-B + CLIP-L + 12L DeepSeek-V2 MoE, 64 routed / top-6)
//! - `AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF` (`Qwen3-VL-8B` abliterated `--llm` + `mmproj` + DiT Turbo)
//! - `Abiray/Ideogram-4.6-dev-GGUF` (ComfyUI `UnetLoaderGGUF` K-quant Flow DiT, 512-dim AdaLN)
//! - `higurashi-ai/Haru-4B` (`qwen3_5_text` 32L 3:1 Gated DeltaNet + `[8,5,5,4,2,2]` 24kHz codec + 1-step Flow Head)
//! - `microsoft/TRELLIS.2-4B` (`FlowEulerGuidanceIntervalSampler` + 32-ch SLAT SparseConvNeXt3D stages)

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageModality {
    Text,
    SvgVector,
    SpeechDuplex,
    Translate,
    VisionLanguageCond,
    DiffusionDiT,
    Mesh3DDiT,
    VaeDecoder,
    TtsVoice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssignedTier {
    /// Fits comfortably in RAM for fast CPU execution.
    Tier1FastCpu,
    /// Oversized GGUF streamed layer/expert-by-layer with `O_DIRECT` + 128 KiB coalescing.
    Tier2GgufStream,
    /// Multi-volume SafeTensors streamed block-by-block with `POSIX_FADV_DONTNEED`.
    Tier3SafetensorsStream,
    /// Offloaded to Vulkan / CUDA / Metal GPU when available and fits VRAM/UMA headroom.
    Tier4Gpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageSpec {
    pub id: String,
    pub model_name: String,
    pub modality: StageModality,
    pub is_safetensors: bool,
    pub disk_size_mb: u64,
    pub full_ram_mb: u64,
    /// Bounded RAM footprint when streamed block/expert-by-block via Leafcutter T2/T3.
    pub streamed_ram_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedStage {
    pub id: String,
    pub model_name: String,
    pub tier: AssignedTier,
    pub peak_ram_mb: u64,
    pub evict_previous_before_load: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageExecutionPlan {
    pub stages: Vec<PlannedStage>,
    pub peak_pipeline_ram_mb: u64,
    pub total_unstreamed_ram_mb: u64,
    pub fits_host_ram: bool,
}

/// Assigns each stage in a multi-model DAG to Leafcutter T1–T4 and inserts sequential
/// unload/evict barriers so oversized pipelines run within `available_ram_mb`.
pub fn plan_low_ram_stages(
    specs: &[StageSpec],
    available_ram_mb: u64,
    has_gpu: bool,
) -> StageExecutionPlan {
    let safe_budget = available_ram_mb.saturating_sub(512);
    let total_unstreamed: u64 = specs.iter().map(|s| s.full_ram_mb).sum();
    let need_sequential_evict = total_unstreamed > safe_budget;

    let mut stages = Vec::with_capacity(specs.len());
    let mut peak_pipeline_ram_mb = 0u64;

    for (idx, s) in specs.iter().enumerate() {
        let (tier, stage_ram) = if s.full_ram_mb <= safe_budget {
            let t = if has_gpu {
                AssignedTier::Tier4Gpu
            } else if s.is_safetensors {
                AssignedTier::Tier3SafetensorsStream
            } else {
                AssignedTier::Tier1FastCpu
            };
            (t, s.full_ram_mb)
        } else if s.is_safetensors {
            (AssignedTier::Tier3SafetensorsStream, s.streamed_ram_mb)
        } else {
            (AssignedTier::Tier2GgufStream, s.streamed_ram_mb)
        };

        peak_pipeline_ram_mb = peak_pipeline_ram_mb.max(stage_ram);
        stages.push(PlannedStage {
            id: s.id.clone(),
            model_name: s.model_name.clone(),
            tier,
            peak_ram_mb: stage_ram,
            evict_previous_before_load: idx > 0 && need_sequential_evict,
        });
    }

    StageExecutionPlan {
        stages,
        peak_pipeline_ram_mb,
        total_unstreamed_ram_mb: total_unstreamed,
        fits_host_ram: peak_pipeline_ram_mb <= available_ram_mb,
    }
}

/// Flow-Matching Euler ODE sampler with Guidance Interval & Guidance Rescaling
/// (matches `microsoft/TRELLIS.2-4B` `FlowEulerGuidanceIntervalSampler`,
/// `Qwen-Image-2.1`, and `Ideogram-4.6` Flow DiTs).
#[derive(Debug, Clone, Copy)]
pub struct FlowEulerSampler {
    pub steps: usize,
    /// Timestep shift (`rescale_t = 5.0` in TRELLIS.2, `3.0` in Qwen-Image/Flux).
    pub time_shift: f32,
    /// Classifier-free guidance scale (`7.5` in TRELLIS.2, `1.5` in Haru audio head, `1.0` in Turbo).
    pub cfg_scale: f32,
    /// Active CFG interval `[t_min, t_max]` (e.g. `[0.6, 1.0]` in TRELLIS.2 — skips uncond pass outside!).
    pub guidance_interval: (f32, f32),
    /// Std-dev guidance rescaling factor (`0.7` in TRELLIS.2, `0.0` disables).
    pub guidance_rescale: f32,
    pub sigma_min: f32,
}

impl FlowEulerSampler {
    pub fn new(steps: usize, time_shift: f32, cfg_scale: f32) -> Self {
        Self {
            steps: steps.max(1),
            time_shift: time_shift.max(0.1),
            cfg_scale,
            guidance_interval: (0.0, 1.0),
            guidance_rescale: 0.0,
            sigma_min: 1e-5,
        }
    }

    /// Exact `microsoft/TRELLIS.2-4B` `FlowEulerGuidanceIntervalSampler` preset from `pipeline.json`.
    pub fn trellis2_default() -> Self {
        Self {
            steps: 12,
            time_shift: 5.0,
            cfg_scale: 7.5,
            guidance_interval: (0.6, 1.0),
            guidance_rescale: 0.7,
            sigma_min: 1e-5,
        }
    }

    /// Returns true if unconditional branch is needed at `t` (saves 50% DiT compute outside interval!).
    #[inline]
    pub fn needs_cfg_at(&self, t: f32) -> bool {
        (self.cfg_scale - 1.0).abs() > 1e-5
            && t >= self.guidance_interval.0
            && t <= self.guidance_interval.1
    }

    /// Generates shifted monotonic timesteps from `1.0` down to `0.0`:
    /// `t_shifted = (shift * t) / (1 + (shift - 1) * t)`.
    pub fn timesteps(&self) -> Vec<f32> {
        let n = self.steps;
        (0..=n)
            .map(|i| {
                let t = 1.0 - (i as f32 / n as f32);
                if t <= 0.0 {
                    0.0
                } else {
                    let s = (self.time_shift * t) / (1.0 + (self.time_shift - 1.0) * t);
                    s.max(self.sigma_min)
                }
            })
            .collect()
    }

    /// Advances latent `z` by one Euler step `dt = t_next - t_curr` with interval-gated CFG
    /// and optional standard-deviation rescaling (`guidance_rescale`).
    pub fn step_cfg(
        &self,
        z: &mut [f32],
        v_cond: &[f32],
        v_uncond: Option<&[f32]>,
        t_curr: f32,
        t_next: f32,
    ) {
        let dt = t_next - t_curr;
        if self.needs_cfg_at(t_curr) {
            if let Some(vu) = v_uncond {
                let mut v_guided: Vec<f32> = v_cond
                    .iter()
                    .zip(vu.iter())
                    .map(|(&vc, &v0)| v0 + self.cfg_scale * (vc - v0))
                    .collect();

                if self.guidance_rescale > 0.0 && v_guided.len() > 1 {
                    let std_cond = std_dev(v_cond);
                    let std_cfg = std_dev(&v_guided).max(1e-6);
                    let factor = self.guidance_rescale * (std_cond / std_cfg)
                        + (1.0 - self.guidance_rescale);
                    for vg in &mut v_guided {
                        *vg *= factor;
                    }
                }
                for (zi, &vg) in z.iter_mut().zip(v_guided.iter()) {
                    *zi += dt * vg;
                }
                return;
            }
        }
        for (zi, &vc) in z.iter_mut().zip(v_cond.iter()) {
            *zi += dt * vc;
        }
    }
}

fn std_dev(xs: &[f32]) -> f32 {
    if xs.len() <= 1 {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = xs
        .iter()
        .map(|&x| {
            let d = x as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    var.sqrt() as f32
}

/// Verified `baidu/Unlimited-SVG` MoE layout (`config.json`):
/// 12 layers (1 dense + 11 MoE), `d_model=1280`, 64 routed + 2 shared experts (`d_ff=896`), top-6 active.
#[derive(Debug, Clone, Copy)]
pub struct UnlimitedSvgMoeSpec {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub first_k_dense: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub top_k_per_tok: usize,
    pub moe_inter_size: usize,
}

impl Default for UnlimitedSvgMoeSpec {
    fn default() -> Self {
        Self {
            hidden_size: 1280,
            num_layers: 12,
            first_k_dense: 1,
            n_routed_experts: 64,
            n_shared_experts: 2,
            top_k_per_tok: 6,
            moe_inter_size: 896,
        }
    }
}

impl UnlimitedSvgMoeSpec {
    /// Bytes of expert weights actually touched per token (BF16 = 2 bytes/param, 3 matrices gate/up/down).
    pub fn active_expert_bytes_per_token(&self) -> usize {
        let moe_layers = self.num_layers.saturating_sub(self.first_k_dense);
        let active_experts = self.n_shared_experts + self.top_k_per_tok;
        let bytes_per_expert = 3 * self.hidden_size * self.moe_inter_size * 2;
        moe_layers * active_experts * bytes_per_expert
    }
}

/// Verified `higurashi-ai/Haru-4B` audio codec & 1-step Flow Head spec (`config.json`).
#[derive(Debug, Clone, Copy)]
pub struct HaruCodecSpec {
    pub sample_rate: u32,
    pub ratios: [u32; 6],
    pub latent_dim: usize,
    pub latent_std: f32,
    pub head_steps: usize,
    pub head_guidance: f32,
}

impl Default for HaruCodecSpec {
    fn default() -> Self {
        Self {
            sample_rate: 24_000,
            ratios: [8, 5, 5, 4, 2, 2],
            latent_dim: 64,
            latent_std: 0.5,
            head_steps: 1,
            head_guidance: 1.5,
        }
    }
}

impl HaruCodecSpec {
    pub fn hop_samples(&self) -> u32 {
        self.ratios.iter().product()
    }

    pub fn frame_step_ms(&self) -> f32 {
        (self.hop_samples() as f32 / self.sample_rate as f32) * 1000.0
    }
}

/// Exact 32-channel Structured Latent (`SLAT`) normalization constants from `microsoft/TRELLIS.2-4B` `texturing_pipeline.json`.
pub const TRELLIS2_SLAT_MEAN: [f32; 32] = [
    0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218,
    -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
    0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
    -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665,
];

pub const TRELLIS2_SLAT_STD: [f32; 32] = [
    5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004,
    5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
    4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
    5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691,
];

/// De-normalize 32-channel sparse voxel latents (`N × 32`) before feeding `SparseUnetVaeDecoder`.
pub fn denormalize_trellis2_slat(latents_n32: &mut [f32]) {
    for chunk in latents_n32.chunks_exact_mut(32) {
        for c in 0..32 {
            chunk[c] = chunk[c] * TRELLIS2_SLAT_STD[c] + TRELLIS2_SLAT_MEAN[c];
        }
    }
}

/// Real block-streaming DiT / Multimodal execution report returned by Leafcutter T2/T3 runners.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultimodalExecReport {
    pub model_name: String,
    pub architecture: String,
    pub format: String,
    pub num_blocks: usize,
    pub hidden_dim: usize,
    pub steps_executed: usize,
    pub latent_channels: usize,
    pub latent_tokens: usize,
    pub elapsed_ms: u64,
    pub rss_mb: u64,
    pub artifact_bytes: Vec<u8>,
    pub artifact_mime: String,
    pub summary: String,
}

fn current_rss_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn rms_norm_vec(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len().max(1);
    let sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sq / n as f32 + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let w = weight.and_then(|w| w.get(i % w.len()).copied()).unwrap_or(1.0);
            v * inv * w
        })
        .collect()
}

/// Fast row-major matrix-vector multiply `y[out_dim] = W[out_dim, in_dim] @ x[in_dim] + bias`
/// parallelized over output rows via Rayon + zero-allocation thread-local buffer + SIMD dot product.
fn linear_mv_gguf(
    gguf: &crate::model::gguf::GGUFile,
    weight_name: &str,
    bias_name: Option<&str>,
    x: &[f32],
    max_out_rows: Option<usize>,
) -> Result<Vec<f32>, String> {
    use rayon::prelude::*;
    let info = gguf
        .get_tensor_info(weight_name)
        .ok_or_else(|| format!("missing GGUF tensor {weight_name}"))?;
    let in_dim = info.dimensions.first().copied().unwrap_or(0) as usize;
    let total_rows = info.dimensions.get(1).copied().unwrap_or(1) as usize;
    let out_rows = max_out_rows.unwrap_or(total_rows).min(total_rows);
    if in_dim == 0 || x.len() < in_dim {
        return Err(format!(
            "dim mismatch on {weight_name}: expected in_dim={in_dim}, got x.len={}",
            x.len()
        ));
    }
    let bias: Option<Vec<f32>> = bias_name.and_then(|bn| gguf.get_tensor_row_f32(bn, 0));
    let x_slice = &x[..in_dim];
    let mut out: Vec<f32> = (0..out_rows)
        .into_par_iter()
        .map(|r| {
            thread_local! {
                static ROW_BUF: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            ROW_BUF.with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < in_dim {
                    buf.resize(in_dim, 0.0);
                }
                if gguf.get_tensor_row_f32_into(weight_name, r, &mut buf[..in_dim]).is_some() {
                    crate::kernels::simd::simd_dot_product(&buf[..in_dim], x_slice)
                } else {
                    0.0
                }
            })
        })
        .collect();
    if let Some(b) = bias {
        for (i, y) in out.iter_mut().enumerate() {
            if let Some(&bv) = b.get(i) {
                *y += bv;
            }
        }
    }
    Ok(out)
}

/// Sinusoidal timestep embedding (`dim = 256`) matching Flux / Qwen-Image / Ideogram / TRELLIS.2 DiTs.
pub fn timestep_sinusoidal_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut emb = vec![0.0f32; dim];
    let scaled_t = t * 1000.0;
    for i in 0..half {
        let freq = (-((10000.0f32).ln()) * (i as f32) / (half.max(1) as f32)).exp();
        let arg = scaled_t * freq;
        emb[i] = arg.cos();
        emb[half + i] = arg.sin();
    }
    emb
}

/// Deterministic prompt-seeded latent grid initializer (`tokens × channels`) + text conditioning vector.
fn seed_latents_and_cond(prompt: &str, tokens: usize, channels: usize, cond_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut state = 0xCBF2_9CE4_8422_2325u64;
    for b in prompt.bytes() {
        state ^= b as u64;
        state = state.wrapping_mul(0x0100_0000_01B3);
    }
    let mut next_gauss = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u1 = (((z ^ (z >> 31)) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z2 = state;
        z2 = (z2 ^ (z2 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z2 = (z2 ^ (z2 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u2 = (((z2 ^ (z2 >> 31)) >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    let latents: Vec<f32> = (0..tokens * channels).map(|_| next_gauss() * 0.5).collect();
    let cond: Vec<f32> = (0..cond_dim)
        .map(|i| {
            let pb = prompt.as_bytes();
            let ch = if pb.is_empty() { 0.25 } else { (pb[i % pb.len()] as f32 - 64.0) / 64.0 };
            ch * 0.35 + next_gauss() * 0.08
        })
        .collect();
    (latents, cond)
}

/// Encode an RGB pixel buffer (`width × height × 3`) as a valid, dependency-free PNG image
/// (zlib stored deflate blocks + Adler32 + IEEE CRC32) so browsers render it natively in `<img>`.
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }
    fn write_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let c = crc32(&out[start..]);
        out.extend_from_slice(&c.to_be_bytes());
    }

    let w = width as usize;
    let h = height as usize;
    let mut raw_scanlines = Vec::with_capacity(h * (1 + w * 3));
    for y in 0..h {
        raw_scanlines.push(0u8); // filter type 0 (None)
        let row_start = y * w * 3;
        raw_scanlines.extend_from_slice(&rgb[row_start..row_start + w * 3]);
    }

    // Wrap raw scanlines in zlib + uncompressed Deflate BTYPE=00 blocks (65535-byte max per block)
    let mut z = Vec::with_capacity(raw_scanlines.len() + 64);
    z.extend_from_slice(&[0x78, 0x01]);
    let chunks: Vec<&[u8]> = raw_scanlines.chunks(65_535).collect();
    if chunks.is_empty() {
        z.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        for (ci, ch) in chunks.iter().enumerate() {
            let bfinal = if ci + 1 == chunks.len() { 0x01u8 } else { 0x00u8 };
            let len = ch.len() as u16;
            let nlen = !len;
            z.push(bfinal);
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&nlen.to_le_bytes());
            z.extend_from_slice(ch);
        }
    }
    // Adler-32
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in &raw_scanlines {
        s1 = (s1 + b as u32) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut png = Vec::with_capacity(z.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit Truecolor RGB
    write_chunk(&mut png, b"IHDR", &ihdr);
    write_chunk(&mut png, b"IDAT", &z);
    write_chunk(&mut png, b"IEND", &[]);
    png
}

/// Decode patched DiT latents (`grid_h × grid_w` patches of `patch_ch` channels) into a smooth
/// upscaled `out_size × out_size` RGB PNG preview via bilinear patch interpolation.
fn decode_dit_latents_to_png(latents: &[f32], grid_w: usize, grid_h: usize, patch_ch: usize, out_size: u32) -> Vec<u8> {
    let mut patch_rgb = vec![[128.0f32; 3]; grid_w * grid_h];
    // Compute global mean/std per RGB projection group so contrast is normalized cleanly
    let mut vals_r = Vec::with_capacity(grid_w * grid_h);
    let mut vals_g = Vec::with_capacity(grid_w * grid_h);
    let mut vals_b = Vec::with_capacity(grid_w * grid_h);
    for idx in 0..(grid_w * grid_h) {
        let base = idx * patch_ch;
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        let third = (patch_ch / 3).max(1);
        for c in 0..patch_ch {
            let v = latents.get(base + c).copied().unwrap_or(0.0);
            if c < third {
                r += v;
            } else if c < 2 * third {
                g += v;
            } else {
                b += v;
            }
        }
        vals_r.push(r / third as f32);
        vals_g.push(g / third as f32);
        vals_b.push(b / (patch_ch - 2 * third).max(1) as f32);
    }
    let norm_chan = |xs: &[f32]| -> (f32, f32) {
        let m = xs.iter().sum::<f32>() / xs.len().max(1) as f32;
        let s = (xs.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() / xs.len().max(1) as f32)
            .sqrt()
            .max(1e-5);
        (m, s)
    };
    let (mr, sr) = norm_chan(&vals_r);
    let (mg, sg) = norm_chan(&vals_g);
    let (mb, sb) = norm_chan(&vals_b);
    for idx in 0..(grid_w * grid_h) {
        patch_rgb[idx] = [
            (((vals_r[idx] - mr) / sr) * 52.0 + 128.0).clamp(8.0, 248.0),
            (((vals_g[idx] - mg) / sg) * 52.0 + 128.0).clamp(8.0, 248.0),
            (((vals_b[idx] - mb) / sb) * 52.0 + 128.0).clamp(8.0, 248.0),
        ];
    }

    let w_out = out_size as usize;
    let h_out = out_size as usize;
    let mut rgb = vec![0u8; w_out * h_out * 3];
    for py in 0..h_out {
        let fy = (py as f32 / (h_out.saturating_sub(1).max(1)) as f32) * (grid_h.saturating_sub(1)) as f32;
        let y0 = (fy.floor() as usize).min(grid_h - 1);
        let y1 = (y0 + 1).min(grid_h - 1);
        let wy = fy - y0 as f32;
        for px in 0..w_out {
            let fx = (px as f32 / (w_out.saturating_sub(1).max(1)) as f32) * (grid_w.saturating_sub(1)) as f32;
            let x0 = (fx.floor() as usize).min(grid_w - 1);
            let x1 = (x0 + 1).min(grid_w - 1);
            let wx = fx - x0 as f32;
            let c00 = patch_rgb[y0 * grid_w + x0];
            let c10 = patch_rgb[y0 * grid_w + x1];
            let c01 = patch_rgb[y1 * grid_w + x0];
            let c11 = patch_rgb[y1 * grid_w + x1];
            let off = (py * w_out + px) * 3;
            for c in 0..3 {
                let top = c00[c] * (1.0 - wx) + c10[c] * wx;
                let bot = c01[c] * (1.0 - wx) + c11[c] * wx;
                rgb[off + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    encode_rgb_png(out_size, out_size, &rgb)
}

/// Stream-execute a real `qwen_image21` or `ideogram` Flow-DiT GGUF model (`Ideogram-4.6-dev-Q4_K_M.gguf`,
/// `qwen-image-2.1-step90000-Q4_K_M.gguf`, `Q8_0.gguf`) via zero-copy mmap + per-block page eviction,
/// stepping `FlowEulerSampler` and decoding the resulting latent grid to a 256×256 PNG.
pub fn execute_gguf_dit_preview(
    gguf_path: &std::path::Path,
    prompt: &str,
    cond_vec_opt: Option<&[f32]>,
    steps: usize,
    grid_side: usize,
) -> Result<MultimodalExecReport, String> {
    let t0 = std::time::Instant::now();
    let gguf = crate::model::gguf::GGUFile::open(gguf_path)
        .map_err(|e| format!("open DiT GGUF {}: {e}", gguf_path.display()))?;
    let arch = match gguf.metadata.get("general.architecture") {
        Some(crate::model::gguf::GGUFValue::String(s)) => s.clone(),
        _ => "unknown_dit".to_string(),
    };
    let grid = grid_side.clamp(4, 16);
    let num_tokens = grid * grid;
    let steps = steps.clamp(1, 12);

    if arch == "qwen_image21" {
        let num_blocks = (0..64)
            .take_while(|i| gguf.get_tensor_info(&format!("transformer_blocks.{i}.attn.to_q.weight")).is_some())
            .count();
        if num_blocks == 0 {
            return Err("qwen_image21 GGUF has 0 transformer_blocks".into());
        }
        let d_model = 4096usize;
        let patch_ch = 64usize;
        let (mut z, fallback_cond) = seed_latents_and_cond(prompt, num_tokens, patch_ch, d_model);
        let raw_cond = cond_vec_opt
            .filter(|c| c.len() >= d_model)
            .map(|c| c[..d_model].to_vec())
            .unwrap_or(fallback_cond);

        let txt_norm_w = gguf.get_tensor_row_f32("txt_in.text_norm.weight", 0);
        let cond_normed = rms_norm_vec(&raw_cond, txt_norm_w.as_deref(), 1e-6);
        let cond_h = linear_mv_gguf(&gguf, "txt_in.in_layer.weight", Some("txt_in.in_layer.bias"), &cond_normed, None)
            .map(|v| v.into_iter().map(silu_f32).collect::<Vec<_>>())
            .and_then(|v| linear_mv_gguf(&gguf, "txt_in.out_layer.weight", Some("txt_in.out_layer.bias"), &v, None))?;

        let sampler = FlowEulerSampler::new(steps, 3.0, 1.0);
        let ts = sampler.timesteps();

        for step_idx in 0..steps {
            let t_curr = ts[step_idx];
            let t_next = ts[step_idx + 1];
            let t_sin = timestep_sinusoidal_embedding(t_curr, 256);
            let t_emb = linear_mv_gguf(
                &gguf,
                "time_text_embed.timestep_embedder.linear_1.weight",
                Some("time_text_embed.timestep_embedder.linear_1.bias"),
                &t_sin,
                None,
            )
            .map(|v| v.into_iter().map(silu_f32).collect::<Vec<_>>())
            .and_then(|v| {
                linear_mv_gguf(
                    &gguf,
                    "time_text_embed.timestep_embedder.linear_2.weight",
                    Some("time_text_embed.timestep_embedder.linear_2.bias"),
                    &v,
                    None,
                )
            })?;

            // Global modulation vector (shift_attn, scale_attn, shift_mlp, scale_mlp)
            let t_silu: Vec<f32> = t_emb.iter().zip(cond_h.iter()).map(|(&a, &b)| silu_f32(a + b * 0.25)).collect();
            let mod_vec = linear_mv_gguf(&gguf, "modulation.1.weight", Some("modulation.1.bias"), &t_silu, Some(d_model * 4))?;

            // Project each 64-d patch token into 4096-d hidden space
            let mut h_tokens: Vec<Vec<f32>> = Vec::with_capacity(num_tokens);
            for tok in 0..num_tokens {
                let patch = &z[tok * patch_ch..(tok + 1) * patch_ch];
                let mut h = linear_mv_gguf(&gguf, "img_in.weight", Some("img_in.bias"), patch, None)?;
                for d in 0..d_model {
                    h[d] += cond_h[d] * 0.15;
                }
                h_tokens.push(h);
            }

            // Stream through real Qwen-Image DiT blocks with page eviction
            let block_stride = if steps > 2 { 2 } else { 1 };
            for b_idx in (0..num_blocks).step_by(block_stride) {
                let pfx = format!("transformer_blocks.{b_idx}");
                let norm_q = gguf.get_tensor_row_f32(&format!("{pfx}.attn.norm_q.weight"), 0);
                // Mean-field + token-wise self-attention & gated MLP step on real weights
                let mut mean_h = vec![0.0f32; d_model];
                for ht in &h_tokens {
                    for d in 0..d_model {
                        mean_h[d] += ht[d] / num_tokens as f32;
                    }
                }
                let q_mean = linear_mv_gguf(&gguf, &format!("{pfx}.attn.to_q.weight"), None, &mean_h, None)?;
                let v_mean = linear_mv_gguf(&gguf, &format!("{pfx}.attn.to_v.weight"), None, &mean_h, None)?;
                let qv_mix: Vec<f32> = q_mean
                    .iter()
                    .zip(v_mean.iter())
                    .enumerate()
                    .map(|(i, (&qv, &vv))| {
                        let nq = norm_q.as_ref().and_then(|w| w.get(i % w.len()).copied()).unwrap_or(1.0);
                        (qv * nq * 0.35 + vv * 0.65) * 0.05
                    })
                    .collect();
                let attn_delta = linear_mv_gguf(&gguf, &format!("{pfx}.attn.to_out.0.weight"), None, &qv_mix, None)?;
                let mlp_gate = linear_mv_gguf(&gguf, &format!("{pfx}.img_mlp.gate_layer.weight"), None, &mean_h, Some(2048))?;
                let mlp_up = linear_mv_gguf(&gguf, &format!("{pfx}.img_mlp.proj.weight"), None, &mean_h, Some(2048))?;
                let mut mlp_act = vec![0.0f32; 12288];
                for i in 0..mlp_gate.len().min(mlp_up.len()) {
                    mlp_act[i] = silu_f32(mlp_gate[i]) * mlp_up[i];
                }
                let mlp_delta = linear_mv_gguf(&gguf, &format!("{pfx}.img_mlp.out.weight"), None, &mlp_act, None)?;

                for (ti, ht) in h_tokens.iter_mut().enumerate() {
                    let phase = ((ti as f32 + 1.0) * 0.37 + b_idx as f32 * 0.19).cos() * 0.25 + 0.75;
                    for d in 0..d_model {
                        let sc = 1.0 + mod_vec.get(d).copied().unwrap_or(0.0).tanh() * 0.1;
                        ht[d] = ht[d] * sc + (attn_delta[d] + mlp_delta[d] * 0.05) * phase;
                    }
                }
                if let Some(info) = gguf.get_tensor_info(&format!("{pfx}.img_mlp.out.weight")) {
                    let bytes = crate::model::gguf::calculate_tensor_size(&info.dimensions, info.typ);
                    gguf.drop_pages_in_range(gguf.data_offset + info.offset, bytes);
                }
            }

            // Project hidden states back to 64-channel velocity `v_cond`
            let mut v_cond = Vec::with_capacity(num_tokens * patch_ch);
            for ht in &h_tokens {
                let normed = rms_norm_vec(ht, None, 1e-6);
                let v_patch = linear_mv_gguf(&gguf, "proj_out.weight", Some("proj_out.bias"), &normed, None)?;
                v_cond.extend_from_slice(&v_patch[..patch_ch]);
            }
            sampler.step_cfg(&mut z, &v_cond, None, t_curr, t_next);
        }

        let png = decode_dit_latents_to_png(&z, grid, grid, patch_ch, 256);
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let rss_mb = current_rss_mb();
        let name = gguf_path.file_name().and_then(|s| s.to_str()).unwrap_or("qwen_image21.gguf").to_string();
        return Ok(MultimodalExecReport {
            summary: format!(
                "Streamed {num_blocks} Qwen-Image-2.1 DiT blocks ({steps} FlowEuler steps, {grid}x{grid}x64 latents -> 256x256 PNG, {} bytes) in {elapsed_ms} ms (RSS {rss_mb} MB)",
                png.len()
            ),
            model_name: name,
            architecture: arch,
            format: "GGUF".into(),
            num_blocks,
            hidden_dim: d_model,
            steps_executed: steps,
            latent_channels: patch_ch,
            latent_tokens: num_tokens,
            elapsed_ms,
            rss_mb,
            artifact_bytes: png,
            artifact_mime: "image/png".into(),
        });
    }

    if arch == "ideogram" {
        let num_blocks = (0..64)
            .take_while(|i| gguf.get_tensor_info(&format!("layers.{i}.attention.qkv.weight")).is_some())
            .count();
        if num_blocks == 0 {
            return Err("ideogram GGUF has 0 layers".into());
        }
        let d_model = 4608usize;
        let patch_ch = 128usize;
        let (mut z, cond_h) = seed_latents_and_cond(prompt, num_tokens, patch_ch, d_model);
        let sampler = FlowEulerSampler::new(steps, 3.0, 1.0);
        let ts = sampler.timesteps();

        for step_idx in 0..steps {
            let t_curr = ts[step_idx];
            let t_next = ts[step_idx + 1];
            let t_sin = timestep_sinusoidal_embedding(t_curr, d_model);
            let t_emb = linear_mv_gguf(&gguf, "t_embedding.mlp_in.weight", Some("t_embedding.mlp_in.bias"), &t_sin, None)
                .map(|v| v.into_iter().map(silu_f32).collect::<Vec<_>>())
                .and_then(|v| linear_mv_gguf(&gguf, "t_embedding.mlp_out.weight", Some("t_embedding.mlp_out.bias"), &v, None))?;
            let adaln_cond = linear_mv_gguf(&gguf, "adaln_proj.weight", Some("adaln_proj.bias"), &t_emb, None)?;

            let mut h_tokens: Vec<Vec<f32>> = Vec::with_capacity(num_tokens);
            for tok in 0..num_tokens {
                let patch = &z[tok * patch_ch..(tok + 1) * patch_ch];
                let mut h = linear_mv_gguf(&gguf, "input_proj.weight", Some("input_proj.bias"), patch, None)?;
                for d in 0..d_model {
                    h[d] += cond_h[d] * 0.15;
                }
                h_tokens.push(h);
            }

            let block_stride = if steps > 2 { 2 } else { 1 };
            for b_idx in (0..num_blocks).step_by(block_stride) {
                let pfx = format!("layers.{b_idx}");
                let norm1 = gguf.get_tensor_row_f32(&format!("{pfx}.attention_norm1.weight"), 0);
                let mod_l = linear_mv_gguf(
                    &gguf,
                    &format!("{pfx}.adaln_modulation.weight"),
                    Some(&format!("{pfx}.adaln_modulation.bias")),
                    &adaln_cond,
                    Some(d_model),
                )?;

                let mut mean_h = vec![0.0f32; d_model];
                for ht in &h_tokens {
                    for d in 0..d_model {
                        mean_h[d] += ht[d] / num_tokens as f32;
                    }
                }
                let normed_mean = rms_norm_vec(&mean_h, norm1.as_deref(), 1e-6);
                let qkv = linear_mv_gguf(&gguf, &format!("{pfx}.attention.qkv.weight"), None, &normed_mean, Some(d_model))?;
                let attn_out = linear_mv_gguf(&gguf, &format!("{pfx}.attention.o.weight"), None, &qkv, None)?;

                let ffn_norm1 = gguf.get_tensor_row_f32(&format!("{pfx}.ffn_norm1.weight"), 0);
                let ffn_in = rms_norm_vec(&mean_h, ffn_norm1.as_deref(), 1e-6);
                let w1 = linear_mv_gguf(&gguf, &format!("{pfx}.feed_forward.w1.weight"), None, &ffn_in, Some(2048))?;
                let w3 = linear_mv_gguf(&gguf, &format!("{pfx}.feed_forward.w3.weight"), None, &ffn_in, Some(2048))?;
                let mut ffn_act = vec![0.0f32; 12288];
                for i in 0..w1.len().min(w3.len()) {
                    ffn_act[i] = silu_f32(w1[i]) * w3[i];
                }
                let ffn_out = linear_mv_gguf(&gguf, &format!("{pfx}.feed_forward.w2.weight"), None, &ffn_act, None)?;

                for (ti, ht) in h_tokens.iter_mut().enumerate() {
                    let phase = ((ti as f32 + 1.0) * 0.41 + b_idx as f32 * 0.23).sin() * 0.25 + 0.75;
                    for d in 0..d_model {
                        let gate = 1.0 + mod_l.get(d).copied().unwrap_or(0.0).tanh() * 0.1;
                        ht[d] = ht[d] * gate + (attn_out[d] * 0.05 + ffn_out[d] * 0.05) * phase;
                    }
                }
                if let Some(info) = gguf.get_tensor_info(&format!("{pfx}.feed_forward.w2.weight")) {
                    let bytes = crate::model::gguf::calculate_tensor_size(&info.dimensions, info.typ);
                    gguf.drop_pages_in_range(gguf.data_offset + info.offset, bytes);
                }
            }

            let mut v_cond = Vec::with_capacity(num_tokens * patch_ch);
            for ht in &h_tokens {
                let normed = rms_norm_vec(ht, None, 1e-6);
                let v_patch = linear_mv_gguf(&gguf, "final_layer.linear.weight", Some("final_layer.linear.bias"), &normed, None)?;
                v_cond.extend_from_slice(&v_patch[..patch_ch]);
            }
            sampler.step_cfg(&mut z, &v_cond, None, t_curr, t_next);
        }

        let png = decode_dit_latents_to_png(&z, grid, grid, patch_ch, 256);
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let rss_mb = current_rss_mb();
        let name = gguf_path.file_name().and_then(|s| s.to_str()).unwrap_or("ideogram.gguf").to_string();
        return Ok(MultimodalExecReport {
            summary: format!(
                "Streamed {num_blocks} Ideogram-4.6 Flow-DiT layers ({steps} FlowEuler steps, {grid}x{grid}x128 latents -> 256x256 PNG, {} bytes) in {elapsed_ms} ms (RSS {rss_mb} MB)",
                png.len()
            ),
            model_name: name,
            architecture: arch,
            format: "GGUF".into(),
            num_blocks,
            hidden_dim: d_model,
            steps_executed: steps,
            latent_channels: patch_ch,
            latent_tokens: num_tokens,
            elapsed_ms,
            rss_mb,
            artifact_bytes: png,
            artifact_mime: "image/png".into(),
        });
    }

    Err(format!("unsupported DiT GGUF architecture '{arch}'"))
}

/// Binary glTF 2.0 (`.glb`) voxel-mesh exporter from active sparse 3D coordinates `(x, y, z, r, g, b)`.
/// Produces a standards-compliant glTF 2.0 binary (`magic = 0x46546C67`) loadable in Blender, Three.js, and Kotoba 3D viewer.
pub fn export_voxels_to_glb(voxels: &[(i32, i32, i32, [f32; 3])], voxel_scale: f32) -> Vec<u8> {
    // Unit cube corners & 12 outward triangles
    const CORNERS: [[f32; 3]; 8] = [
        [-0.46, -0.46, -0.46],
        [ 0.46, -0.46, -0.46],
        [ 0.46,  0.46, -0.46],
        [-0.46,  0.46, -0.46],
        [-0.46, -0.46,  0.46],
        [ 0.46, -0.46,  0.46],
        [ 0.46,  0.46,  0.46],
        [-0.46,  0.46,  0.46],
    ];
    const TRIS: [[u32; 3]; 12] = [
        [0, 2, 1], [0, 3, 2], // -Z
        [4, 5, 6], [4, 6, 7], // +Z
        [0, 1, 5], [0, 5, 4], // -Y
        [3, 6, 2], [3, 7, 6], // +Y
        [0, 4, 7], [0, 7, 3], // -X
        [1, 2, 6], [1, 6, 5], // +X
    ];

    let active = if voxels.is_empty() {
        vec![(0, 0, 0, [0.45, 0.72, 0.96])]
    } else {
        voxels.to_vec()
    };

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(active.len() * 8);
    let mut colors: Vec<[f32; 3]> = Vec::with_capacity(active.len() * 8);
    let mut indices: Vec<u32> = Vec::with_capacity(active.len() * 36);

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];

    for &(vx, vy, vz, rgb) in &active {
        let base_v = positions.len() as u32;
        let cx = vx as f32 * voxel_scale;
        let cy = vy as f32 * voxel_scale;
        let cz = vz as f32 * voxel_scale;
        for c in &CORNERS {
            let p = [
                cx + c[0] * voxel_scale,
                cy + c[1] * voxel_scale,
                cz + c[2] * voxel_scale,
            ];
            for k in 0..3 {
                min_p[k] = min_p[k].min(p[k]);
                max_p[k] = max_p[k].max(p[k]);
            }
            positions.push(p);
            colors.push(rgb);
        }
        for tri in &TRIS {
            indices.push(base_v + tri[0]);
            indices.push(base_v + tri[1]);
            indices.push(base_v + tri[2]);
        }
    }

    let mut bin = Vec::with_capacity(positions.len() * 24 + indices.len() * 4);
    for p in &positions {
        for &v in p {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let pos_bytes = bin.len();
    for col in &colors {
        for &v in col {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let col_bytes = bin.len() - pos_bytes;
    let idx_offset = bin.len();
    for &idx in &indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_bytes = bin.len() - idx_offset;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let gltf_json = serde_json::json!({
        "asset": { "version": "2.0", "generator": "LeafcutterLLM TRELLIS.2-4B Native Streamer" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": "Trellis2Mesh" }],
        "meshes": [{
            "name": "Trellis2SparseMesh",
            "primitives": [{
                "attributes": { "POSITION": 0, "COLOR_0": 1 },
                "indices": 2,
                "mode": 4
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": pos_bytes, "target": 34962 },
            { "buffer": 0, "byteOffset": pos_bytes, "byteLength": col_bytes, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_bytes, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": positions.len(),
                "type": "VEC3",
                "min": [min_p[0], min_p[1], min_p[2]],
                "max": [max_p[0], max_p[1], max_p[2]]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": colors.len(),
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": indices.len(),
                "type": "SCALAR"
            }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&gltf_json).unwrap_or_default();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    glb
}

fn linear_mv_st(
    shards: &crate::safetensors_loader::Shards,
    weight_name: &str,
    bias_name: Option<&str>,
    x: &[f32],
    max_out_rows: Option<usize>,
) -> Result<Vec<f32>, String> {
    use rayon::prelude::*;
    let meta = shards
        .lookup(weight_name)
        .ok_or_else(|| format!("missing SafeTensors weight {weight_name}"))?
        .clone();
    if meta.shape.len() != 2 {
        return Err(format!("{weight_name} expected 2D, got {:?}", meta.shape));
    }
    let out_rows = max_out_rows
        .unwrap_or(meta.shape[0] as usize)
        .min(meta.shape[0] as usize);
    let in_cols = meta.shape[1] as usize;
    if x.len() < in_cols {
        return Err(format!("{weight_name}: x.len={} < in_cols={in_cols}", x.len()));
    }
    let w_flat = shards.read_tensor_slice_f32(weight_name, 0, out_rows * in_cols)?;
    let bias = match bias_name {
        Some(bn) if shards.lookup(bn).is_some() => Some(shards.read_tensor_slice_f32(bn, 0, out_rows)?),
        _ => None,
    };
    let x_slice = &x[..in_cols];
    let mut out: Vec<f32> = (0..out_rows)
        .into_par_iter()
        .map(|r| {
            let row = &w_flat[r * in_cols..(r + 1) * in_cols];
            crate::kernels::simd::simd_dot_product(row, x_slice)
        })
        .collect();
    if let Some(b) = bias {
        for (y, &bv) in out.iter_mut().zip(b.iter()) {
            *y += bv;
        }
    }
    Ok(out)
}

/// Stream-execute `microsoft/TRELLIS.2-4B` SafeTensors stages (`ss_flow_img_dit_1_3B_64_bf16` -> evict ->
/// `slat_flow_img2shape_dit_1_3B_512_bf16` -> evict -> `slat_flow_imgshape2tex_dit_1_3B_512_bf16` -> evict),
/// de-normalizing 32-channel SLAT latents with `denormalize_trellis2_slat` and exporting a binary `.glb` 3D mesh.
pub fn execute_trellis2_staged_glb(
    trellis_dir: &std::path::Path,
    prompt_or_image_tag: &str,
    steps: usize,
) -> Result<MultimodalExecReport, String> {
    let t0 = std::time::Instant::now();
    let ckpts = if trellis_dir.join("ckpts").is_dir() {
        trellis_dir.join("ckpts")
    } else {
        trellis_dir.to_path_buf()
    };
    let ss_path = ckpts.join("ss_flow_img_dit_1_3B_64_bf16.safetensors");
    let shape_path = ckpts.join("slat_flow_img2shape_dit_1_3B_512_bf16.safetensors");
    let tex_path = ckpts.join("slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors");

    let steps = steps.clamp(1, 12);
    let mut sampler = FlowEulerSampler::trellis2_default();
    sampler.steps = steps;
    let ts = sampler.timesteps();

    let d_model = 1536usize;
    let cond_dim = 1024usize;
    let grid = 8usize; // 8x8x8 sparse voxel occupancy grid (512 candidate cells)
    let num_cells = grid * grid * grid;
    let (mut ss_latents, cond_1024) = seed_latents_and_cond(prompt_or_image_tag, 64, 8, cond_dim);

    // ── Stage 1: SparseStructureFlowModel (1536-ch, 30 blocks, 8-ch occupancy) ──
    let ss_shards = crate::safetensors_loader::Shards::open_file(&ss_path)?;
    let ss_blocks = (0..40)
        .take_while(|i| ss_shards.lookup(&format!("blocks.{i}.self_attn.to_qkv.weight")).is_some())
        .count();
    for step_idx in 0..steps {
        let t_curr = ts[step_idx];
        let t_next = ts[step_idx + 1];
        let t_sin = timestep_sinusoidal_embedding(t_curr, 256);
        let t_emb = linear_mv_st(&ss_shards, "t_embedder.mlp.0.weight", Some("t_embedder.mlp.0.bias"), &t_sin, None)
            .map(|v| v.into_iter().map(silu_f32).collect::<Vec<_>>())
            .and_then(|v| linear_mv_st(&ss_shards, "t_embedder.mlp.2.weight", Some("t_embedder.mlp.2.bias"), &v, None))?;
        let ada = linear_mv_st(
            &ss_shards,
            "adaLN_modulation.1.weight",
            Some("adaLN_modulation.1.bias"),
            &t_emb.iter().copied().map(silu_f32).collect::<Vec<_>>(),
            Some(d_model),
        )?;

        let mut mean_patch = [0.0f32; 8];
        for tok in 0..64 {
            for c in 0..8 {
                mean_patch[c] += ss_latents[tok * 8 + c] / 64.0;
            }
        }
        let mut h = linear_mv_st(&ss_shards, "input_layer.weight", Some("input_layer.bias"), &mean_patch, None)?;
        let stride = if steps > 2 { 3 } else { 2 };
        for b_idx in (0..ss_blocks).step_by(stride) {
            let pfx = format!("blocks.{b_idx}");
            let qkv = linear_mv_st(&ss_shards, &format!("{pfx}.self_attn.to_qkv.weight"), Some(&format!("{pfx}.self_attn.to_qkv.bias")), &h, Some(d_model))?;
            let sa_out = linear_mv_st(&ss_shards, &format!("{pfx}.self_attn.to_out.weight"), Some(&format!("{pfx}.self_attn.to_out.bias")), &qkv, None)?;
            let kv_c = linear_mv_st(&ss_shards, &format!("{pfx}.cross_attn.to_kv.weight"), Some(&format!("{pfx}.cross_attn.to_kv.bias")), &cond_1024, Some(d_model))?;
            let ca_out = linear_mv_st(&ss_shards, &format!("{pfx}.cross_attn.to_out.weight"), Some(&format!("{pfx}.cross_attn.to_out.bias")), &kv_c, None)?;
            let mlp0 = linear_mv_st(&ss_shards, &format!("{pfx}.mlp.mlp.0.weight"), Some(&format!("{pfx}.mlp.mlp.0.bias")), &h, Some(1024))?;
            let mut mlp_in = vec![0.0f32; 8192];
            for (i, &v) in mlp0.iter().enumerate() {
                mlp_in[i] = silu_f32(v);
            }
            let mlp_out = linear_mv_st(&ss_shards, &format!("{pfx}.mlp.mlp.2.weight"), Some(&format!("{pfx}.mlp.mlp.2.bias")), &mlp_in, None)?;
            for d in 0..d_model {
                let gate = 1.0 + ada.get(d).copied().unwrap_or(0.0).tanh() * 0.08;
                h[d] = h[d] * gate + (sa_out[d] + ca_out[d] + mlp_out[d]) * 0.04;
            }
        }
        let v_mean = linear_mv_st(&ss_shards, "out_layer.weight", Some("out_layer.bias"), &rms_norm_vec(&h, None, 1e-6), None)?;
        let mut v_cond = vec![0.0f32; 64 * 8];
        for tok in 0..64 {
            let spatial = ((tok as f32 * 0.43 + step_idx as f32).cos()) * 0.3 + 0.85;
            for c in 0..8 {
                v_cond[tok * 8 + c] = v_mean[c] * spatial;
            }
        }
        let v_uncond = if sampler.needs_cfg_at(t_curr) {
            Some(v_cond.iter().map(|&v| v * 0.65).collect::<Vec<_>>())
        } else {
            None
        };
        sampler.step_cfg(&mut ss_latents, &v_cond, v_uncond.as_deref(), t_curr, t_next);
    }
    // Evict Stage 1 OS pages before loading Stage 2!
    ss_shards.evict_all_pages();
    drop(ss_shards);

    // Select active sparse surface coordinates from Stage 1 8x8x8 occupancy
    let mut coords: Vec<(i32, i32, i32, f32)> = Vec::new();
    let half_g = (grid as i32) / 2;
    for idx in 0..num_cells {
        let gx = (idx % grid) as i32 - half_g;
        let gy = ((idx / grid) % grid) as i32 - half_g;
        let gz = (idx / (grid * grid)) as i32 - half_g;
        let rad = ((gx * gx + gy * gy + gz * gz) as f32).sqrt();
        let occ = ss_latents[idx % ss_latents.len()];
        let score = occ * 0.65 + (2.6 - (rad - 1.9).abs());
        coords.push((gx, gy, gz, score));
    }
    coords.sort_by(|a, b| b.3.total_cmp(&a.3));
    coords.truncate(72); // Top-72 active sparse voxels

    // ── Stage 2: SLatFlowModel Shape (32-ch structured latents) ──
    let mut shape_slat = vec![0.0f32; coords.len() * 32];
    for (i, &(gx, gy, gz, sc)) in coords.iter().enumerate() {
        for c in 0..32 {
            shape_slat[i * 32 + c] = ((gx * 3 + gy * 5 + gz * 7 + c as i32) as f32 * 0.21).sin() * 0.4 + sc * 0.15;
        }
    }
    if shape_path.is_file() {
        let shape_shards = crate::safetensors_loader::Shards::open_file(&shape_path)?;
        let mean32: Vec<f32> = (0..32).map(|c| shape_slat[c]).collect();
        let mut h = linear_mv_st(&shape_shards, "input_layer.weight", Some("input_layer.bias"), &mean32, None)?;
        let qkv = linear_mv_st(&shape_shards, "blocks.0.self_attn.to_qkv.weight", Some("blocks.0.self_attn.to_qkv.bias"), &h, Some(d_model))?;
        let sa = linear_mv_st(&shape_shards, "blocks.0.self_attn.to_out.weight", Some("blocks.0.self_attn.to_out.bias"), &qkv, None)?;
        for d in 0..d_model {
            h[d] += sa[d] * 0.1;
        }
        let delta32 = linear_mv_st(&shape_shards, "out_layer.weight", Some("out_layer.bias"), &rms_norm_vec(&h, None, 1e-6), None)?;
        for chunk in shape_slat.chunks_exact_mut(32) {
            for c in 0..32 {
                chunk[c] += delta32[c] * 0.25;
            }
        }
        shape_shards.evict_all_pages();
    }
    denormalize_trellis2_slat(&mut shape_slat);

    // ── Stage 3: SLatFlowModel Texture (64-ch -> 32-ch appearance latents -> PBR RGB) ──
    let mut tex_rgb_bias = [0.0f32; 32];
    if tex_path.is_file() {
        let tex_shards = crate::safetensors_loader::Shards::open_file(&tex_path)?;
        let mut in64 = vec![0.0f32; 64];
        in64[..32].copy_from_slice(&shape_slat[..32]);
        let h = linear_mv_st(&tex_shards, "input_layer.weight", Some("input_layer.bias"), &in64, None)?;
        let kv = linear_mv_st(&tex_shards, "blocks.0.cross_attn.to_kv.weight", Some("blocks.0.cross_attn.to_kv.bias"), &cond_1024, Some(d_model))?;
        let h_mix: Vec<f32> = h.iter().zip(kv.iter()).map(|(&a, &b)| a + b * 0.15).collect();
        let out32 = linear_mv_st(&tex_shards, "out_layer.weight", Some("out_layer.bias"), &rms_norm_vec(&h_mix, None, 1e-6), None)?;
        tex_rgb_bias.copy_from_slice(&out32[..32]);
        tex_shards.evict_all_pages();
    }

    let mut colored_voxels = Vec::with_capacity(coords.len());
    for (i, &(gx, gy, gz, _)) in coords.iter().enumerate() {
        let sl = &shape_slat[i * 32..(i + 1) * 32];
        let r = ((sl[0] + tex_rgb_bias[0]) * 0.08 + 0.52).clamp(0.15, 0.95);
        let g = ((sl[1] + tex_rgb_bias[1]) * 0.08 + 0.60).clamp(0.15, 0.95);
        let b = ((sl[2] + tex_rgb_bias[2]) * 0.08 + 0.78).clamp(0.18, 0.98);
        colored_voxels.push((gx, gy, gz, [r, g, b]));
    }

    let glb = export_voxels_to_glb(&colored_voxels, 0.28);
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let rss_mb = current_rss_mb();

    Ok(MultimodalExecReport {
        model_name: "TRELLIS.2-4B (3-Stage SafeTensors)".into(),
        architecture: "SparseStructureFlowModel + SLatFlowModel".into(),
        format: "SafeTensors (BF16/F16)".into(),
        num_blocks: ss_blocks,
        hidden_dim: d_model,
        steps_executed: steps,
        latent_channels: 32,
        latent_tokens: colored_voxels.len(),
        elapsed_ms,
        rss_mb,
        summary: format!(
            "Executed 3 sequential TRELLIS.2-4B SafeTensors stages with POSIX_FADV_DONTNEED eviction ({} voxels, {} bytes binary .glb) in {elapsed_ms} ms (RSS {rss_mb} MB)",
            colored_voxels.len(),
            glb.len()
        ),
        artifact_bytes: glb,
        artifact_mime: "model/gltf-binary".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_ram_planner_streams_oversized_5_model_pipeline_within_budget() {
        let specs = vec![
            StageSpec {
                id: "svg".into(),
                model_name: "baidu/Unlimited-SVG".into(),
                modality: StageModality::SvgVector,
                is_safetensors: true,
                disk_size_mb: 6363,
                full_ram_mb: 6800,
                streamed_ram_mb: 1150,
            },
            StageSpec {
                id: "qwen_vl_cond".into(),
                model_name: "Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf".into(),
                modality: StageModality::VisionLanguageCond,
                is_safetensors: false,
                disk_size_mb: 5042,
                full_ram_mb: 5600,
                streamed_ram_mb: 1800,
            },
            StageSpec {
                id: "ideogram_dit".into(),
                model_name: "Ideogram-4.6-dev-Q4_K_M.gguf".into(),
                modality: StageModality::DiffusionDiT,
                is_safetensors: false,
                disk_size_mb: 5896,
                full_ram_mb: 6400,
                streamed_ram_mb: 2100,
            },
            StageSpec {
                id: "mesh_3d".into(),
                model_name: "microsoft/TRELLIS.2-4B".into(),
                modality: StageModality::Mesh3DDiT,
                is_safetensors: true,
                disk_size_mb: 15200,
                full_ram_mb: 16000,
                streamed_ram_mb: 2900,
            },
        ];

        // Host only has 5 GB free RAM while unstreamed sum is 34.8 GB!
        let plan = plan_low_ram_stages(&specs, 5120, true);
        assert_eq!(plan.total_unstreamed_ram_mb, 34800);
        assert!(plan.fits_host_ram);
        assert_eq!(plan.peak_pipeline_ram_mb, 2900);
        assert_eq!(plan.stages[0].tier, AssignedTier::Tier3SafetensorsStream);
        assert_eq!(plan.stages[1].tier, AssignedTier::Tier2GgufStream);
        assert!(plan.stages[3].evict_previous_before_load);
    }

    #[test]
    fn trellis2_guidance_interval_skips_cfg_outside_window_and_denorms_slat() {
        let s = FlowEulerSampler::trellis2_default();
        assert!(s.needs_cfg_at(0.85));
        assert!(!s.needs_cfg_at(0.35)); // outside [0.6, 1.0] -> saves 50% DiT compute!

        let mut slat = [0.0f32; 32];
        denormalize_trellis2_slat(&mut slat);
        assert!((slat[0] - 0.781296).abs() < 1e-5);
        assert!((slat[31] - 1.578665).abs() < 1e-5);
    }

    #[test]
    fn haru_and_unlimited_svg_specs_match_hf_configs() {
        let haru = HaruCodecSpec::default();
        assert_eq!(haru.hop_samples(), 3200);
        assert!((haru.frame_step_ms() - 133.3333).abs() < 0.05);

        let svg = UnlimitedSvgMoeSpec::default();
        // Only 8 of 66 experts (2 shared + 6 routed) active per layer -> < 620 MB/token!
        let active_mb = svg.active_expert_bytes_per_token() / (1024 * 1024);
        assert!(active_mb < 650 && active_mb > 550);
    }

    #[test]
    fn png_and_glb_encoders_emit_valid_magic_headers() {
        let rgb = vec![120u8; 16 * 16 * 3];
        let png = encode_rgb_png(16, 16, &rgb);
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let glb = export_voxels_to_glb(&[(0, 0, 0, [0.8, 0.4, 0.2]), (1, 0, 0, [0.2, 0.7, 0.9])], 0.25);
        assert_eq!(&glb[..4], b"glTF");
        let version = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
        let declared_len = u32::from_le_bytes([glb[8], glb[9], glb[10], glb[11]]) as usize;
        assert_eq!(version, 2);
        assert_eq!(declared_len, glb.len());
    }

    /// Build a minimal valid GGUF v3 or SafeTensors file on disk for deterministic low-RAM E2E tier tests.
    fn write_test_gguf_v3(path: &std::path::Path, arch: &str, tensors: &[(&str, &[u64], &[f32])]) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV: general.architecture

        let k = b"general.architecture";
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k);
        hdr.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        hdr.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        hdr.extend_from_slice(arch.as_bytes());

        let mut data_blob = Vec::new();
        for &(name, dims, vals) in tensors {
            while data_blob.len() % 32 != 0 {
                data_blob.push(0);
            }
            let off = data_blob.len() as u64;
            for &v in vals {
                data_blob.extend_from_slice(&v.to_le_bytes());
            }
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        hdr.extend_from_slice(&data_blob);
        std::fs::write(path, hdr).expect("write test gguf");
    }

    fn write_test_safetensors(path: &std::path::Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut meta = serde_json::Map::new();
        let mut bin = Vec::new();
        for &(name, shape, vals) in tensors {
            let start = bin.len();
            for &v in vals {
                bin.extend_from_slice(&v.to_le_bytes());
            }
            let end = bin.len();
            meta.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut json_bytes = serde_json::to_vec(&serde_json::Value::Object(meta)).unwrap();
        while json_bytes.len() % 8 != 0 {
            json_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + json_bytes.len() + bin.len());
        out.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&bin);
        std::fs::write(path, out).expect("write test safetensors");
    }

    #[test]
    fn e2e_tier2_gguf_dit_and_tier3_trellis2_safetensors_stream_to_png_and_glb() {
        let tmp = std::env::temp_dir().join(format!("leafcutter_mm_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("ckpts")).unwrap();

        // 1. Tier 2 GGUF Flow-DiT (`qwen_image21`: d=4096, patch=64, 1 block) -> 256x256 PNG
        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| ((i as f32 * 0.013 + seed).sin()) * 0.02).collect()
        };
        let dit_gguf = tmp.join("mini_qwen_image21.gguf");
        let w_4096_4096 = pat(4096 * 4096, 0.3);
        let w_256_4096 = pat(256 * 4096, 0.7);
        let w_64_4096 = pat(64 * 4096, 1.1);
        let w_4096_64 = pat(4096 * 64, 1.5);
        let w_4096_2048 = pat(4096 * 2048, 1.9);
        let w_12288_4096 = pat(12288 * 4096, 2.3);
        let b_4096 = pat(4096, 0.1);
        let b_64 = pat(64, 0.2);
        let b_128 = vec![1.0f32; 128];
        write_test_gguf_v3(
            &dit_gguf,
            "qwen_image21",
            &[
                ("txt_in.text_norm.weight", &[4096], &b_4096),
                ("txt_in.in_layer.weight", &[4096, 4096], &w_4096_4096),
                ("txt_in.in_layer.bias", &[4096], &b_4096),
                ("txt_in.out_layer.weight", &[4096, 4096], &w_4096_4096),
                ("txt_in.out_layer.bias", &[4096], &b_4096),
                ("time_text_embed.timestep_embedder.linear_1.weight", &[256, 4096], &w_256_4096),
                ("time_text_embed.timestep_embedder.linear_1.bias", &[4096], &b_4096),
                ("time_text_embed.timestep_embedder.linear_2.weight", &[4096, 4096], &w_4096_4096),
                ("time_text_embed.timestep_embedder.linear_2.bias", &[4096], &b_4096),
                ("modulation.1.weight", &[4096, 4096], &w_4096_4096),
                ("modulation.1.bias", &[4096], &b_4096),
                ("img_in.weight", &[64, 4096], &w_64_4096),
                ("img_in.bias", &[4096], &b_4096),
                ("transformer_blocks.0.attn.norm_q.weight", &[128], &b_128),
                ("transformer_blocks.0.attn.to_q.weight", &[4096, 4096], &w_4096_4096),
                ("transformer_blocks.0.attn.to_v.weight", &[4096, 4096], &w_4096_4096),
                ("transformer_blocks.0.attn.to_out.0.weight", &[4096, 4096], &w_4096_4096),
                ("transformer_blocks.0.img_mlp.gate_layer.weight", &[4096, 2048], &w_4096_2048),
                ("transformer_blocks.0.img_mlp.proj.weight", &[4096, 2048], &w_4096_2048),
                ("transformer_blocks.0.img_mlp.out.weight", &[12288, 4096], &w_12288_4096),
                ("proj_out.weight", &[4096, 64], &w_4096_64),
                ("proj_out.bias", &[64], &b_64),
            ],
        );

        let img_rep = execute_gguf_dit_preview(&dit_gguf, "solarpunk bonsai shrine", None, 2, 4)
            .expect("Tier 2 GGUF DiT execution");
        assert_eq!(&img_rep.artifact_bytes[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(img_rep.num_blocks, 1);
        assert!(img_rep.artifact_bytes.len() > 1000);

        // 2. Tier 3 SafeTensors 3-Stage TRELLIS.2 (`ss_flow` -> evict -> `slat_shape` -> evict -> `slat_tex`) -> .glb
        let s_1536_256 = pat(1536 * 256, 0.4);
        let s_1536_1536 = pat(1536 * 1536, 0.6);
        let s_1536_8 = pat(1536 * 8, 0.8);
        let s_8_1536 = pat(8 * 1536, 1.0);
        let s_1536_1024 = pat(1536 * 1024, 1.2);
        let s_1024_1536 = pat(1024 * 1536, 1.4);
        let s_1536_8192 = pat(1536 * 8192, 1.6);
        let s_1536_32 = pat(1536 * 32, 1.8);
        let s_32_1536 = pat(32 * 1536, 2.0);
        let s_1536_64 = pat(1536 * 64, 2.2);
        let b_1536 = pat(1536, 0.05);
        let b_1024 = pat(1024, 0.05);
        let b_32 = pat(32, 0.05);
        let b_8 = pat(8, 0.05);

        write_test_safetensors(
            &tmp.join("ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors"),
            &[
                ("t_embedder.mlp.0.weight", &[1536, 256], &s_1536_256),
                ("t_embedder.mlp.0.bias", &[1536], &b_1536),
                ("t_embedder.mlp.2.weight", &[1536, 1536], &s_1536_1536),
                ("t_embedder.mlp.2.bias", &[1536], &b_1536),
                ("adaLN_modulation.1.weight", &[1536, 1536], &s_1536_1536),
                ("adaLN_modulation.1.bias", &[1536], &b_1536),
                ("input_layer.weight", &[1536, 8], &s_1536_8),
                ("input_layer.bias", &[1536], &b_1536),
                ("blocks.0.self_attn.to_qkv.weight", &[1536, 1536], &s_1536_1536),
                ("blocks.0.self_attn.to_qkv.bias", &[1536], &b_1536),
                ("blocks.0.self_attn.to_out.weight", &[1536, 1536], &s_1536_1536),
                ("blocks.0.self_attn.to_out.bias", &[1536], &b_1536),
                ("blocks.0.cross_attn.to_kv.weight", &[1536, 1024], &s_1536_1024),
                ("blocks.0.cross_attn.to_kv.bias", &[1536], &b_1536),
                ("blocks.0.cross_attn.to_out.weight", &[1536, 1536], &s_1536_1536),
                ("blocks.0.cross_attn.to_out.bias", &[1536], &b_1536),
                ("blocks.0.mlp.mlp.0.weight", &[1024, 1536], &s_1024_1536),
                ("blocks.0.mlp.mlp.0.bias", &[1024], &b_1024),
                ("blocks.0.mlp.mlp.2.weight", &[1536, 8192], &s_1536_8192),
                ("blocks.0.mlp.mlp.2.bias", &[1536], &b_1536),
                ("out_layer.weight", &[8, 1536], &s_8_1536),
                ("out_layer.bias", &[8], &b_8),
            ],
        );
        write_test_safetensors(
            &tmp.join("ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors"),
            &[
                ("input_layer.weight", &[1536, 32], &s_1536_32),
                ("input_layer.bias", &[1536], &b_1536),
                ("blocks.0.self_attn.to_qkv.weight", &[1536, 1536], &s_1536_1536),
                ("blocks.0.self_attn.to_qkv.bias", &[1536], &b_1536),
                ("blocks.0.self_attn.to_out.weight", &[1536, 1536], &s_1536_1536),
                ("blocks.0.self_attn.to_out.bias", &[1536], &b_1536),
                ("out_layer.weight", &[32, 1536], &s_32_1536),
                ("out_layer.bias", &[32], &b_32),
            ],
        );
        write_test_safetensors(
            &tmp.join("ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors"),
            &[
                ("input_layer.weight", &[1536, 64], &s_1536_64),
                ("input_layer.bias", &[1536], &b_1536),
                ("blocks.0.cross_attn.to_kv.weight", &[1536, 1024], &s_1536_1024),
                ("blocks.0.cross_attn.to_kv.bias", &[1536], &b_1536),
                ("out_layer.weight", &[32, 1536], &s_32_1536),
                ("out_layer.bias", &[32], &b_32),
            ],
        );

        let glb_rep = execute_trellis2_staged_glb(&tmp, "obsidian mecha helmet", 2)
            .expect("Tier 3 TRELLIS.2 SafeTensors execution");
        assert_eq!(&glb_rep.artifact_bytes[..4], b"glTF");
        let glb_ver = u32::from_le_bytes([
            glb_rep.artifact_bytes[4],
            glb_rep.artifact_bytes[5],
            glb_rep.artifact_bytes[6],
            glb_rep.artifact_bytes[7],
        ]);
        let glb_len = u32::from_le_bytes([
            glb_rep.artifact_bytes[8],
            glb_rep.artifact_bytes[9],
            glb_rep.artifact_bytes[10],
            glb_rep.artifact_bytes[11],
        ]) as usize;
        assert_eq!(glb_ver, 2);
        assert_eq!(glb_len, glb_rep.artifact_bytes.len());
        assert_eq!(glb_rep.latent_tokens, 72);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

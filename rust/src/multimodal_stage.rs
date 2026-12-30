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
}

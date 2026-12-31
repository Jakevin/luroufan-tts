//! Self-contained ~96 KiB FiLM + Low-Rank voice adapter (`luroufan_film_v1`) loader and runtime ops.
//! Zero extra dependencies: reads `.film.gguf` metadata scalars directly via `chibi_core::gguf`.

use chibi_core::gguf::{Gguf, read as read_gguf, shape_text};
use chibi_core::linear::accumulate;

use crate::config::Config;

pub const FILM_ARCH: &str = "luroufan_film_v1";
pub const FILM_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct FilmConfig {
    pub channels: usize,
    pub predictor_channels: usize,
    pub encoder_layers: usize,
    pub prosody_layers: usize,
    pub acoustic_layers: usize,
    pub harmonic_out_dim: usize,
    pub noise_out_dim: usize,
    pub encoder_rank: usize,
    pub prosody_rank: usize,
    pub acoustic_rank: usize,
    pub vocoder_rank: usize,
}

#[derive(Clone, Debug)]
pub struct FiLMAffine {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl FiLMAffine {
    #[inline]
    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = x.to_vec();
        self.apply_in_place(&mut out, rows);
        out
    }

    #[inline]
    pub fn apply_in_place(&self, x: &mut [f32], rows: usize) {
        let d = self.gamma.len();
        debug_assert_eq!(x.len(), rows * d);
        for row in x.chunks_exact_mut(d) {
            for ((v, &g), &b) in row.iter_mut().zip(&self.gamma).zip(&self.beta) {
                *v = *v * (1.0 + g) + b;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct LowRankResidual {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    /// Transposed `[in_dim, rank]` in f32 for `chibi_core::linear::accumulate`.
    down_t: Vec<f32>,
    /// Transposed `[rank, out_dim]` in f32 for `chibi_core::linear::accumulate`.
    up_t: Vec<f32>,
}

impl LowRankResidual {
    pub fn add_to(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        let mut mid = vec![0f32; rows * self.rank];
        accumulate(x, &self.down_t, rows, self.in_dim, self.rank, &mut mid);
        accumulate(&mid, &self.up_t, rows, self.rank, self.out_dim, y);
    }
}

#[derive(Clone, Debug)]
pub struct FilmAdapter {
    pub voice: String,
    pub anchor_voice: usize,
    pub config: FilmConfig,
    pub token_voice_delta: Vec<f32>,
    pub frame_voice_delta: Vec<f32>,
    pub encoder_films: Vec<FiLMAffine>,
    pub encoder_lr: Option<Vec<LowRankResidual>>,
    pub duration_film: FiLMAffine,
    pub duration_bias: Vec<f32>,
    pub prosody_films: Vec<FiLMAffine>,
    pub prosody_lr: Option<Vec<LowRankResidual>>,
    pub prosody_out_film: FiLMAffine,
    pub prosody_head_bias: Vec<f32>,
    pub prosody_proj_film: FiLMAffine,
    pub acoustic_films: Vec<FiLMAffine>,
    pub acoustic_lr: Option<Vec<LowRankResidual>>,
    pub acoustic_out_film: FiLMAffine,
    pub vocoder_in_film: FiLMAffine,
    pub harmonic_lr: Option<LowRankResidual>,
    pub harmonic_bias: Vec<f32>,
    pub noise_lr: Option<LowRankResidual>,
    pub noise_bias: Vec<f32>,
}

fn read_vec(g: &Gguf<'_>, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let t = g.tensor(name)?;
    if t.shape != [len] {
        return Err(format!("film tensor {name} is {}, expected {len}", shape_text(&t.shape)));
    }
    let mut out = vec![0f32; len];
    t.weights.values(0, len, &mut out);
    Ok(out)
}

fn read_mat_transposed(g: &Gguf<'_>, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let t = g.tensor(name)?;
    if t.shape != [rows, cols] {
        return Err(format!("film tensor {name} is {}, expected {rows} x {cols}", shape_text(&t.shape)));
    }
    let mut dense = vec![0f32; rows * cols];
    t.weights.values(0, rows * cols, &mut dense);
    let mut out = vec![0f32; cols * rows];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = dense[r * cols + c];
        }
    }
    Ok(out)
}

fn read_affine(g: &Gguf<'_>, prefix: &str, dim: usize) -> Result<FiLMAffine, String> {
    Ok(FiLMAffine {
        gamma: read_vec(g, &format!("{prefix}.gamma"), dim)?,
        beta: read_vec(g, &format!("{prefix}.beta"), dim)?,
    })
}

fn read_lr(g: &Gguf<'_>, prefix: &str, in_dim: usize, out_dim: usize, rank: usize) -> Result<LowRankResidual, String> {
    Ok(LowRankResidual {
        in_dim,
        out_dim,
        rank,
        down_t: read_mat_transposed(g, &format!("{prefix}.down.weight"), rank, in_dim)?,
        up_t: read_mat_transposed(g, &format!("{prefix}.up.weight"), out_dim, rank)?,
    })
}

impl FilmAdapter {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let g = read_gguf(bytes)?;
        Self::from_gguf(&g)
    }

    pub fn from_gguf(g: &Gguf<'_>) -> Result<Self, String> {
        let arch = g.str("general.architecture")?;
        if arch != FILM_ARCH {
            return Err(format!("expected {FILM_ARCH}, got {arch}"));
        }
        let version = g.u32("film.version")?;
        if version != FILM_VERSION {
            return Err(format!("unsupported film version {version}"));
        }
        let voice = g.str("film.voice")?.to_owned();
        let anchor_voice = g.usize("film.anchor_voice")?;
        let c = FilmConfig {
            channels: g.usize("film.channels")?,
            predictor_channels: g.usize("film.predictor_channels")?,
            encoder_layers: g.usize("film.encoder_layers")?,
            prosody_layers: g.usize("film.prosody_layers")?,
            acoustic_layers: g.usize("film.acoustic_layers")?,
            harmonic_out_dim: g.usize("film.harmonic_out_dim")?,
            noise_out_dim: g.usize("film.noise_out_dim")?,
            encoder_rank: g.usize("film.encoder_rank")?,
            prosody_rank: g.usize("film.prosody_rank")?,
            acoustic_rank: g.usize("film.acoustic_rank")?,
            vocoder_rank: g.usize("film.vocoder_rank")?,
        };

        let encoder_films = (0..c.encoder_layers)
            .map(|k| read_affine(g, &format!("encoder_films.{k}"), c.channels))
            .collect::<Result<Vec<_>, _>>()?;
        let encoder_lr = if c.encoder_rank > 0 {
            Some(
                (0..c.encoder_layers)
                    .map(|k| read_lr(g, &format!("encoder_lr.{k}"), c.channels, c.channels, c.encoder_rank))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };

        let prosody_films = (0..c.prosody_layers)
            .map(|k| read_affine(g, &format!("prosody_films.{k}"), c.channels))
            .collect::<Result<Vec<_>, _>>()?;
        let prosody_lr = if c.prosody_rank > 0 {
            Some(
                (0..c.prosody_layers)
                    .map(|k| read_lr(g, &format!("prosody_lr.{k}"), c.channels, c.channels, c.prosody_rank))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };

        let acoustic_films = (0..c.acoustic_layers)
            .map(|k| read_affine(g, &format!("acoustic_films.{k}"), c.channels))
            .collect::<Result<Vec<_>, _>>()?;
        let acoustic_lr = if c.acoustic_rank > 0 {
            Some(
                (0..c.acoustic_layers)
                    .map(|k| read_lr(g, &format!("acoustic_lr.{k}"), c.channels, c.channels, c.acoustic_rank))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };

        let harmonic_lr = if c.vocoder_rank > 0 {
            Some(read_lr(g, "harmonic_lr", c.channels, c.harmonic_out_dim, c.vocoder_rank)?)
        } else {
            None
        };
        let noise_lr = if c.vocoder_rank > 0 {
            Some(read_lr(g, "noise_lr", c.channels, c.noise_out_dim, c.vocoder_rank)?)
        } else {
            None
        };

        Ok(Self {
            voice,
            anchor_voice,
            token_voice_delta: read_vec(g, "token_voice_delta", c.channels)?,
            frame_voice_delta: read_vec(g, "frame_voice_delta", c.channels)?,
            encoder_films,
            encoder_lr,
            duration_film: read_affine(g, "duration_film", c.predictor_channels)?,
            duration_bias: read_vec(g, "duration_bias", 2)?,
            prosody_films,
            prosody_lr,
            prosody_out_film: read_affine(g, "prosody_out_film", c.channels)?,
            prosody_head_bias: read_vec(g, "prosody_head_bias", 3)?,
            prosody_proj_film: read_affine(g, "prosody_proj_film", c.channels)?,
            acoustic_films,
            acoustic_lr,
            acoustic_out_film: read_affine(g, "acoustic_out_film", c.channels)?,
            vocoder_in_film: read_affine(g, "vocoder_in_film", c.channels)?,
            harmonic_lr,
            harmonic_bias: read_vec(g, "harmonic_bias", c.harmonic_out_dim)?,
            noise_lr,
            noise_bias: read_vec(g, "noise_bias", c.noise_out_dim)?,
            config: c,
        })
    }

    pub fn validate_against(&self, c: &Config) -> Result<(), String> {
        let h_dim = c.cep_causal + c.cep_anti + c.hop / c.synth_hop;
        let n_dim = c.noise_cep + c.hop / c.noise_hop;
        let fc = &self.config;
        if fc.channels != c.channels
            || fc.predictor_channels != c.predictor
            || fc.encoder_layers != c.encoder_layers
            || fc.prosody_layers != c.prosody_layers
            || fc.acoustic_layers != c.acoustic_layers
            || fc.harmonic_out_dim != h_dim
            || fc.noise_out_dim != n_dim
        {
            return Err("FiLM adapter dimensions do not match trunk model".into());
        }
        if self.anchor_voice >= c.voices.len() {
            return Err(format!("FiLM anchor_voice {} out of range for trunk ({} voices)", self.anchor_voice, c.voices.len()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, Options};

    #[test]
    fn loads_and_synthesizes_with_v4_film_adapters_if_present() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let trunk_p = root.join("outputs/v4/luroufan-v4-trunk-q2_qat.gguf");
        let girl_p = root.join("outputs/v4/luroufan-v4-girl.film.gguf");
        let boy_p = root.join("outputs/v4/luroufan-v4-boy.film.gguf");
        let (Ok(trunk_b), Ok(girl_b), Ok(boy_b)) = (std::fs::read(trunk_p), std::fs::read(girl_p), std::fs::read(boy_p)) else {
            return;
        };
        let g = read_gguf(&trunk_b).expect("read trunk gguf");
        let model = Model::new(&g).expect("load trunk model");
        let girl = FilmAdapter::from_bytes(&girl_b).expect("load girl film");
        let boy = FilmAdapter::from_bytes(&boy_b).expect("load boy film");
        assert_eq!(girl.anchor_voice, 0);
        assert_eq!(boy.anchor_voice, 1);

        let ids = [1usize, 13, 34, 5, 81, 101, 2]; // <bos> b a #1 K AY <eos>
        let tones = [0usize, 0, 1, 0, 0, 6, 0];
        let opts = Options { voice: 0, speed: 1.0, pitch_shift: 0.0, pitch_range: 1.0, seed: 42 };
        let o_girl = model.synthesize_with_film::<String>(&ids, &tones, &opts, Some(&girl), None, None, Ok).expect("girl synth");
        let o_boy = model.synthesize_with_film::<String>(&ids, &tones, &opts, Some(&boy), None, None, Ok).expect("boy synth");
        assert!(!o_girl.audio.is_empty() && !o_boy.audio.is_empty());
        assert!(o_girl.audio.iter().all(|v| v.is_finite()));
        assert!(o_boy.audio.iter().all(|v| v.is_finite()));
        let diff: f32 = o_girl.audio.iter().zip(&o_boy.audio).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(diff > 1e-3, "girl and boy FiLM outputs should differ");
    }
}

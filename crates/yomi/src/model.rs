//! Pure-Rust inference for `luroufan-yomi` (Traditional Chinese -> Taiwan syllable, tone, break).
//! Factorized char embedding + Pre-LN RoPE Transformer + 3 heads (`syl_head`, `tone_head`, `break_head`).
//! Uses `chibi-core` GGUF tensors (`F32`, `F16`, `Q8_0`, `Q4_1`, `Q2_LM`).

use std::collections::HashMap;
use std::f32::consts::PI;

use chibi_core::gguf::{Gguf, read};
use chibi_core::integer::Matrix;
use chibi_core::linear::row_of;
use chibi_core::ops::{add, dot, gelu, layer_norm, softmax};
use chibi_core::weights::Weights;

pub const ARCH: &str = "luroufan-yomi";
pub const LAYOUT: u32 = 1;

struct OwnedAlignedBytes {
    ptr: *mut [u32],
    byte_len: usize,
}

impl OwnedAlignedBytes {
    fn from_slice(bytes: &[u8]) -> Self {
        let word_len = bytes.len().div_ceil(4).max(1);
        let mut words = vec![0u32; word_len].into_boxed_slice();
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    words.as_mut_ptr().cast::<u8>(),
                    bytes.len(),
                );
            }
        }
        Self {
            ptr: Box::into_raw(words),
            byte_len: bytes.len(),
        }
    }

    unsafe fn as_bytes_static(&self) -> &'static [u8] {
        let base = (self.ptr as *const u32).cast::<u8>();
        unsafe { std::slice::from_raw_parts(base, self.byte_len) }
    }
}

impl Drop for OwnedAlignedBytes {
    fn drop(&mut self) {
        unsafe {
            drop(Box::from_raw(self.ptr));
        }
    }
}

unsafe impl Send for OwnedAlignedBytes {}
unsafe impl Sync for OwnedAlignedBytes {}

struct Linear<'a> {
    w: Matrix<'a>,
    b: Option<&'a [f32]>,
    inputs: usize,
    outputs: usize,
}

impl Linear<'_> {
    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        self.w.apply(x, self.b, rows, self.inputs, self.outputs)
    }
}

struct Norm<'a> {
    w: &'a [f32],
    b: &'a [f32],
}

impl Norm<'_> {
    fn apply(&self, x: &[f32], rows: usize, d: usize, _eps: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * d];
        for r in 0..rows {
            let src = &x[r * d..(r + 1) * d];
            let dst = &mut out[r * d..(r + 1) * d];
            dst.copy_from_slice(src);
            layer_norm(dst, self.w, self.b);
        }
        out
    }
}

fn apply_rope(vec: &mut [f32], n: usize, heads: usize, dh: usize, rope_base: f32) {
    let half = dh / 2;
    let d = heads * dh;
    for pos in 0..n {
        for h in 0..heads {
            let base = pos * d + h * dh;
            for i in 0..half {
                let freq = 1.0 / rope_base.powf((2 * i) as f32 / dh as f32);
                let angle = pos as f32 * freq;
                let (sin, cos) = angle.sin_cos();
                let x0 = vec[base + i];
                let x1 = vec[base + i + half];
                vec[base + i] = x0 * cos - x1 * sin;
                vec[base + i + half] = x0 * sin + x1 * cos;
            }
        }
    }
}

struct Layer<'a> {
    norm1: Norm<'a>,
    qkv: Linear<'a>,
    out_proj: Linear<'a>,
    norm2: Norm<'a>,
    ff1: Linear<'a>,
    ff2: Linear<'a>,
}

impl Layer<'_> {
    fn forward(&self, x: &[f32], n: usize, d: usize, heads: usize, ff: usize, _eps: f32, rope_base: f32) -> Vec<f32> {
        let h1 = self.norm1.apply(x, n, d, _eps);
        let qkv = self.qkv.apply(&h1, n);
        let dh = d / heads;
        let mut q = vec![0.0f32; n * d];
        let mut k = vec![0.0f32; n * d];
        let mut v = vec![0.0f32; n * d];
        for r in 0..n {
            let row = &qkv[r * 3 * d..(r + 1) * 3 * d];
            q[r * d..(r + 1) * d].copy_from_slice(&row[..d]);
            k[r * d..(r + 1) * d].copy_from_slice(&row[d..2 * d]);
            v[r * d..(r + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
        }
        apply_rope(&mut q, n, heads, dh, rope_base);
        apply_rope(&mut k, n, heads, dh, rope_base);

        let scale = 1.0 / (dh as f32).sqrt();
        let mut ctx = vec![0.0f32; n * d];
        let mut scores = vec![0.0f32; n];
        for head in 0..heads {
            let off = head * dh;
            for i in 0..n {
                let qi = &q[i * d + off..i * d + off + dh];
                for j in 0..n {
                    let kj = &k[j * d + off..j * d + off + dh];
                    scores[j] = dot(qi, kj);
                }
                softmax(&mut scores, scale);
                let dst = &mut ctx[i * d + off..i * d + off + dh];
                for j in 0..n {
                    let w = scores[j];
                    let vj = &v[j * d + off..j * d + off + dh];
                    for c in 0..dh {
                        dst[c] += w * vj[c];
                    }
                }
            }
        }
        let attn_out = self.out_proj.apply(&ctx, n);
        let mut resid = x.to_vec();
        add(&mut resid, &attn_out);

        let h2 = self.norm2.apply(&resid, n, d, _eps);
        let mut mid = self.ff1.apply(&h2, n);
        gelu(&mut mid);
        let _ = ff;
        let ff_out = self.ff2.apply(&mid, n);
        add(&mut resid, &ff_out);
        resid
    }
}

struct Inner<'a> {
    emb_dim: usize,
    d: usize,
    heads: usize,
    ff: usize,
    max_chars: usize,
    eps: f32,
    rope_base: f32,
    char_to_id: HashMap<char, usize>,
    unk_id: usize,
    base_syllables: Vec<String>,
    embed: Weights<'a>,
    embed_proj: Linear<'a>,
    layers: Vec<Layer<'a>>,
    final_norm: Norm<'a>,
    syl_head: Linear<'a>,
    tone_head: Linear<'a>,
    break_head: Linear<'a>,
}

fn get_f32<'a>(file: &Gguf<'a>, name: &str, expected_len: usize) -> Result<&'a [f32], String> {
    let t = file.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let arr = t.weights.as_f32().ok_or_else(|| format!("{name} must be float32"))?;
    if arr.len() != expected_len {
        return Err(format!("{name}: expected {expected_len} floats, got {}", arr.len()));
    }
    Ok(arr)
}

fn get_linear<'a>(
    file: &Gguf<'a>,
    w_name: &str,
    b_name: Option<&str>,
    inputs: usize,
    outputs: usize,
) -> Result<Linear<'a>, String> {
    let tw = file.tensors.get(w_name).ok_or_else(|| format!("missing tensor {w_name}"))?;
    if tw.shape != [outputs, inputs] {
        return Err(format!("{w_name}: expected shape [{outputs}, {inputs}], got {:?}", tw.shape));
    }
    let b = match b_name {
        Some(bn) => Some(get_f32(file, bn, outputs)?),
        None => None,
    };
    Ok(Linear {
        w: Matrix::new(tw.weights, outputs, inputs),
        b,
        inputs,
        outputs,
    })
}

fn get_norm<'a>(file: &Gguf<'a>, prefix: &str, d: usize) -> Result<Norm<'a>, String> {
    Ok(Norm {
        w: get_f32(file, &format!("{prefix}.weight"), d)?,
        b: get_f32(file, &format!("{prefix}.bias"), d)?,
    })
}

#[derive(Debug, Clone)]
pub struct YomiPrediction {
    pub syl_ids: Vec<usize>,
    pub tones: Vec<u8>,
    pub breaks: Vec<u8>,
    pub break_probs: Vec<f32>,
    pub is_oov: Vec<bool>,
}

pub struct YomiModel {
    _owned: OwnedAlignedBytes,
    inner: Inner<'static>,
}

impl YomiModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let owned = OwnedAlignedBytes::from_slice(bytes);
        // SAFETY: `owned` is kept alive and immutable inside `Self` and dropped after `inner` fields.
        let static_bytes = unsafe { owned.as_bytes_static() };
        let file = read(static_bytes)?;
        file.require_layout(ARCH, LAYOUT)?;

        let p = format!("{ARCH}.");
        let emb_dim = file.usize(&format!("{p}emb"))?;
        let d = file.usize(&format!("{p}d"))?;
        let n_layers = file.usize(&format!("{p}layers"))?;
        let ff = file.usize(&format!("{p}ff"))?;
        let heads = file.usize(&format!("{p}heads"))?;
        let max_chars = file.usize(&format!("{p}max_chars"))?;
        let eps = file.f32(&format!("{p}layer_norm_eps"))?;
        let rope_base = file.f32(&format!("{p}rope_base")).unwrap_or(10_000.0);
        let chars = file.strings(&format!("{p}chars"))?;
        let base_syllables = file.strings(&format!("{p}syllables"))?;

        let mut char_to_id = HashMap::with_capacity(chars.len());
        let mut unk_id = 1usize;
        for (i, s) in chars.iter().enumerate() {
            if s == "<unk>" {
                unk_id = i;
            } else if s.chars().count() == 1 {
                char_to_id.insert(s.chars().next().unwrap(), i);
            }
        }

        let embed_t = file.tensors.get("embed.weight").ok_or_else(|| "missing tensor embed.weight".to_string())?;
        if embed_t.shape != [chars.len(), emb_dim] {
            return Err(format!("embed.weight shape mismatch: {:?}", embed_t.shape));
        }
        let embed_proj = get_linear(&file, "embed_proj.weight", None, emb_dim, d)?;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let lp = format!("layers.{l}");
            layers.push(Layer {
                norm1: get_norm(&file, &format!("{lp}.norm1"), d)?,
                qkv: get_linear(&file, &format!("{lp}.qkv.weight"), Some(&format!("{lp}.qkv.bias")), d, 3 * d)?,
                out_proj: get_linear(&file, &format!("{lp}.out.weight"), Some(&format!("{lp}.out.bias")), d, d)?,
                norm2: get_norm(&file, &format!("{lp}.norm2"), d)?,
                ff1: get_linear(&file, &format!("{lp}.ff1.weight"), Some(&format!("{lp}.ff1.bias")), d, ff)?,
                ff2: get_linear(&file, &format!("{lp}.ff2.weight"), Some(&format!("{lp}.ff2.bias")), ff, d)?,
            });
        }
        let final_norm = get_norm(&file, "final_norm", d)?;
        let syl_head = get_linear(&file, "syl_head.weight", Some("syl_head.bias"), d, base_syllables.len())?;
        let tone_head = get_linear(&file, "tone_head.weight", Some("tone_head.bias"), d, 6)?;
        let break_head = get_linear(&file, "break_head.weight", Some("break_head.bias"), d, 3)?;

        let _ = PI;
        Ok(Self {
            _owned: owned,
            inner: Inner {
                emb_dim,
                d,
                heads,
                ff,
                max_chars,
                eps,
                rope_base,
                char_to_id,
                unk_id,
                base_syllables,
                embed: embed_t.weights,
                embed_proj,
                layers,
                final_norm,
                syl_head,
                tone_head,
                break_head,
            },
        })
    }

    pub fn base_syllables(&self) -> &[String] {
        &self.inner.base_syllables
    }

    pub fn max_chars(&self) -> usize {
        self.inner.max_chars
    }

    pub fn predict(&self, text: &str) -> YomiPrediction {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return YomiPrediction {
                syl_ids: Vec::new(),
                tones: Vec::new(),
                breaks: Vec::new(),
                break_probs: Vec::new(),
                is_oov: Vec::new(),
            };
        }
        let inner = &self.inner;
        let max_c = inner.max_chars.max(1);
        let mut syl_ids = vec![0usize; n];
        let mut tones = vec![0u8; n];
        let mut breaks = vec![0u8; n];
        let mut break_probs = vec![0.0f32; n];
        let mut is_oov = vec![false; n];

        let mut start = 0usize;
        while start < n {
            let end = (start + max_c).min(n);
            let len = end - start;
            let mut emb_buf = vec![0.0f32; len * inner.emb_dim];
            for (i, &ch) in chars[start..end].iter().enumerate() {
                let id = match inner.char_to_id.get(&ch) {
                    Some(&id) => id,
                    None => {
                        is_oov[start + i] = true;
                        inner.unk_id
                    }
                };
                row_of(&inner.embed, id, inner.emb_dim, &mut emb_buf[i * inner.emb_dim..(i + 1) * inner.emb_dim]);
            }
            let mut h = inner.embed_proj.apply(&emb_buf, len);
            for layer in &inner.layers {
                h = layer.forward(&h, len, inner.d, inner.heads, inner.ff, inner.eps, inner.rope_base);
            }
            let h = inner.final_norm.apply(&h, len, inner.d, inner.eps);

            let syl_logits = inner.syl_head.apply(&h, len);
            let tone_logits = inner.tone_head.apply(&h, len);
            let brk_logits = inner.break_head.apply(&h, len);

            let n_syl = inner.base_syllables.len();
            for i in 0..len {
                let srow = &syl_logits[i * n_syl..(i + 1) * n_syl];
                let mut best_s = 0usize;
                let mut best_sv = f32::NEG_INFINITY;
                for (k, &v) in srow.iter().enumerate() {
                    if v > best_sv {
                        best_sv = v;
                        best_s = k;
                    }
                }
                let trow = &tone_logits[i * 6..(i + 1) * 6];
                let mut best_t = 0u8;
                let mut best_tv = f32::NEG_INFINITY;
                for (k, &v) in trow.iter().enumerate() {
                    if v > best_tv {
                        best_tv = v;
                        best_t = k as u8;
                    }
                }
                let brow = &brk_logits[i * 3..(i + 1) * 3];
                let mut best_b = 0u8;
                let mut best_bv = f32::NEG_INFINITY;
                for (k, &v) in brow.iter().enumerate() {
                    if v > best_bv {
                        best_bv = v;
                        best_b = k as u8;
                    }
                }
                let max_b = brow[0].max(brow[1]).max(brow[2]);
                let e0 = (brow[0] - max_b).exp();
                let e1 = (brow[1] - max_b).exp();
                let e2 = (brow[2] - max_b).exp();
                let p_break = (e1 + e2) / (e0 + e1 + e2);
                syl_ids[start + i] = best_s;
                tones[start + i] = best_t;
                breaks[start + i] = best_b;
                break_probs[start + i] = p_break;
            }
            start = end;
        }
        YomiPrediction {
            syl_ids,
            tones,
            breaks,
            break_probs,
            is_oov,
        }
    }
}

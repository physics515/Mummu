//! Kokoro-82M text-to-speech (StyleTTS2 + iSTFTNet), from scratch.
//!
//! Input: phoneme token ids (Kokoro's 178-symbol vocab, **without** the two
//! `0` pads — [`Kokoro::synth`] adds them), a 256-float voice style row
//! (`ref_s`; rows 0..128 drive the decoder, 128..256 the prosody predictor) and
//! a speed. Output: 24 kHz mono PCM plus the per-token frame durations
//! (one frame = 600 samples = 25 ms at 1×, pads included).
//!
//! The graph follows `hexgrad/kokoro` `KModel.forward_with_tokens` op for op:
//!
//! 1. **PL-BERT** (ALBERT: 128-dim embeddings → 768, one shared layer run 12×,
//!    `gelu_new`) → `bert_encoder` (768 → 512).
//! 2. **Duration encoder**: 3 × (BiLSTM → `AdaLayerNorm`), style concatenated
//!    on every step; a BiLSTM + linear head gives 50 sigmoid bins per token,
//!    summed and divided by speed, rounded half-to-even, clamped ≥ 1.
//! 3. The alignment is a hard repeat of each token's column (`select` with
//!    host-built indices — the same as `d @ pred_aln_trg`).
//! 4. **F0 / energy**: shared BiLSTM → 3 `AdainResBlk1d` each (one upsamples
//!    ×2) → 1×1 conv.
//! 5. **Text encoder**: embedding → 3 × (conv5, `LayerNorm`, leaky 0.2) → BiLSTM.
//! 6. **Decoder**: `AdainResBlk1d` stack → iSTFTNet generator (two transposed
//!    conv upsamples ×10 ×6, three `AdaINResBlock1` per stage with Snake
//!    activations, harmonic-plus-noise source from F0, STFT 20/5 in and
//!    iSTFT 20/5 out).
//!
//! Weight-norm (`weight_g`/`weight_v`) is folded at load. The checkpoint is
//! the official `kokoro-v1_0.pth` (nested `{bert, bert_encoder, predictor,
//! text_encoder, decoder}` state dicts, `module.` prefixed), read with
//! burn-store's PyTorch reader — no conversion step.
//!
//! The sine source runs on the host (it needs F0 on the host anyway, and is
//! ~10 flops per output sample); everything else is device tensors, so the
//! same code runs on burn-flex and wgpu. Batch size is 1.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

use burn::tensor::module::{conv_transpose1d, conv1d};
use crate::flex::conv_i8::Moments;
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData, activation};

/// Output sample rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Floats per voice style row.
pub const STYLE_DIM: usize = 256;
/// Output samples per duration frame (2 × 10 × 6 × 5).
pub const SAMPLES_PER_FRAME: usize = 600;
/// Most token ids per call, pads included (ALBERT's position table).
pub const MAX_TOKENS: usize = 512;

const STYLE_HALF: usize = 128;
const N_FFT: usize = 20;
const HOP: usize = 5;
const UPSAMPLE: usize = 300; // 10 * 6 * 5: F0 frames (2 per duration frame) → samples
const HARMONICS: usize = 9;

/// Errors from loading or running Kokoro.
#[derive(Debug, thiserror::Error)]
pub enum KokoroError {
    #[error("kokoro weights: {0}")]
    Weights(String),
    #[error("kokoro input: {0}")]
    Input(String),
    #[error("kokoro readback: {0}")]
    Readback(String),
}

type Res<T> = Result<T, KokoroError>;

// ---------------------------------------------------------------- weights

struct Weights {
    map: HashMap<String, (Vec<usize>, Vec<f32>)>,
    device: Device,
}

impl Weights {
    fn open(path: &Path, device: &Device) -> Res<Self> {
        let err = |e: String| KokoroError::Weights(format!("{}: {e}", path.display()));
        let reader =
            burn_store::pytorch::PytorchReader::new(path).map_err(|e| err(e.to_string()))?;
        let mut map = HashMap::new();
        for (key, t) in reader.into_tensors() {
            let data =
                burn_store::bridge::into_data(t).map_err(|e| err(format!("{key}: {e:?}")))?;
            let shape = data.shape.to_vec();
            let vals = data
                .convert::<f32>()
                .try_into_vec::<f32>()
                .map_err(|e| err(format!("{key}: {e:?}")))?;
            // `bert.module.embeddings...` → `bert.embeddings...`
            map.insert(key.replacen(".module.", ".", 1), (shape, vals));
        }
        Ok(Self {
            map,
            device: device.clone(),
        })
    }

    fn raw(&mut self, key: &str) -> Res<(Vec<usize>, Vec<f32>)> {
        self.map
            .remove(key)
            .ok_or_else(|| KokoroError::Weights(format!("missing tensor `{key}`")))
    }

    fn has(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    fn up<const D: usize>(&self, shape: [usize; D], v: Vec<f32>) -> Tensor<D> {
        Tensor::from_data(
            TensorData::new(v, shape),
            (&self.device, crate::backend::float_dtype(&self.device)),
        )
    }

    fn t1(&mut self, key: &str) -> Res<Tensor<1>> {
        let (s, v) = self.raw(key)?;
        let n = s.iter().product();
        Ok(self.up([n], v))
    }

    fn t3(&mut self, key: &str) -> Res<Tensor<3>> {
        let (s, v) = self.raw(key)?;
        let shape: [usize; 3] = s
            .clone()
            .try_into()
            .map_err(|_| KokoroError::Weights(format!("`{key}`: expected rank 3, got {s:?}")))?;
        Ok(self.up(shape, v))
    }

    /// A rank-2 `[out, in]` matrix, uploaded transposed as `[in, out]`.
    fn mat_t(&mut self, key: &str) -> Res<Tensor<2>> {
        let (s, v) = self.raw(key)?;
        if s.len() != 2 {
            return Err(KokoroError::Weights(format!(
                "`{key}`: expected rank 2, got {s:?}"
            )));
        }
        let (o, i) = (s[0], s[1]);
        let mut t = vec![0.0; v.len()];
        for r in 0..o {
            for c in 0..i {
                t[c * o + r] = v[r * i + c];
            }
        }
        Ok(self.up([i, o], t))
    }

    /// A conv weight: plain `.weight`, or weight-norm `.weight_g`/`.weight_v`
    /// folded as `g * v / ||v||` (norm over every dim but 0, PyTorch's default).
    fn conv_w(&mut self, prefix: &str) -> Res<Tensor<3>> {
        let plain = format!("{prefix}.weight");
        if self.has(&plain) {
            return self.t3(&plain);
        }
        let (gs, g) = self.raw(&format!("{prefix}.weight_g"))?;
        let (vs, mut v) = self.raw(&format!("{prefix}.weight_v"))?;
        let rows = vs[0];
        if gs.iter().product::<usize>() != rows || vs.len() != 3 {
            return Err(KokoroError::Weights(format!(
                "`{prefix}`: weight-norm shapes {gs:?} / {vs:?}"
            )));
        }
        let per = v.len() / rows;
        for (r, chunk) in v.chunks_mut(per).enumerate() {
            let norm = chunk.iter().map(|x| x * x).sum::<f32>().sqrt();
            let k = g[r] / norm;
            chunk.iter_mut().for_each(|x| *x *= k);
        }
        Ok(self.up([vs[0], vs[1], vs[2]], v))
    }
}

// ---------------------------------------------------------------- layers

struct Lin {
    w: Tensor<2>, // [in, out]
    b: Option<Tensor<1>>,
}

impl Lin {
    fn load(w: &mut Weights, p: &str) -> Res<Self> {
        let b = format!("{p}.bias");
        let bias = if w.has(&b) { Some(w.t1(&b)?) } else { None };
        Ok(Self {
            w: w.mat_t(&format!("{p}.weight"))?,
            b: bias,
        })
    }

    fn fwd(&self, x: Tensor<2>) -> Tensor<2> {
        let y = x.matmul(self.w.clone());
        match &self.b {
            Some(b) => y + b.clone().unsqueeze::<2>(),
            None => y,
        }
    }
}

struct Conv {
    w: Tensor<3>,
    b: Option<Tensor<1>>,
    opt: ConvOptions<1>,
    half: Option<Half>,
    int8: Option<crate::flex::conv_i8::QConv1d>,
    /// While calibrating: running per-input-channel `max |x|`.
    calib: Option<std::sync::Mutex<Vec<f32>>>,
    /// Calibrated per-input-channel `max |x|` (kept for export).
    amax: Option<Vec<f32>>,
}

/// f16 copies of a conv's weight and bias (see [`Kokoro::set_half_vocoder`]).
struct Half {
    w: Tensor<3>,
    b: Option<Tensor<1>>,
}

impl Half {
    fn of(w: &Tensor<3>, b: &Option<Tensor<1>>) -> Self {
        Self {
            w: w.clone().cast(FloatDType::F16),
            b: b.clone().map(|b| b.cast(FloatDType::F16)),
        }
    }
}

impl Conv {
    fn load(w: &mut Weights, p: &str, stride: usize, pad: usize, dil: usize) -> Res<Self> {
        let b = format!("{p}.bias");
        let bias = if w.has(&b) { Some(w.t1(&b)?) } else { None };
        Ok(Self {
            w: w.conv_w(p)?,
            b: bias,
            opt: ConvOptions::new([stride], [pad], [dil], 1),
            half: None,
            int8: None,
            calib: None,
            amax: None,
        })
    }

    fn same(w: &mut Weights, p: &str, k: usize, dil: usize) -> Res<Self> {
        Self::load(w, p, 1, (k * dil - dil) / 2, dil)
    }

    fn set_half(&mut self, on: bool) {
        self.half = on.then(|| Half::of(&self.w, &self.b));
    }

    /// Int8 host kernel for stride-1 convs; others keep their current path.
    fn set_int8(&mut self, on: bool) -> Res<()> {
        self.int8 = None;
        if !on || self.opt.stride[0] != 1 {
            return Ok(());
        }
        let [co, ci, k] = self.w.dims();
        let w = readback(self.w.clone())?;
        let b = self.b.clone().map(readback).transpose()?;
        let (dil, pad) = (self.opt.dilation[0], self.opt.padding[0]);
        if let Some(m) = self.calib.take() {
            self.amax = Some(m.into_inner().expect("calib lock"));
        }
        self.int8 = Some(match self.amax.clone() {
            Some(a) if a.iter().any(|v| *v > 0.0) => {
                crate::flex::conv_i8::QConv1d::new_smoothed(
                    &w,
                    b.as_deref(),
                    co,
                    ci,
                    k,
                    dil,
                    pad,
                    &a,
                    smooth_alpha(),
                )
            }
            _ => crate::flex::conv_i8::QConv1d::new(&w, b.as_deref(), co, ci, k, dil, pad),
        });
        Ok(())
    }

    /// Start (or stop) recording input channel maxima for [`Self::set_int8`].
    fn set_calib(&mut self, on: bool) {
        self.calib = on.then(|| std::sync::Mutex::new(vec![0.0; self.w.dims()[1]]));
    }

    fn fwd(&self, x: Tensor<3>) -> Tensor<3> {
        if let Some(m) = &self.calib {
            let [_, ci, t] = x.dims();
            let h = readback(x.clone()).expect("calib readback");
            let mut m = m.lock().expect("calib lock");
            for c in 0..ci {
                for v in &h[c * t..(c + 1) * t] {
                    m[c] = m[c].max(v.abs());
                }
            }
        }
        if let Some(q) = &self.int8 {
            let device = x.device();
            let [_, _, t] = x.dims();
            let y = q.forward(&readback(x).expect("conv input readback"), t);
            let n = q.out_len(t);
            let co = y.len() / n;
            return Tensor::<1>::from_data(
                TensorData::new(y, [co * n]),
                (&device, crate::backend::float_dtype(&device)),
            )
            .reshape([1, co, n]);
        }
        match &self.half {
            None => conv1d(x, self.w.clone(), self.b.clone(), self.opt.clone()),
            Some(h) => conv1d(
                x.cast(FloatDType::F16),
                h.w.clone(),
                h.b.clone(),
                self.opt.clone(),
            )
            .cast(FloatDType::F32),
        }
    }
}

/// SmoothQuant migration strength (`MUMMU_SMOOTH_ALPHA`, default 0.5).
fn smooth_alpha() -> f32 {
    std::env::var("MUMMU_SMOOTH_ALPHA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.5)
}

struct ConvT {
    w: Tensor<3>,
    b: Option<Tensor<1>>,
    opt: ConvTransposeOptions<1>,
    half: Option<Half>,
}

impl ConvT {
    fn load(
        w: &mut Weights,
        p: &str,
        stride: usize,
        pad: usize,
        pad_out: usize,
        groups: usize,
    ) -> Res<Self> {
        let b = format!("{p}.bias");
        let bias = if w.has(&b) { Some(w.t1(&b)?) } else { None };
        Ok(Self {
            w: w.conv_w(p)?,
            b: bias,
            opt: ConvTransposeOptions::new([stride], [pad], [pad_out], [1], groups),
            half: None,
        })
    }

    fn set_half(&mut self, on: bool) {
        self.half = on.then(|| Half::of(&self.w, &self.b));
    }

    fn fwd(&self, x: Tensor<3>) -> Tensor<3> {
        match &self.half {
            None => conv_transpose1d(x, self.w.clone(), self.b.clone(), self.opt.clone()),
            Some(h) => conv_transpose1d(
                x.cast(FloatDType::F16),
                h.w.clone(),
                h.b.clone(),
                self.opt.clone(),
            )
            .cast(FloatDType::F32),
        }
    }
}

/// Normalize over the last dim (biased variance), no affine.
fn norm_last<const D: usize>(x: Tensor<D>, eps: f64) -> Tensor<D> {
    let (var, mean) = x.clone().var_mean_bias(D - 1);
    (x - mean) / var.add_scalar(eps).sqrt()
}

struct LayerNorm {
    g: Tensor<1>,
    b: Tensor<1>,
    eps: f64,
}

impl LayerNorm {
    fn load(w: &mut Weights, p: &str, wname: &str, bname: &str, eps: f64) -> Res<Self> {
        Ok(Self {
            g: w.t1(&format!("{p}.{wname}"))?,
            b: w.t1(&format!("{p}.{bname}"))?,
            eps,
        })
    }

    /// `x`: `[T, C]`.
    fn fwd(&self, x: Tensor<2>) -> Tensor<2> {
        norm_last(x, self.eps) * self.g.clone().unsqueeze::<2>() + self.b.clone().unsqueeze::<2>()
    }
}

/// Style-conditioned affine: `fc(s)` → `(gamma, beta)`, each `[C]` as `[1, C]`.
fn style_affine(fc: &Lin, s: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let h = fc.fwd(s.clone()); // [1, 2C]
    let c = h.dims()[1] / 2;
    (h.clone().slice([0..1, 0..c]), h.slice([0..1, c..2 * c]))
}

/// `AdaIN1d`: instance norm over time (eps 1e-5; the checkpoint's affine is
/// identity), then `(1 + gamma) * x + beta`. `x`: `[1, C, T]`.
fn adain(fc: &Lin, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
    let (g, b) = style_affine(fc, s);
    let c = g.dims()[1];
    // Fold norm and affine into a per-channel scale and shift so the
    // full-length tensor is touched twice (stats, then one mul-add) instead of
    // four times.
    let (var, mean) = x.clone().var_mean_bias(2);
    let scale = g.add_scalar(1.0).reshape([1, c, 1]) / var.add_scalar(1e-5).sqrt();
    let shift = b.reshape([1, c, 1]) - mean * scale.clone();
    x * scale + shift
}

/// `AdaLayerNorm` over channels. `x`: `[T, C]`.
fn ada_layer_norm(fc: &Lin, x: Tensor<2>, s: &Tensor<2>) -> Tensor<2> {
    let (g, b) = style_affine(fc, s);
    norm_last(x, 1e-5) * g.add_scalar(1.0) + b
}

/// Snake: `x + sin(a x)^2 / a`, `a`: `[1, C, 1]`.
fn snake(x: Tensor<3>, a: &Tensor<3>) -> Tensor<3> {
    let s = (x.clone() * a.clone()).sin();
    x + s.clone() * s * a.clone().recip()
}

/// Nearest-neighbour ×2 along time. `[1, C, T]` → `[1, C, 2T]`.
fn nearest2(x: Tensor<3>) -> Tensor<3> {
    let [b, c, t] = x.dims();
    x.unsqueeze_dim::<4>(3)
        .expand([b, c, t, 2])
        .reshape([b, c, 2 * t])
}

/// `[T, C]` ↔ `[1, C, T]`.
fn to_nct(x: Tensor<2>) -> Tensor<3> {
    x.transpose().unsqueeze::<3>()
}
fn to_tc(x: Tensor<3>) -> Tensor<2> {
    let [_, c, t] = x.dims();
    x.reshape([c, t]).transpose()
}

/// Bidirectional single-layer LSTM (PyTorch gate order i, f, g, o).
struct BiLstm {
    wih: Tensor<2>, // [in, 8H]: forward 4H | reverse 4H
    b: Tensor<1>,   // [8H]: b_ih + b_hh, both directions
    /// Recurrent weights on the host, row-major `[2][H][4H]`.
    whh_host: Vec<f32>,
    h: usize,
}

/// One LSTM direction on the host. `xw`: `[T][4H]` input projections (with
/// bias), already in step order; `whh`: `[H][4H]`. Returns `[T][H]`.
fn lstm_dir(xw: &[f32], whh: &[f32], hh: usize) -> Vec<f32> {
    let h4 = 4 * hh;
    let t = xw.len() / h4;
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut h = vec![0.0f32; hh];
    let mut c = vec![0.0f32; hh];
    let mut g = vec![0.0f32; h4];
    let mut out = vec![0.0f32; t * hh];
    for step in 0..t {
        g.copy_from_slice(&xw[step * h4..(step + 1) * h4]);
        // g += h · Whh as a sum of scaled rows: contiguous axpy, vectorised.
        for (k, &hk) in h.iter().enumerate() {
            if hk != 0.0 {
                let row = &whh[k * h4..(k + 1) * h4];
                for (gj, wj) in g.iter_mut().zip(row) {
                    *gj += hk * wj;
                }
            }
        }
        for j in 0..hh {
            let i = sig(g[j]);
            let f = sig(g[hh + j]);
            let gg = g[2 * hh + j].tanh();
            let o = sig(g[3 * hh + j]);
            c[j] = f * c[j] + i * gg;
            h[j] = o * c[j].tanh();
        }
        out[step * hh..(step + 1) * hh].copy_from_slice(&h);
    }
    out
}

impl BiLstm {
    fn load(w: &mut Weights, p: &str) -> Res<Self> {
        let f = w.mat_t(&format!("{p}.weight_ih_l0"))?;
        let r = w.mat_t(&format!("{p}.weight_ih_l0_reverse"))?;
        let hf = w.mat_t(&format!("{p}.weight_hh_l0"))?;
        let hr = w.mat_t(&format!("{p}.weight_hh_l0_reverse"))?;
        let b = Tensor::cat(
            vec![
                w.t1(&format!("{p}.bias_ih_l0"))? + w.t1(&format!("{p}.bias_hh_l0"))?,
                w.t1(&format!("{p}.bias_ih_l0_reverse"))?
                    + w.t1(&format!("{p}.bias_hh_l0_reverse"))?,
            ],
            0,
        );
        let h = hf.dims()[0];
        let whh = Tensor::stack::<3>(vec![hf, hr], 0);
        Ok(Self {
            wih: Tensor::cat(vec![f, r], 1),
            b,
            whh_host: readback(whh)?,
            h,
        })
    }

    /// `x`: `[T, in]` → `[T, 2H]` (forward | reverse). The input projection is
    /// one matmul on the device; the recurrence (tiny per-step matvecs that
    /// would otherwise be ~12 dispatches a step) runs on the host, the two
    /// directions in parallel.
    fn fwd(&self, x: Tensor<2>) -> Tensor<2> {
        let t = x.dims()[0];
        let device = x.device();
        let (hh, h4) = (self.h, 4 * self.h);
        let xw = readback(x.matmul(self.wih.clone()) + self.b.clone().unsqueeze::<2>())
            .expect("lstm readback"); // [T][8H]
        let dir = |d: usize| {
            let mut seq = Vec::with_capacity(t * h4);
            for step in 0..t {
                let s = if d == 0 { step } else { t - 1 - step };
                seq.extend_from_slice(&xw[s * 2 * h4 + d * h4..s * 2 * h4 + (d + 1) * h4]);
            }
            lstm_dir(&seq, &self.whh_host[d * hh * h4..(d + 1) * hh * h4], hh)
        };
        let (fo, ro) = rayon::join(|| dir(0), || dir(1));
        let mut out = vec![0.0f32; t * 2 * hh];
        for step in 0..t {
            out[step * 2 * hh..step * 2 * hh + hh].copy_from_slice(&fo[step * hh..(step + 1) * hh]);
            let rs = t - 1 - step;
            out[step * 2 * hh + hh..(step + 1) * 2 * hh]
                .copy_from_slice(&ro[rs * hh..(rs + 1) * hh]);
        }
        Tensor::<1>::from_data(
            TensorData::new(out, [t * 2 * hh]),
            (&device, crate::backend::float_dtype(&device)),
        )
        .reshape([t, 2 * hh])
    }
}

/// StyleTTS2 `AdainResBlk1d`.
struct AdainResBlk {
    norm1: Lin,
    norm2: Lin,
    conv1: Conv,
    conv2: Conv,
    conv1x1: Option<Conv>,
    pool: Option<ConvT>,
}

impl AdainResBlk {
    fn load(w: &mut Weights, p: &str, upsample: bool) -> Res<Self> {
        let sc = format!("{p}.conv1x1");
        let conv1x1 = if w.has(&format!("{sc}.weight_v")) || w.has(&format!("{sc}.weight")) {
            Some(Conv::load(w, &sc, 1, 0, 1)?)
        } else {
            None
        };
        let pool = if upsample {
            let (s, _) = w
                .map
                .get(&format!("{p}.pool.weight_v"))
                .ok_or_else(|| KokoroError::Weights(format!("missing `{p}.pool`")))?;
            let groups = s[0];
            Some(ConvT::load(w, &format!("{p}.pool"), 2, 1, 1, groups)?)
        } else {
            None
        };
        Ok(Self {
            norm1: Lin::load(w, &format!("{p}.norm1.fc"))?,
            norm2: Lin::load(w, &format!("{p}.norm2.fc"))?,
            conv1: Conv::same(w, &format!("{p}.conv1"), 3, 1)?,
            conv2: Conv::same(w, &format!("{p}.conv2"), 3, 1)?,
            conv1x1,
            pool,
        })
    }

    fn set_int8(&mut self, on: bool) -> Res<()> {
        self.conv1.set_int8(on)?;
        self.conv2.set_int8(on)?;
        if let Some(c) = &mut self.conv1x1 {
            c.set_int8(on)?;
        }
        Ok(())
    }

    fn convs_mut(&mut self) -> Vec<&mut Conv> {
        let mut v = vec![&mut self.conv1, &mut self.conv2];
        v.extend(self.conv1x1.as_mut());
        v
    }

    fn set_calib(&mut self, on: bool) {
        self.conv1.set_calib(on);
        self.conv2.set_calib(on);
        if let Some(c) = &mut self.conv1x1 {
            c.set_calib(on);
        }
    }

    fn fwd(&self, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
        let mut r = activation::leaky_relu(adain(&self.norm1, x.clone(), s), 0.2);
        if let Some(p) = &self.pool {
            r = p.fwd(r);
        }
        let r = self.conv1.fwd(r);
        let r = activation::leaky_relu(adain(&self.norm2, r, s), 0.2);
        let r = self.conv2.fwd(r);
        let mut sc = if self.pool.is_some() { nearest2(x) } else { x };
        if let Some(c) = &self.conv1x1 {
            sc = c.fwd(sc);
        }
        // torch.rsqrt(torch.tensor(2)) in f32
        (r + sc).mul_scalar(std::f32::consts::FRAC_1_SQRT_2)
    }
}

/// iSTFTNet `AdaINResBlock1` (Snake activations, dilations 1/3/5).
struct AdaInResBlock1 {
    convs1: Vec<Conv>,
    convs2: Vec<Conv>,
    adain1: Vec<Lin>,
    adain2: Vec<Lin>,
    alpha1: Vec<Tensor<3>>,
    alpha2: Vec<Tensor<3>>,
    /// Host copies of `alpha1`/`alpha2`, set with the int8 path.
    alpha_host: Option<[Vec<Vec<f32>>; 2]>,
}

/// Fast `sin` for the host Snake: reduce to `[-π/2, π/2]` branch-free, then a
/// degree-9 odd polynomial (|error| < 4e-6). Plain arithmetic and selects, so
/// LLVM vectorises the loops that call it.
#[inline(always)]
fn fast_sin(x: f32) -> f32 {
    const INV_2PI: f32 = 0.159_154_94;
    const PI2_HI: f32 = 6.283_185_5;
    const PI2_LO: f32 = -1.748_455_5e-7;
    const MAGIC: f32 = 12_582_912.0; // 1.5 · 2^23: round to nearest
    let k = (x * INV_2PI + MAGIC) - MAGIC;
    let r = (x - k * PI2_HI) - k * PI2_LO; // [-π, π]
    let half = std::f32::consts::FRAC_PI_2;
    let r = if r > half {
        std::f32::consts::PI - r
    } else if r < -half {
        -std::f32::consts::PI - r
    } else {
        r
    };
    let r2 = r * r;
    r * (1.0
        + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362_880.0)))))
}

/// Upload a host `[c][t]` buffer as `[1, c, t]`.
fn upload_ct(x: &[f32], c: usize, t: usize, device: &Device) -> Tensor<3> {
    Tensor::<1>::from_data(
        TensorData::new(x.to_vec(), [c * t]),
        (device, crate::backend::float_dtype(device)),
    )
    .reshape([1, c, t])
}

/// `[c][t]` → time-major `[t][c]`.
fn to_tm(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut y = vec![0.0f32; c * t];
    y.par_chunks_mut(c * 64).enumerate().for_each(|(b, out)| {
        for (i, row) in out.chunks_mut(c).enumerate() {
            let s = b * 64 + i;
            for (ch, v) in row.iter_mut().enumerate() {
                *v = x[ch * t + s];
            }
        }
    });
    y
}

/// Time-major `[t][c]` → `[c][t]`.
fn from_tm(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut y = vec![0.0f32; c * t];
    y.par_chunks_mut(t).enumerate().for_each(|(ch, row)| {
        for (s, v) in row.iter_mut().enumerate() {
            *v = x[s * c + ch];
        }
    });
    y
}

/// `snake(adain(x))` of a time-major `[t][c]` buffer (row stride `stride`)
/// with moments `st`, quantised straight into `q`'s input rows in one pass.
fn snake_quant(
    q: &crate::flex::conv_i8::QConv1d,
    x: &[f32],
    stride: usize,
    t: usize,
    st: &Moments,
    (g, b): (&[f32], &[f32]),
    alpha: &[f32],
) -> (Vec<i8>, Vec<f32>) {
    let c = q.ci();
    let (mean, var) = (&st.mean, st.var());
    let scale: Vec<f32> = (0..c)
        .map(|ch| (1.0 + g[ch]) / ((var[ch] as f32) + 1e-5).sqrt())
        .collect();
    let shift: Vec<f32> = (0..c)
        .map(|ch| b[ch] - mean[ch] as f32 * scale[ch])
        .collect();
    let inv_a: Vec<f32> = alpha.iter().map(|a| 1.0 / a).collect();
    q.quantise_tm(t, |s, row| {
        let src = &x[s * stride..s * stride + c];
        for ch in 0..c {
            let y = src[ch] * scale[ch] + shift[ch];
            let sn = fast_sin(alpha[ch] * y);
            row[ch] = y + sn * sn * inv_a[ch];
        }
    })
}

impl AdaInResBlock1 {
    fn load(w: &mut Weights, p: &str, k: usize) -> Res<Self> {
        let mut b = Self {
            convs1: vec![],
            convs2: vec![],
            adain1: vec![],
            adain2: vec![],
            alpha1: vec![],
            alpha2: vec![],
            alpha_host: None,
        };
        for (j, d) in [1, 3, 5].into_iter().enumerate() {
            b.convs1
                .push(Conv::same(w, &format!("{p}.convs1.{j}"), k, d)?);
            b.convs2
                .push(Conv::same(w, &format!("{p}.convs2.{j}"), k, 1)?);
            b.adain1.push(Lin::load(w, &format!("{p}.adain1.{j}.fc"))?);
            b.adain2.push(Lin::load(w, &format!("{p}.adain2.{j}.fc"))?);
            b.alpha1.push(w.t3(&format!("{p}.alpha1.{j}"))?);
            b.alpha2.push(w.t3(&format!("{p}.alpha2.{j}"))?);
        }
        Ok(b)
    }

    fn set_half(&mut self, on: bool) {
        for c in self.convs1.iter_mut().chain(&mut self.convs2) {
            c.set_half(on);
        }
    }

    fn set_int8(&mut self, on: bool) -> Res<()> {
        for c in self.convs1.iter_mut().chain(&mut self.convs2) {
            c.set_int8(on)?;
        }
        self.alpha_host = if on {
            let host = |v: &[Tensor<3>]| {
                v.iter()
                    .map(|a| readback(a.clone()))
                    .collect::<Res<Vec<_>>>()
            };
            Some([host(&self.alpha1)?, host(&self.alpha2)?])
        } else {
            None
        };
        Ok(())
    }

    /// Int8 path on a time-major `[t][c]` host buffer with moments `st`:
    /// adain + Snake fused with quantisation, convs on the int8 kernel, the
    /// residual and the next norm's moments in the conv epilogue.
    fn fwd_tm(&self, x: &[f32], t: usize, st: &Moments, s: &Tensor<2>) -> Vec<f32> {
        let alpha = self.alpha_host.as_ref().expect("int8 block");
        let mut xh = x.to_vec();
        let mut st = st.clone();
        let affine = |fc: &Lin| {
            let h = readback(fc.fwd(s.clone())).expect("style readback");
            let n = h.len() / 2;
            (h[..n].to_vec(), h[n..].to_vec())
        };
        for j in 0..3 {
            let (q1, q2) = (
                self.convs1[j].int8.as_ref().expect("int8 conv"),
                self.convs2[j].int8.as_ref().expect("int8 conv"),
            );
            let c = q1.ci();
            assert!(q2.co_padded() == c, "channels not a multiple of 8");
            let (g, b) = affine(&self.adain1[j]);
            let (xq, xs) = snake_quant(q1, &xh, c, t, &st, (&g, &b), &alpha[0][j]);
            let mut y = vec![0.0f32; t * q1.co_padded()];
            let st1 = q1.conv_into(&xq, &xs, t, &mut y, false);
            let (g, b) = affine(&self.adain2[j]);
            let (xq, xs) = snake_quant(q2, &y, q1.co_padded(), t, &st1, (&g, &b), &alpha[1][j]);
            st = q2.conv_into(&xq, &xs, t, &mut xh, true);
        }
        xh
    }

    /// Int8 path for one block on a device tensor.
    fn fwd_host(&self, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
        let device = x.device();
        let [_, c, t] = x.dims();
        let xh = to_tm(&readback(x).expect("resblock readback"), c, t);
        let st = Moments::of_tm(&xh, c, c, t);
        upload_ct(&from_tm(&self.fwd_tm(&xh, t, &st, s), c, t), c, t, &device)
    }

    fn fwd(&self, mut x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
        if self.alpha_host.is_some() {
            return self.fwd_host(x, s);
        }
        for j in 0..3 {
            let t = snake(adain(&self.adain1[j], x.clone(), s), &self.alpha1[j]);
            let t = self.convs1[j].fwd(t);
            let t = snake(adain(&self.adain2[j], t, s), &self.alpha2[j]);
            x = self.convs2[j].fwd(t) + x;
        }
        x
    }
}

// ---------------------------------------------------------------- blocks

struct Albert {
    word: Tensor<2>,
    pos: Tensor<2>,
    tok_type: Tensor<2>,
    emb_ln: LayerNorm,
    mapping: Lin,
    q: Lin,
    k: Lin,
    v: Lin,
    dense: Lin,
    attn_ln: LayerNorm,
    ffn: Lin,
    ffn_out: Lin,
    full_ln: LayerNorm,
    layers: usize,
    heads: usize,
}

impl Albert {
    fn load(w: &mut Weights, layers: usize, heads: usize) -> Res<Self> {
        let l = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let e2 = |w: &mut Weights, k: &str| -> Res<Tensor<2>> {
            let (s, v) = w.raw(k)?;
            Ok(w.up([s[0], s[1]], v))
        };
        Ok(Self {
            word: e2(w, "bert.embeddings.word_embeddings.weight")?,
            pos: e2(w, "bert.embeddings.position_embeddings.weight")?,
            tok_type: e2(w, "bert.embeddings.token_type_embeddings.weight")?,
            emb_ln: LayerNorm::load(w, "bert.embeddings.LayerNorm", "weight", "bias", 1e-12)?,
            mapping: Lin::load(w, "bert.encoder.embedding_hidden_mapping_in")?,
            q: Lin::load(w, &format!("{l}.attention.query"))?,
            k: Lin::load(w, &format!("{l}.attention.key"))?,
            v: Lin::load(w, &format!("{l}.attention.value"))?,
            dense: Lin::load(w, &format!("{l}.attention.dense"))?,
            attn_ln: LayerNorm::load(
                w,
                &format!("{l}.attention.LayerNorm"),
                "weight",
                "bias",
                1e-12,
            )?,
            ffn: Lin::load(w, &format!("{l}.ffn"))?,
            ffn_out: Lin::load(w, &format!("{l}.ffn_output"))?,
            full_ln: LayerNorm::load(
                w,
                &format!("{l}.full_layer_layer_norm"),
                "weight",
                "bias",
                1e-12,
            )?,
            layers,
            heads,
        })
    }

    fn fwd(&self, ids: &Tensor<1, Int>) -> Tensor<2> {
        let n = ids.dims()[0];
        let e = self.word.clone().select(0, ids.clone())
            + self.pos.clone().slice([0..n, 0..self.pos.dims()[1]])
            + self
                .tok_type
                .clone()
                .slice([0..1, 0..self.tok_type.dims()[1]]);
        let mut x = self.mapping.fwd(self.emb_ln.fwd(e));
        let hid = x.dims()[1];
        let hd = hid / self.heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let heads = |t: Tensor<2>| t.reshape([n, self.heads, hd]).swap_dims(0, 1);
        for _ in 0..self.layers {
            let q = heads(self.q.fwd(x.clone()));
            let k = heads(self.k.fwd(x.clone()));
            let v = heads(self.v.fwd(x.clone()));
            let p = activation::softmax(q.matmul(k.swap_dims(1, 2)).mul_scalar(scale), 2);
            let ctx = p.matmul(v).swap_dims(0, 1).reshape([n, hid]);
            let a = self.attn_ln.fwd(self.dense.fwd(ctx) + x);
            let f = self
                .ffn_out
                .fwd(activation::gelu_approximate(self.ffn.fwd(a.clone())));
            x = self.full_ln.fwd(f + a);
        }
        x
    }
}

struct Predictor {
    dur_lstms: Vec<BiLstm>,
    dur_norms: Vec<Lin>,
    lstm: BiLstm,
    dur_proj: Lin,
    shared: BiLstm,
    f0: Vec<AdainResBlk>,
    n: Vec<AdainResBlk>,
    f0_proj: Conv,
    n_proj: Conv,
}

impl Predictor {
    fn load(w: &mut Weights, n_layer: usize) -> Res<Self> {
        let mut dur_lstms = vec![];
        let mut dur_norms = vec![];
        for l in 0..n_layer {
            dur_lstms.push(BiLstm::load(
                w,
                &format!("predictor.text_encoder.lstms.{}", 2 * l),
            )?);
            dur_norms.push(Lin::load(
                w,
                &format!("predictor.text_encoder.lstms.{}.fc", 2 * l + 1),
            )?);
        }
        let blocks = |w: &mut Weights, n: &str| -> Res<Vec<AdainResBlk>> {
            (0..3)
                .map(|i| AdainResBlk::load(w, &format!("predictor.{n}.{i}"), i == 1))
                .collect()
        };
        Ok(Self {
            dur_lstms,
            dur_norms,
            lstm: BiLstm::load(w, "predictor.lstm")?,
            dur_proj: Lin::load(w, "predictor.duration_proj.linear_layer")?,
            shared: BiLstm::load(w, "predictor.shared")?,
            f0: blocks(w, "F0")?,
            n: blocks(w, "N")?,
            f0_proj: Conv::load(w, "predictor.F0_proj", 1, 0, 1)?,
            n_proj: Conv::load(w, "predictor.N_proj", 1, 0, 1)?,
        })
    }
}

struct TextEncoder {
    emb: Tensor<2>,
    convs: Vec<(Conv, LayerNorm)>,
    lstm: BiLstm,
}

impl TextEncoder {
    fn load(w: &mut Weights, depth: usize, k: usize) -> Res<Self> {
        let (s, v) = w.raw("text_encoder.embedding.weight")?;
        let emb = w.up([s[0], s[1]], v);
        let convs = (0..depth)
            .map(|i| {
                Ok((
                    Conv::same(w, &format!("text_encoder.cnn.{i}.0"), k, 1)?,
                    LayerNorm::load(w, &format!("text_encoder.cnn.{i}.1"), "gamma", "beta", 1e-5)?,
                ))
            })
            .collect::<Res<_>>()?;
        Ok(Self {
            emb,
            convs,
            lstm: BiLstm::load(w, "text_encoder.lstm")?,
        })
    }

    /// `[T, 512]`.
    fn fwd(&self, ids: &Tensor<1, Int>) -> Tensor<2> {
        let mut x = to_nct(self.emb.clone().select(0, ids.clone()));
        for (c, ln) in &self.convs {
            x = to_nct(activation::leaky_relu(ln.fwd(to_tc(c.fwd(x))), 0.2));
        }
        self.lstm.fwd(to_tc(x))
    }
}

struct Generator {
    ups: Vec<ConvT>,
    resblocks: Vec<AdaInResBlock1>,
    noise_convs: Vec<Conv>,
    noise_res: Vec<AdaInResBlock1>,
    conv_post: Conv,
    src_w: [f32; HARMONICS],
    src_b: f32,
    stft_basis: Tensor<3>,  // [22, 1, 20]: windowed cos | -sin
    istft_basis: Tensor<3>, // [22, 1, 20]: windowed inverse rfft
}

fn hann() -> [f32; N_FFT] {
    // torch.hann_window(20, periodic=True)
    std::array::from_fn(|n| {
        let x = (PI * n as f32 / N_FFT as f32).sin();
        x * x
    })
}

impl Generator {
    fn load(w: &mut Weights) -> Res<Self> {
        let g = "decoder.generator";
        let ups = vec![
            ConvT::load(w, &format!("{g}.ups.0"), 10, 5, 0, 1)?,
            ConvT::load(w, &format!("{g}.ups.1"), 6, 3, 0, 1)?,
        ];
        let mut resblocks = vec![];
        for i in 0..6 {
            resblocks.push(AdaInResBlock1::load(
                w,
                &format!("{g}.resblocks.{i}"),
                [3, 7, 11][i % 3],
            )?);
        }
        let noise_convs = vec![
            Conv::load(w, &format!("{g}.noise_convs.0"), 6, 3, 1)?,
            Conv::load(w, &format!("{g}.noise_convs.1"), 1, 0, 1)?,
        ];
        let noise_res = vec![
            AdaInResBlock1::load(w, &format!("{g}.noise_res.0"), 7)?,
            AdaInResBlock1::load(w, &format!("{g}.noise_res.1"), 11)?,
        ];
        let conv_post = Conv::same(w, &format!("{g}.conv_post"), 7, 1)?;
        let (_, sw) = w.raw(&format!("{g}.m_source.l_linear.weight"))?;
        let (_, sb) = w.raw(&format!("{g}.m_source.l_linear.bias"))?;
        let bins = N_FFT / 2 + 1;
        let win = hann();
        let mut fwd = vec![0.0f32; 2 * bins * N_FFT];
        let mut inv = vec![0.0f32; 2 * bins * N_FFT];
        for k in 0..bins {
            let c = if k == 0 || k == N_FFT / 2 { 1.0 } else { 2.0 };
            for n in 0..N_FFT {
                let a = 2.0 * PI * ((k * n) % N_FFT) as f32 / N_FFT as f32;
                fwd[k * N_FFT + n] = win[n] * a.cos();
                // DC and Nyquist have no imaginary part: an exact +0 keeps
                // `atan2` at 0 / π like torch's rfft (f32 `sin(π)` would flip
                // the sign of the angle bin by bin).
                let edge = k == 0 || k == N_FFT / 2;
                fwd[(bins + k) * N_FFT + n] = if edge { 0.0 } else { -win[n] * a.sin() };
                inv[k * N_FFT + n] = win[n] * c * a.cos() / N_FFT as f32;
                inv[(bins + k) * N_FFT + n] = -win[n] * c * a.sin() / N_FFT as f32;
            }
        }
        Ok(Self {
            ups,
            resblocks,
            noise_convs,
            noise_res,
            conv_post,
            src_w: sw
                .try_into()
                .map_err(|_| KokoroError::Weights("m_source.l_linear: not 9 weights".into()))?,
            src_b: sb[0],
            stft_basis: w.up([2 * bins, 1, N_FFT], fwd),
            istft_basis: w.up([2 * bins, 1, N_FFT], inv),
        })
    }

    /// Harmonic source on the host: `f0` (one value per F0 frame) → `f0.len() * 300`
    /// samples of `tanh(linear(sum of 9 harmonics))`, following `SineGen`.
    fn source(&self, f0: &[f32], rng: Option<&mut Rng>) -> Vec<f32> {
        let m = f0.len();
        let len = m * UPSAMPLE;
        // Noise drawn in torch's order: `rand(1, 9)` initial phases (the
        // fundamental's zeroed), then `randn_like` over `[len, 9]`.
        let ((), noise) = match rng {
            Some(r) => {
                for _ in 0..HARMONICS {
                    r.uniform();
                }
                (
                    (),
                    Some(
                        (0..len * HARMONICS)
                            .map(|_| r.normal())
                            .collect::<Vec<f32>>(),
                    ),
                )
            }
            None => ((), None),
        };
        let mut out = vec![self.src_b; len];
        let scale = (1.0f64 / UPSAMPLE as f64) as f32;
        let up = UPSAMPLE as f32;
        let mut phase = vec![0.0f32; m];
        for k in 0..HARMONICS {
            let mul = (k + 1) as f32;
            // torch's CPU cumsum accumulates f32 in f64.
            let mut acc = 0.0f64;
            for t in 0..m {
                // Upstream adds `ini[k]` to upsampled sample 0 only, which the
                // ×1/300 linear downsample (taps 149/150 for frame 0) drops:
                // the draws are consumed, the phases stay unshifted.
                acc += f64::from((f0[t] * mul / SAMPLE_RATE as f32).rem_euclid(1.0));
                phase[t] = acc as f32 * 2.0 * PI * up;
            }
            for (j, o) in out.iter_mut().enumerate() {
                let src = ((j as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (src as usize).min(m - 1);
                let i1 = (i0 + 1).min(m - 1);
                let l1 = src - i0 as f32;
                let p = (1.0 - l1) * phase[i0] + l1 * phase[i1];
                let voiced = f0[j / UPSAMPLE] > 10.0;
                let mut v = if voiced { p.sin() * 0.1 } else { 0.0 };
                if let Some(n) = &noise {
                    let amp = if voiced { 0.003 } else { 0.1 / 3.0 };
                    v += amp * n[j * HARMONICS + k];
                }
                *o += self.src_w[k] * v;
            }
        }
        out.iter_mut().for_each(|x| *x = x.tanh());
        out
    }

    fn set_half(&mut self, on: bool) {
        self.ups.iter_mut().for_each(|c| c.set_half(on));
        self.noise_convs.iter_mut().for_each(|c| c.set_half(on));
        self.resblocks
            .iter_mut()
            .chain(&mut self.noise_res)
            .for_each(|r| r.set_half(on));
        self.conv_post.set_half(on);
    }

    fn set_int8(&mut self, on: bool) -> Res<()> {
        for r in self.resblocks.iter_mut().chain(&mut self.noise_res) {
            r.set_int8(on)?;
        }
        // `conv_post` feeds `exp()` (log-magnitude) and `noise_convs.1` is
        // 22 channels wide: both stay f32.
        Ok(())
    }

    fn fwd(&self, mut x: Tensor<3>, s: &Tensor<2>, har_src: Vec<f32>) -> Tensor<1> {
        let device = x.device();
        let bins = N_FFT / 2 + 1;
        // STFT (center=True, reflect pad n_fft/2) of the source → [1, 22, frames].
        let pad = N_FFT / 2;
        let l = har_src.len();
        let mut padded = Vec::with_capacity(l + 2 * pad);
        padded.extend((1..=pad).rev().map(|i| har_src[i]));
        padded.extend_from_slice(&har_src);
        padded.extend((0..pad).map(|i| har_src[l - 2 - i]));
        let src = Tensor::<1>::from_data(
            TensorData::new(padded, [l + 2 * pad]),
            (&device, crate::backend::float_dtype(&device)),
        )
        .reshape([1, 1, l + 2 * pad]);
        let spec = conv1d(
            src,
            self.stft_basis.clone(),
            None,
            ConvOptions::new([HOP], [0], [1], 1),
        );
        let fr = spec.dims()[2];
        let re = spec.clone().slice([0..1, 0..bins, 0..fr]);
        let im = spec.slice([0..1, bins..2 * bins, 0..fr]);
        let mag = (re.clone() * re.clone() + im.clone() * im.clone()).sqrt();
        let har = Tensor::cat(vec![mag, im.atan2(re)], 1);

        for i in 0..2 {
            x = activation::leaky_relu(x, 0.1);
            let xs = self.noise_res[i].fwd(self.noise_convs[i].fwd(har.clone()), s);
            x = self.ups[i].fwd(x);
            if i == 1 {
                // ReflectionPad1d((1, 0))
                let [b, c, _] = x.dims();
                x = Tensor::cat(vec![x.clone().slice([0..b, 0..c, 1..2]), x], 2);
            }
            x = x + xs;
            if self.resblocks[3 * i].alpha_host.is_some() {
                // Int8: one readback, the three blocks on the host, one upload.
                let [_, c, t] = x.dims();
                let xh = to_tm(&readback(x).expect("resblock readback"), c, t);
                // The three blocks read the same input: one moments pass.
                let st = Moments::of_tm(&xh, c, c, t);
                let mut acc = vec![0.0f32; c * t];
                for j in 0..3 {
                    let y = self.resblocks[3 * i + j].fwd_tm(&xh, t, &st, s);
                    acc.iter_mut().zip(&y).for_each(|(a, y)| *a += y);
                }
                acc.iter_mut().for_each(|a| *a /= 3.0);
                x = upload_ct(&from_tm(&acc, c, t), c, t, &device);
                continue;
            }
            let mut acc = self.resblocks[3 * i].fwd(x.clone(), s);
            for j in 1..3 {
                acc = acc + self.resblocks[3 * i + j].fwd(x.clone(), s);
            }
            x = acc.div_scalar(3.0);
        }
        x = activation::leaky_relu(x, 0.01);
        let x = self.conv_post.fwd(x);
        let fr = x.dims()[2];
        let mag = x.clone().slice([0..1, 0..bins, 0..fr]).exp();
        let ph = x.slice([0..1, bins..2 * bins, 0..fr]).sin();
        let ri = Tensor::cat(vec![mag.clone() * ph.clone().cos(), mag * ph.sin()], 1);
        let ola = conv_transpose1d(
            ri,
            self.istft_basis.clone(),
            None,
            ConvTransposeOptions::new([HOP], [0], [0], [1], 1),
        );
        // Window-square envelope, trim n_fft/2 each side → HOP * (frames - 1) samples.
        let full = (fr - 1) * HOP + N_FFT;
        let win = hann();
        let mut env = vec![0.0f32; full];
        for f in 0..fr {
            for n in 0..N_FFT {
                env[f * HOP + n] += win[n] * win[n];
            }
        }
        let out_len = HOP * (fr - 1);
        let inv: Vec<f32> = env[pad..pad + out_len]
            .iter()
            .map(|e| if *e > 1e-11 { 1.0 / e } else { 0.0 })
            .collect();
        let inv = Tensor::<1>::from_data(
            TensorData::new(inv, [out_len]),
            (&device, crate::backend::float_dtype(&device)),
        );
        ola.reshape([full]).slice([pad..pad + out_len]) * inv
    }
}

struct Decoder {
    encode: AdainResBlk,
    decode: Vec<AdainResBlk>,
    f0_conv: Conv,
    n_conv: Conv,
    asr_res: Conv,
    generator: Generator,
}

impl Decoder {
    fn load(w: &mut Weights) -> Res<Self> {
        Ok(Self {
            encode: AdainResBlk::load(w, "decoder.encode", false)?,
            decode: (0..4)
                .map(|i| AdainResBlk::load(w, &format!("decoder.decode.{i}"), i == 3))
                .collect::<Res<_>>()?,
            f0_conv: Conv::load(w, "decoder.F0_conv", 2, 1, 1)?,
            n_conv: Conv::load(w, "decoder.N_conv", 2, 1, 1)?,
            asr_res: Conv::load(w, "decoder.asr_res.0", 1, 0, 1)?,
            generator: Generator::load(w)?,
        })
    }
}

// ---------------------------------------------------------------- model

/// Tiny deterministic RNG for the vocoder's excitation noise.
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

/// One synthesis result.
pub struct Speech {
    /// 24 kHz mono samples (`durations.sum() * 600`).
    pub pcm: Vec<f32>,
    /// Frames per input token, pads included (`ids.len() + 2` entries).
    pub durations: Vec<u32>,
}

/// Context steps on each side of a [`Kokoro::synth_stream`] window.
pub const STREAM_MARGIN: usize = 32;

/// A sentence through everything before the vocoder ([`Kokoro::prepare`]):
/// hand it to [`Kokoro::vocode`]. Lets a caller overlap the next sentence's
/// front end with this one's vocoder.
pub struct Prepared(Front);

impl Prepared {
    /// Frames per input token, pads included.
    #[must_use]
    pub fn durations(&self) -> &[u32] {
        &self.0.durations
    }
}

struct Front {
    x: Tensor<3>,
    f0: Vec<f32>,
    durations: Vec<u32>,
    s_dec: Tensor<2>,
    frames: usize,
    t_dur: f64,
    t_pros: f64,
}

/// Where the time went in one [`Kokoro::synth_timed`] call (seconds).
#[derive(Debug, Default, Clone, Copy)]
pub struct Timings {
    /// ALBERT + duration encoder + duration head, to the duration readback.
    pub durations: f64,
    /// F0/energy, text encoder, decoder blocks, to the F0 readback.
    pub prosody: f64,
    /// Generator + iSTFT, to the PCM readback.
    pub vocoder: f64,
}

/// A loaded Kokoro-82M.
pub struct Kokoro {
    bert: Albert,
    bert_encoder: Lin,
    predictor: Predictor,
    text_encoder: TextEncoder,
    decoder: Decoder,
    device: Device,
    /// Pinned worker pool chosen by [`Self::load`]'s tune (CPU only).
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
}

fn readback<const D: usize>(t: Tensor<D>) -> Res<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|e| KokoroError::Readback(format!("{e:?}")))
}

impl Kokoro {
    /// Load the official `kokoro-v1_0.pth` (Kokoro-82M v1.0 hyperparameters).
    ///
    /// # Errors
    ///
    /// When the file can't be read or a tensor is missing or mis-shaped.
    pub fn load(pth: &Path, device: &Device) -> Res<Self> {
        let mut w = Weights::open(pth, device)?;
        let m = Self {
            bert: Albert::load(&mut w, 12, 12)?,
            bert_encoder: Lin::load(&mut w, "bert_encoder")?,
            predictor: Predictor::load(&mut w, 3)?,
            text_encoder: TextEncoder::load(&mut w, 3, 5)?,
            decoder: Decoder::load(&mut w)?,
            device: device.clone(),
            pool: None,
        };
        // Unused by inference: ALBERT's pooler, InstanceNorm running stats.
        w.map.retain(|k, _| !k.starts_with("bert.pooler"));
        if !w.map.is_empty() {
            let mut left: Vec<_> = w.map.keys().cloned().collect();
            left.sort();
            return Err(KokoroError::Weights(format!(
                "{} unused tensors, e.g. {:?}",
                left.len(),
                &left[..left.len().min(5)]
            )));
        }
        let mut m = m;
        m.auto()?;
        Ok(m)
    }

    /// Pick the fastest configuration for this machine, with no flags:
    /// on the CPU, the int8 vocoder, the calibrated int8 decoder
    /// (calibration shipped with Mummu for these weights) and a pool pinned
    /// to the `n` fastest CPUs, `n` timed once per machine and cached
    /// ([`crate::persist`]).
    fn auto(&mut self) -> Res<()> {
        if !crate::backend::is_flex(&self.device) {
            return Ok(());
        }
        self.set_int8_vocoder(true)?;
        self.set_int8_decoder_from(include_str!("kokoro-int8-calib.json"))?;
        let ranked = crate::backend::cpus_ranked();
        let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
        let key = format!("kokoro-threads-{}", crate::persist::cpu_fingerprint());
        let n = match crate::persist::read(&key).and_then(|v| v.trim().parse().ok()) {
            Some(n) => n,
            None => {
                let n = self.tune_threads(&ranked, all)?;
                crate::persist::write(&key, &n.to_string());
                n
            }
        };
        self.pool = Some(std::sync::Arc::new(self.pool_of(&ranked, n)?));
        Ok(())
    }

    fn pool_of(&self, ranked: &[usize], n: usize) -> Res<rayon::ThreadPool> {
        let cpus = ranked.iter().take(n).copied().collect();
        crate::backend::pinned_pool(cpus, n)
            .map_err(|e| KokoroError::Input(format!("thread pool: {e}")))
    }

    /// Time a short sentence on pools of 1..=`all` fastest CPUs (doubling,
    /// plus each frequency-cluster boundary) and return the fastest count.
    fn tune_threads(&mut self, ranked: &[usize], all: usize) -> Res<usize> {
        // "Remind me to call the dentist before lunch on Friday."
        const IDS: &[u32] = &[
            123, 83, 55, 156, 25, 56, 46, 16, 55, 157, 51, 16, 62, 63, 16, 53, 156, 76,
            54, 16, 81, 51, 16, 46, 156, 86, 56, 62, 102, 61, 62, 16, 44, 83, 48, 156,
            76, 123, 16, 54, 156, 138, 56, 133, 16, 157, 76, 56, 16, 48, 123, 156, 25, 46,
            157, 24, 4,
        ];
        let style = vec![0.0f32; 256];
        let freq = |c: usize| {
            std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
            ))
            .unwrap_or_default()
        };
        let mut cands: Vec<usize> = (0..).map(|i| 1usize << i).take_while(|n| *n <= all).collect();
        cands.extend((1..ranked.len()).filter(|&i| freq(ranked[i]) != freq(ranked[i - 1])));
        cands.push(all);
        cands.sort_unstable();
        cands.dedup();
        let mut best = (f64::MAX, all);
        for n in cands.into_iter().filter(|n| *n >= 2) {
            self.pool = Some(std::sync::Arc::new(self.pool_of(ranked, n)?));
            self.synth(IDS, &style, 1.0, None)?; // warm
            let t = std::time::Instant::now();
            self.synth(IDS, &style, 1.0, None)?;
            let dt = t.elapsed().as_secs_f64();
            if dt < best.0 {
                best = (dt, n);
            }
        }
        Ok(best.1)
    }

    /// The style row Kokoro uses for `n_tokens` phonemes (pads excluded) from
    /// a voice pack of `rows × 256` floats.
    #[must_use]
    pub fn style_row(voice: &[f32], n_tokens: usize) -> &[f32] {
        let rows = voice.len() / STYLE_DIM;
        let r = n_tokens.min(rows).saturating_sub(1);
        &voice[r * STYLE_DIM..(r + 1) * STYLE_DIM]
    }

    /// Synthesize `ids` (phoneme tokens, no pads) with `style` (256 floats).
    /// `noise_seed: None` turns the vocoder's excitation noise off (the parity
    /// configuration); `Some(seed)` matches upstream's noisy source.
    ///
    /// # Errors
    ///
    /// On a bad input size or a failed device readback.
    pub fn synth(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Res<Speech> {
        self.synth_timed(ids, style, speed, noise_seed)
            .map(|(s, _)| s)
    }

    /// Everything before the vocoder: decoder features `[1, C, 2F]`, F0 on the
    /// host, durations, the decoder style, and the stage times.
    #[allow(clippy::too_many_lines)]
    fn front(&self, ids: &[u32], style: &[f32], speed: f32) -> Res<Front> {
        if style.len() != STYLE_DIM {
            return Err(KokoroError::Input(format!(
                "style has {} floats, want {STYLE_DIM}",
                style.len()
            )));
        }
        let n = ids.len() + 2;
        if n > MAX_TOKENS {
            return Err(KokoroError::Input(format!("{n} tokens > {MAX_TOKENS}")));
        }
        if !(speed.is_finite() && speed > 0.0) {
            return Err(KokoroError::Input(format!("speed {speed}")));
        }
        let dev = &self.device;
        let fdt = crate::backend::float_dtype(dev);
        let idt = crate::backend::int_dtype(dev);
        let mut padded: Vec<i32> = Vec::with_capacity(n);
        padded.push(0);
        for &i in ids {
            padded.push(i32::try_from(i).map_err(|_| KokoroError::Input(format!("token {i}")))?);
        }
        padded.push(0);
        let ids_t = Tensor::<1, Int>::from_data(TensorData::new(padded, [n]), (dev, idt));
        let st = |a: usize, b: usize| {
            Tensor::<2>::from_data(
                TensorData::new(style[a..b].to_vec(), [1, b - a]),
                (dev, fdt),
            )
        };
        let s_dec = st(0, STYLE_HALF);
        let s_pred = st(STYLE_HALF, STYLE_DIM);
        let t0 = std::time::Instant::now();

        // 1-2. PL-BERT → duration encoder → durations.
        let d_en = self.bert_encoder.fwd(self.bert.fwd(&ids_t)); // [n, 512]
        let s_rep = s_pred.clone().expand([n, STYLE_HALF]);
        let mut x = Tensor::cat(vec![d_en, s_rep.clone()], 1);
        let p = &self.predictor;
        for (lstm, norm) in p.dur_lstms.iter().zip(&p.dur_norms) {
            let h = ada_layer_norm(norm, lstm.fwd(x), &s_pred);
            x = Tensor::cat(vec![h, s_rep.clone()], 1);
        }
        let d = x; // [n, 640]
        let logits = p.dur_proj.fwd(p.lstm.fwd(d.clone())); // [n, 50]
        let dur = activation::sigmoid(logits).sum_dim(1).div_scalar(speed);
        let durations: Vec<u32> = readback(dur)?
            .into_iter()
            .map(|v| v.round_ties_even().max(1.0) as u32)
            .collect();
        let t1 = std::time::Instant::now();

        // 3. Hard alignment.
        let frames: usize = durations.iter().map(|&d| d as usize).sum();
        let mut idx = Vec::with_capacity(frames);
        for (i, &d) in durations.iter().enumerate() {
            idx.extend(std::iter::repeat_n(i as i32, d as usize));
        }
        let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [frames]), (dev, idt));

        // 4. F0 / energy.
        let en = d.select(0, idx.clone()); // [F, 640]
        let sh = to_nct(p.shared.fwd(en)); // [1, 512, F]
        let mut f0 = sh.clone();
        let mut nn = sh;
        for (bf, bn) in p.f0.iter().zip(&p.n) {
            f0 = bf.fwd(f0, &s_pred);
            nn = bn.fwd(nn, &s_pred);
        }
        let f0 = p.f0_proj.fwd(f0); // [1, 1, 2F]
        let nn = p.n_proj.fwd(nn);

        // 5. Text encoder, aligned.
        let asr = to_nct(self.text_encoder.fwd(&ids_t).select(0, idx)); // [1, 512, F]

        // 6. Decoder.
        let dc = &self.decoder;
        let f0d = dc.f0_conv.fwd(f0.clone());
        let nd = dc.n_conv.fwd(nn);
        let mut x = dc.encode.fwd(
            Tensor::cat(vec![asr.clone(), f0d.clone(), nd.clone()], 1),
            &s_dec,
        );
        let asr_res = dc.asr_res.fwd(asr);
        let mut res = true;
        for b in &dc.decode {
            if res {
                x = Tensor::cat(vec![x, asr_res.clone(), f0d.clone(), nd.clone()], 1);
            }
            x = b.fwd(x, &s_dec);
            if b.pool.is_some() {
                res = false;
            }
        }
        let f0_host = readback(f0)?;
        let t2 = std::time::Instant::now();
        Ok(Front {
            x,
            f0: f0_host,
            durations,
            s_dec,
            frames,
            t_dur: (t1 - t0).as_secs_f64(),
            t_pros: (t2 - t1).as_secs_f64(),
        })
    }
    /// [`Self::synth`] with a per-stage time split.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn synth_timed(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Res<(Speech, Timings)> {
        self.run(|| self.synth_timed_here(ids, style, speed, noise_seed))
    }

    /// Run `f` on the tuned pool (or here when there is none).
    fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(p) => p.install(f),
            None => f(),
        }
    }

    fn synth_timed_here(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Res<(Speech, Timings)> {
        let f = self.front(ids, style, speed)?;
        let t2 = std::time::Instant::now();
        let dc = &self.decoder;
        let mut rng = noise_seed.map(Rng::new);
        let har = dc.generator.source(&f.f0, rng.as_mut());
        let pcm = readback(dc.generator.fwd(f.x, &f.s_dec, har))?;
        debug_assert_eq!(pcm.len(), f.frames * SAMPLES_PER_FRAME);
        let tm = Timings {
            durations: f.t_dur,
            prosody: f.t_pros,
            vocoder: t2.elapsed().as_secs_f64(),
        };
        Ok((Speech { pcm, durations: f.durations }, tm))
    }

    /// The front end alone: ALBERT, durations, prosody, decoder.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn prepare(&self, ids: &[u32], style: &[f32], speed: f32) -> Res<Prepared> {
        self.run(|| self.front(ids, style, speed).map(Prepared))
    }

    /// The vocoder on a [`Self::prepare`]d sentence; with [`Self::prepare`]
    /// equal to [`Self::synth`].
    ///
    /// # Errors
    ///
    /// A device readback fails.
    pub fn vocode(&self, p: Prepared, noise_seed: Option<u64>) -> Res<Speech> {
        self.run(|| self.vocode_here(p, noise_seed))
    }

    fn vocode_here(&self, p: Prepared, noise_seed: Option<u64>) -> Res<Speech> {
        let f = p.0;
        let g = &self.decoder.generator;
        let mut rng = noise_seed.map(Rng::new);
        let har = g.source(&f.f0, rng.as_mut());
        let pcm = readback(g.fwd(f.x, &f.s_dec, har))?;
        Ok(Speech { pcm, durations: f.durations })
    }

    /// [`Self::synth`], handing PCM to `sink` as the vocoder produces it, so
    /// playback can start after the first chunk instead of the whole
    /// sentence. The vocoder runs on windows of decoder steps (300 samples
    /// each): the first `first` steps, then doubling up to 512, each with
    /// [`STREAM_MARGIN`] steps of context on both sides that are cropped.
    /// The harmonic source is built once for the whole sentence, so phases
    /// and noise match [`Self::synth`]. Audio differs from it only through
    /// the vocoder's instance norms (AdaIN), which see a window instead of
    /// the sentence: **not parity-clean**. On the golden set a 40–400-step
    /// first window gives SNR 4–11 dB, spectral convergence 0.16–0.26 against
    /// the reference (`tests/parity_kokoro.rs`, `MUMMU_KOKORO_STREAM`); with
    /// a window covering the sentence the output equals [`Self::synth`].
    /// Experimental.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn synth_stream(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
        first: usize,
        mut sink: impl FnMut(&[f32]) + Send,
    ) -> Res<(Speech, Timings)> {
        self.run(|| self.synth_stream_here(ids, style, speed, noise_seed, first, &mut sink))
    }

    fn synth_stream_here(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
        first: usize,
        sink: &mut (dyn FnMut(&[f32]) + Send),
    ) -> Res<(Speech, Timings)> {
        let f = self.front(ids, style, speed)?;
        let t2 = std::time::Instant::now();
        let g = &self.decoder.generator;
        let mut rng = noise_seed.map(Rng::new);
        let har = g.source(&f.f0, rng.as_mut());
        let [_, c, steps] = f.x.dims();
        let m = STREAM_MARGIN;
        let mut pcm = Vec::with_capacity(steps * UPSAMPLE);
        let (mut a, mut len) = (0, first.max(1));
        while a < steps {
            let b = if steps - a <= len + len / 2 { steps } else { a + len };
            let (lo, hi) = (a.saturating_sub(m), (b + m).min(steps));
            let x = f.x.clone().slice([0..1, 0..c, lo..hi]);
            let src = har[lo * UPSAMPLE..hi * UPSAMPLE].to_vec();
            let y = readback(g.fwd(x, &f.s_dec, src))?;
            let chunk = &y[(a - lo) * UPSAMPLE..(b - lo) * UPSAMPLE];
            sink(chunk);
            pcm.extend_from_slice(chunk);
            a = b;
            len = (len * 2).min(512);
        }
        let tm = Timings {
            durations: f.t_dur,
            prosody: f.t_pros,
            vocoder: t2.elapsed().as_secs_f64(),
        };
        Ok((Speech { pcm, durations: f.durations }, tm))
    }

    /// The device this model lives on.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// Run the vocoder's convolutions in f16 (activations cast in and out
    /// per conv; norms, Snake and the STFT stay f32). On aarch64 with FEAT_FP16
    /// burn-flex's gemm uses NEON fp16 FMLA (8 lanes, f16 accumulation); on
    /// x86 it is emulated and slower. Off by default.
    pub fn set_half_vocoder(&mut self, on: bool) {
        self.decoder.generator.set_half(on);
    }

    /// Run the vocoder's residual-stack convolutions with Mummu's int8 host kernel
    /// ([`crate::flex::conv_i8`]): int8 weights per output channel,
    /// activations quantised per time step. CPU device only. Off by default.
    ///
    /// # Errors
    /// A weight readback fails.
    pub fn set_int8_vocoder(&mut self, on: bool) -> Res<()> {
        self.decoder.generator.set_int8(on)
    }

    /// The int8 host kernel for the decode blocks' stride-1 convolutions
    /// (after the durations, so these stay exact); the encode block stays
    /// fp32. Uncalibrated this **fails the parity gate** (18.5 dB); use
    /// [`Self::set_int8_decoder_calibrated`], which passes (22.0–27.4 dB on
    /// the golden set, calibrated on disjoint sentences).
    ///
    /// # Errors
    /// A weight readback fails.
    pub fn set_int8_decoder(&mut self, on: bool) -> Res<()> {
        let skip = int8_skip();
        let d = &mut self.decoder;
        d.encode.set_int8(on && !skip.contains(&0))?;
        for (i, b) in d.decode.iter_mut().enumerate() {
            b.set_int8(on && !skip.contains(&(i + 1)))?;
        }
        Ok(())
    }

    /// [`Self::set_int8_decoder`] calibrated: synthesise `calib` (token-id
    /// sentences) in fp32 while recording each decoder conv's per-channel input
    /// maxima, then quantise with SmoothQuant migration so outlier channels no
    /// longer swamp each time step's int8 scale.
    ///
    /// # Errors
    /// Synthesis or a weight readback fails.
    pub fn set_int8_decoder_calibrated(
        &mut self,
        calib: &[Vec<u32>],
        voice: &[f32],
    ) -> Res<()> {
        self.set_int8_decoder(false)?;
        let d = &mut self.decoder;
        d.encode.set_calib(true);
        d.decode.iter_mut().for_each(|b| b.set_calib(true));
        for ids in calib {
            self.synth(ids, Self::style_row(voice, ids.len()), 1.0, None)?;
        }
        self.set_int8_decoder(true)
    }

    fn decoder_convs(&mut self) -> Vec<&mut Conv> {
        let d = &mut self.decoder;
        let mut v = d.encode.convs_mut();
        for b in &mut d.decode {
            v.extend(b.convs_mut());
        }
        v
    }

    /// The decoder calibration from [`Self::set_int8_decoder_calibrated`] as
    /// JSON (per-conv channel maxima), to ship beside the weights so load
    /// skips the calibration synthesis.
    #[must_use]
    pub fn int8_calibration(&mut self) -> String {
        let a: Vec<Option<Vec<f32>>> =
            self.decoder_convs().into_iter().map(|c| c.amax.clone()).collect();
        serde_json::to_string(&a).expect("calibration json")
    }

    /// [`Self::set_int8_decoder_calibrated`] from saved
    /// [`Self::int8_calibration`] JSON.
    ///
    /// # Errors
    /// Bad JSON, a conv-count mismatch, or a weight readback fails.
    pub fn set_int8_decoder_from(&mut self, json: &str) -> Res<()> {
        let a: Vec<Option<Vec<f32>>> =
            serde_json::from_str(json).map_err(|e| KokoroError::Input(format!("calibration: {e}")))?;
        let convs = self.decoder_convs();
        if a.len() != convs.len() {
            return Err(KokoroError::Input(format!(
                "calibration: {} convs, model has {}",
                a.len(),
                convs.len()
            )));
        }
        for (c, m) in convs.into_iter().zip(a) {
            c.amax = m;
        }
        self.set_int8_decoder(true)
    }
}

/// Decoder blocks kept in fp32 by [`Kokoro::set_int8_decoder`]:
/// `MUMMU_INT8_SKIP=0,4` (0 = encode, 1–4 = decode blocks). Default: the
/// encode block, the most quantisation-sensitive (sentence 3 at 18.4 dB with
/// it in int8, 22.9 dB without).
fn int8_skip() -> Vec<usize> {
    std::env::var("MUMMU_INT8_SKIP").map_or_else(
        |_| vec![0],
        |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
    )
}

/// Read a Tang/kokoro-onnx voice pack: little-endian `f32`, `rows × 256`.
///
/// # Errors
///
/// When the file can't be read or isn't a whole number of rows.
pub fn read_voice(path: &Path) -> Res<Vec<f32>> {
    let b =
        std::fs::read(path).map_err(|e| KokoroError::Input(format!("{}: {e}", path.display())))?;
    if b.is_empty() || b.len() % (STYLE_DIM * 4) != 0 {
        return Err(KokoroError::Input(format!(
            "{}: {} bytes is not rows × 256 f32",
            path.display(),
            b.len()
        )));
    }
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_matches_torch_periodic() {
        let w = hann();
        assert!((w[0]).abs() < 1e-7);
        assert!((w[10] - 1.0).abs() < 1e-6);
        assert!((w[5] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn style_row_clamps() {
        let v: Vec<f32> = (0..3 * STYLE_DIM).map(|i| (i / STYLE_DIM) as f32).collect();
        assert_eq!(Kokoro::style_row(&v, 1)[0], 0.0);
        assert_eq!(Kokoro::style_row(&v, 2)[0], 1.0);
        assert_eq!(Kokoro::style_row(&v, 99)[0], 2.0);
    }
}

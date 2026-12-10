//! Int8 1-D convolution on the host, for stride-1 dilated convs such as the
//! Kokoro/iSTFTNet vocoder's residual stacks.
//!
//! - Weights: symmetric int8, one scale per output channel, stored
//!   `[tap][out][in_padded]` so every dot product reads contiguous bytes.
//! - Activations: quantised per time step (one scale per row of `in`
//!   channels), time-major, with zero rows for the padding.
//! - Each output is `bias + w_scale[o] * Σ_tap x_scale[row] * dot_i32(w, x)`:
//!   the integer dot covers the input channels, and the per-row scales are
//!   applied in f32 for each tap.
//!
//! The dot products are exact integers, so every CPU gives the same result up
//! to the f32 tap accumulation. A parity check on x86 therefore stands for
//! aarch64. On aarch64 the 4×4 tile uses `smmla` with `FEAT_I8MM` (32 MACs per
//! instruction), else `sdot` with `FEAT_DotProd` (16); everywhere else a portable loop runs.

#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::cast_precision_loss,
    clippy::too_many_arguments
)]

use rayon::prelude::*;

/// Inputs are padded to a multiple of this many channels (one AVX2-width
/// vector; two `sdot` vectors, four `smmla` steps).
const LANE: usize = 32;
/// Output tile: `TILE` time steps × `TILE` output channels.
const TILE: usize = 4;
/// Time steps per parallel work item.
const CHUNK: usize = 64;

/// A stride-1 `conv1d` with int8 weights. See the module docs.
pub struct QConv1d {
    co: usize,
    ci: usize,
    cip: usize,
    k: usize,
    dil: usize,
    pad: usize,
    /// `[k][co_padded][cip]`
    w: Vec<i8>,
    w_scale: Vec<f32>,
    bias: Vec<f32>,
}

fn quant_row(src: impl Iterator<Item = f32> + Clone, dst: &mut [i8]) -> f32 {
    let m = src.clone().fold(0.0f32, |m, v| m.max(v.abs()));
    if m == 0.0 || !m.is_finite() {
        dst.fill(0);
        return 0.0;
    }
    let inv = 127.0 / m;
    for (d, v) in dst.iter_mut().zip(src) {
        *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    m / 127.0
}

const fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

impl QConv1d {
    /// `w`: `[co, ci, k]` row-major (PyTorch layout); `bias`: `[co]`.
    /// The padding is `pad` on each side, so output length = input length
    /// when `pad == dil * (k - 1) / 2`.
    pub fn new(
        w: &[f32],
        bias: Option<&[f32]>,
        co: usize,
        ci: usize,
        k: usize,
        dil: usize,
        pad: usize,
    ) -> Self {
        assert_eq!(w.len(), co * ci * k, "weight shape");
        let cip = round_up(ci, LANE);
        let cop = round_up(co, TILE);
        let mut wq = vec![0i8; k * cop * cip];
        let mut w_scale = vec![0.0f32; cop];
        for o in 0..co {
            let row = &w[o * ci * k..(o + 1) * ci * k];
            let m = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let s = if m > 0.0 { m / 127.0 } else { 0.0 };
            w_scale[o] = s;
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for c in 0..ci {
                for j in 0..k {
                    wq[(j * cop + o) * cip + c] =
                        (row[c * k + j] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let bias = bias.map_or_else(|| vec![0.0; co], <[f32]>::to_vec);
        Self {
            co,
            ci,
            cip,
            k,
            dil,
            pad,
            w: wq,
            w_scale,
            bias,
        }
    }

    /// Output length for an input of `t` steps.
    pub const fn out_len(&self, t: usize) -> usize {
        (t + 2 * self.pad) - self.dil * (self.k - 1)
    }

    /// `x`: `[ci, t]` row-major → `[co, out_len(t)]`.
    pub fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.ci * t, "input shape");
        let (ci, cip, pad) = (self.ci, self.cip, self.pad);
        let rows = t + 2 * pad;
        // Quantise time-major: row r holds input step r - pad (zeros outside).
        let mut xq = vec![0i8; rows * cip];
        let mut xs = vec![0.0f32; rows];
        xq.par_chunks_mut(cip * CHUNK)
            .zip(xs.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(b, (q, s))| {
                for (i, (qr, sr)) in q.chunks_mut(cip).zip(s.iter_mut()).enumerate() {
                    let r = b * CHUNK + i;
                    if r < pad || r >= pad + t {
                        continue;
                    }
                    let step = r - pad;
                    *sr = quant_row((0..ci).map(|c| x[c * t + step]), &mut qr[..ci]);
                }
            });

        let n = self.out_len(t);
        let cop = round_up(self.co, TILE);
        // Time-major output, transposed to `[co, n]` at the end.
        let mut yt = vec![0.0f32; n * cop];
        let dot = pick_kernel();
        yt.par_chunks_mut(cop * CHUNK)
            .enumerate()
            .for_each(|(b, out)| {
                let t0 = b * CHUNK;
                let steps = out.len() / cop;
                let mut ts = 0;
                while ts < steps {
                    let tn = TILE.min(steps - ts);
                    for j in 0..self.k {
                        let base = t0 + ts + j * self.dil;
                        let mut xr: [&[i8]; TILE] = [&[]; TILE];
                        let mut sc = [0.0f32; TILE];
                        for u in 0..TILE {
                            // Rows past the end repeat the last valid one; their
                            // results are discarded.
                            let r = base + u.min(tn - 1);
                            xr[u] = &xq[r * cip..(r + 1) * cip];
                            sc[u] = xs[r];
                        }
                        let wk = &self.w[j * cop * cip..(j + 1) * cop * cip];
                        for o in (0..cop).step_by(TILE) {
                            let wr: [&[i8]; TILE] =
                                std::array::from_fn(|v| &wk[(o + v) * cip..(o + v + 1) * cip]);
                            let d = dot(&wr, &xr);
                            for u in 0..tn {
                                let row = &mut out[(ts + u) * cop + o..(ts + u) * cop + o + TILE];
                                for v in 0..TILE {
                                    row[v] += sc[u] * d[u][v] as f32;
                                }
                            }
                        }
                    }
                    ts += tn;
                }
            });

        let mut y = vec![0.0f32; self.co * n];
        y.par_chunks_mut(n).enumerate().for_each(|(o, row)| {
            let (s, b) = (self.w_scale[o], self.bias[o]);
            for (i, v) in row.iter_mut().enumerate() {
                *v = b + s * yt[i * cop + o];
            }
        });
        y
    }
}

/// `d[u][v] = dot(x[u], w[v])` over equal-length rows (multiples of 16).
type Dot4 = fn(&[&[i8]; TILE], &[&[i8]; TILE]) -> [[i32; TILE]; TILE];

fn pick_kernel() -> Dot4 {
    #[cfg(target_arch = "aarch64")]
    {
        // `MUMMU_NO_I8MM=1` forces the `sdot` kernel (A/B and fallback check).
        if std::arch::is_aarch64_feature_detected!("i8mm")
            && std::env::var_os("MUMMU_NO_I8MM").is_none()
        {
            return |w, x| unsafe { neon::dot4_mmla(w, x) };
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return |w, x| unsafe { neon::dot4(w, x) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        return |w, x| unsafe { vnni::dot4(w, x) };
    }
    dot4_portable
}

fn dot4_portable(w: &[&[i8]; TILE], x: &[&[i8]; TILE]) -> [[i32; TILE]; TILE] {
    let mut d = [[0i32; TILE]; TILE];
    for u in 0..TILE {
        for v in 0..TILE {
            d[u][v] = x[u]
                .iter()
                .zip(w[v])
                .map(|(a, b)| i32::from(*a) * i32::from(*b))
                .sum();
        }
    }
    d
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::TILE;
    use std::arch::x86_64::{
        __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_hadd_epi32, _mm256_castsi256_si128,
        _mm256_dpbusd_epi32, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi8,
        _mm256_setzero_si256, _mm256_xor_si256,
    };

    #[inline(always)]
    unsafe fn hsum(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(_mm_hadd_epi32(s, s))
    }

    /// AVX-512 VNNI (256-bit `vpdpbusd`): `u8 × i8`. `x` is made unsigned by
    /// flipping its sign bit (`x + 128`) and the excess `128 · Σw` is
    /// subtracted, counted with a second `vpdpbusd` against a 0x80 vector.
    ///
    /// # Safety
    /// Needs AVX-512 VNNI + VL; rows are equal length, multiples of 32.
    #[target_feature(enable = "avx2,avx512f,avx512vl,avx512vnni")]
    pub unsafe fn dot4(w: &[&[i8]; TILE], x: &[&[i8]; TILE]) -> [[i32; TILE]; TILE] {
        let len = x[0].len();
        let bias = _mm256_set1_epi8(-128);
        let mut acc = [[_mm256_setzero_si256(); TILE]; TILE];
        let mut corr = [_mm256_setzero_si256(); TILE];
        let mut i = 0;
        while i < len {
            // SAFETY: `i + 32 <= len` for every row.
            unsafe {
                let wv: [__m256i; TILE] =
                    std::array::from_fn(|v| _mm256_loadu_si256(w[v].as_ptr().add(i).cast()));
                for v in 0..TILE {
                    corr[v] = _mm256_dpbusd_epi32(corr[v], bias, wv[v]);
                }
                for u in 0..TILE {
                    let xv =
                        _mm256_xor_si256(_mm256_loadu_si256(x[u].as_ptr().add(i).cast()), bias);
                    for v in 0..TILE {
                        acc[u][v] = _mm256_dpbusd_epi32(acc[u][v], xv, wv[v]);
                    }
                }
            }
            i += 32;
        }
        let c: [i32; TILE] = std::array::from_fn(|v| unsafe { hsum(corr[v]) });
        std::array::from_fn(|u| std::array::from_fn(|v| unsafe { hsum(acc[u][v]) } - c[v]))
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::TILE;
    use std::arch::aarch64::{
        int8x16_t, int32x4_t, vaddvq_s32, vcombine_s8, vdupq_n_s32, vgetq_lane_s32, vld1_s8,
        vld1q_s8,
    };

    #[inline(always)]
    unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: the caller is compiled with `i8mm` enabled and only
        // dispatched to after runtime detection.
        unsafe {
            core::arch::asm!(
                "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) acc,
                in(vreg) a,
                in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    /// `smmla` 4×4 tile: each instruction multiplies a 2×8 block of `x` rows
    /// by a 2×8 block of `w` rows into a 2×2 int32 block (32 MACs), so one
    /// 8-byte column step is 4 instructions for 128 MACs.
    ///
    /// # Safety
    /// Needs `FEAT_I8MM`; rows are equal length, multiples of 8.
    #[target_feature(enable = "neon,i8mm")]
    pub unsafe fn dot4_mmla(w: &[&[i8]; TILE], x: &[&[i8]; TILE]) -> [[i32; TILE]; TILE] {
        let len = x[0].len();
        // acc[p][q]: x pair p (rows 2p, 2p+1) × w pair q (rows 2q, 2q+1),
        // lanes [x0·w0, x0·w1, x1·w0, x1·w1].
        let mut acc = [[vdupq_n_s32(0); 2]; 2];
        let mut i = 0;
        while i < len {
            // SAFETY: `i + 8 <= len` for every row.
            unsafe {
                let pair = |r: &[&[i8]; TILE], p: usize| {
                    vcombine_s8(
                        vld1_s8(r[2 * p].as_ptr().add(i)),
                        vld1_s8(r[2 * p + 1].as_ptr().add(i)),
                    )
                };
                let xp = [pair(x, 0), pair(x, 1)];
                let wp = [pair(w, 0), pair(w, 1)];
                for p in 0..2 {
                    for q in 0..2 {
                        acc[p][q] = smmla(acc[p][q], xp[p], wp[q]);
                    }
                }
            }
            i += 8;
        }
        let mut d = [[0i32; TILE]; TILE];
        for p in 0..2 {
            for q in 0..2 {
                let a = acc[p][q];
                d[2 * p][2 * q] = vgetq_lane_s32::<0>(a);
                d[2 * p][2 * q + 1] = vgetq_lane_s32::<1>(a);
                d[2 * p + 1][2 * q] = vgetq_lane_s32::<2>(a);
                d[2 * p + 1][2 * q + 1] = vgetq_lane_s32::<3>(a);
            }
        }
        d
    }

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: the caller is compiled with `dotprod` enabled and only
        // dispatched to after runtime detection.
        unsafe {
            core::arch::asm!(
                "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) acc,
                in(vreg) a,
                in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    /// # Safety
    /// Needs FEAT_DotProd; rows are equal length, multiples of 16.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot4(w: &[&[i8]; TILE], x: &[&[i8]; TILE]) -> [[i32; TILE]; TILE] {
        let len = x[0].len();
        let mut acc = [[vdupq_n_s32(0); TILE]; TILE];
        let mut i = 0;
        while i < len {
            // SAFETY: `i + 16 <= len` for every row (equal lengths, multiple of 16).
            unsafe {
                let wv: [int8x16_t; TILE] = std::array::from_fn(|v| vld1q_s8(w[v].as_ptr().add(i)));
                for u in 0..TILE {
                    let xv = vld1q_s8(x[u].as_ptr().add(i));
                    for v in 0..TILE {
                        acc[u][v] = sdot(acc[u][v], xv, wv[v]);
                    }
                }
            }
            i += 16;
        }
        std::array::from_fn(|u| std::array::from_fn(|v| vaddvq_s32(acc[u][v])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv_ref(
        x: &[f32],
        w: &[f32],
        b: &[f32],
        co: usize,
        ci: usize,
        k: usize,
        t: usize,
        dil: usize,
        pad: usize,
    ) -> Vec<f32> {
        let n = t + 2 * pad - dil * (k - 1);
        let mut y = vec![0.0f32; co * n];
        for o in 0..co {
            for i in 0..n {
                let mut s = f64::from(b[o]);
                for c in 0..ci {
                    for j in 0..k {
                        let p = (i + j * dil) as isize - pad as isize;
                        if p >= 0 && (p as usize) < t {
                            s += f64::from(w[(o * ci + c) * k + j])
                                * f64::from(x[c * t + p as usize]);
                        }
                    }
                }
                y[o * n + i] = s as f32;
            }
        }
        y
    }

    #[test]
    fn matches_f32_conv_within_int8_error() {
        let mut seed = 0x1234_5678_u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        for &(co, ci, k, dil, t) in &[(8, 20, 3, 1, 37), (22, 64, 7, 3, 130), (5, 16, 11, 5, 9)] {
            let pad = dil * (k - 1) / 2;
            let x: Vec<f32> = (0..ci * t).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..co * ci * k).map(|_| rnd() * 0.1).collect();
            let b: Vec<f32> = (0..co).map(|_| rnd()).collect();
            let q = QConv1d::new(&w, Some(&b), co, ci, k, dil, pad);
            let got = q.forward(&x, t);
            let want = conv_ref(&x, &w, &b, co, ci, k, t, dil, pad);
            assert_eq!(got.len(), want.len());
            let (mut e, mut s) = (0.0f64, 0.0f64);
            for (g, r) in got.iter().zip(&want) {
                e += f64::from(g - r).powi(2);
                s += f64::from(*r).powi(2);
            }
            let snr = 10.0 * (s / e).log10();
            assert!(snr > 30.0, "co{co} ci{ci} k{k}: SNR {snr:.1} dB");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vnni_matches_portable() {
        if !(std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vl"))
        {
            return;
        }
        let rows: Vec<Vec<i8>> = (0..8)
            .map(|r| (0..64).map(|i| ((i * 41 + r * 17) % 255) as i8).collect())
            .collect();
        let w: [&[i8]; TILE] = std::array::from_fn(|v| rows[v].as_slice());
        let x: [&[i8]; TILE] = std::array::from_fn(|u| rows[4 + u].as_slice());
        assert_eq!(unsafe { vnni::dot4(&w, &x) }, dot4_portable(&w, &x));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_portable() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let rows: Vec<Vec<i8>> = (0..8)
            .map(|r| (0..48).map(|i| ((i * 37 + r * 11) % 255) as i8).collect())
            .collect();
        let w: [&[i8]; TILE] = std::array::from_fn(|v| rows[v].as_slice());
        let x: [&[i8]; TILE] = std::array::from_fn(|u| rows[4 + u].as_slice());
        assert_eq!(unsafe { neon::dot4(&w, &x) }, dot4_portable(&w, &x));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn mmla_matches_portable() {
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            eprintln!("no i8mm: skipped");
            return;
        }
        let rows: Vec<Vec<i8>> = (0..8)
            .map(|r| (0..48).map(|i| ((i * 53 + r * 29) % 255) as i8).collect())
            .collect();
        let w: [&[i8]; TILE] = std::array::from_fn(|v| rows[v].as_slice());
        let x: [&[i8]; TILE] = std::array::from_fn(|u| rows[4 + u].as_slice());
        assert_eq!(unsafe { neon::dot4_mmla(&w, &x) }, dot4_portable(&w, &x));
    }
}

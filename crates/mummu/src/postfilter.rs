//! Cheap, non-learned cleanup for vocoder output: what a lossy vocoder
//! shortcut (e.g. Kokoro's dropped kernel-11 branch) may pair with so the
//! shortcut stays usable. Each filter is O(n) or one short STFT pass.

/// A post-vocoder filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostFilter {
    /// 2nd-order Butterworth low-pass at 7 kHz.
    LowPass,
    /// Dynamic de-esser: the band above 5 kHz is turned down where it
    /// dominates the frame's envelope.
    DeEss,
    /// Spectral gate: per-bin soft subtraction of a noise floor (the 10th
    /// percentile of each bin over the clip).
    SpectralGate,
    /// Harmonic smoothing: each bin's magnitude becomes the median of its
    /// 3-frame neighbourhood (phase kept), damping frame-rate buzz.
    MagSmooth,
}

impl PostFilter {
    /// Every filter.
    pub const ALL: [Self; 4] = [Self::LowPass, Self::DeEss, Self::SpectralGate, Self::MagSmooth];

    /// Short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LowPass => "lowpass7k",
            Self::DeEss => "deess",
            Self::SpectralGate => "specgate",
            Self::MagSmooth => "magsmooth",
        }
    }

    /// Filter `pcm` (mono, `rate` Hz) in place.
    pub fn apply(self, pcm: &mut [f32], rate: u32) {
        match self {
            Self::LowPass => Biquad::lowpass(7000.0, rate).run(pcm),
            Self::DeEss => deess(pcm, rate),
            Self::SpectralGate => stft_process(pcm, spectral_gate),
            Self::MagSmooth => stft_process(pcm, mag_smooth),
        }
    }
}

#[derive(Clone, Copy)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
}

impl Biquad {
    fn lowpass(fc: f32, rate: u32) -> Self {
        let w = std::f32::consts::TAU * fc / rate as f32;
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b: [(1.0 - c) / 2.0 / a0, (1.0 - c) / a0, (1.0 - c) / 2.0 / a0],
            a: [-2.0 * c / a0, (1.0 - alpha) / a0],
        }
    }

    fn run(self, x: &mut [f32]) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f32, 0.0, 0.0, 0.0);
        for v in x.iter_mut() {
            let y = self.b[0] * *v + self.b[1] * x1 + self.b[2] * x2 - self.a[0] * y1 - self.a[1] * y2;
            (x2, x1, y2, y1) = (x1, *v, y1, y);
            *v = y;
        }
    }
}

fn deess(x: &mut [f32], rate: u32) {
    let mut low = x.to_vec();
    Biquad::lowpass(5000.0, rate).run(&mut low);
    // Envelopes (≈ 5 ms one-pole) of the whole signal and the high band.
    let k = 1.0 - (-1.0 / (0.005 * rate as f32)).exp();
    let (mut ex, mut eh) = (0.0f32, 0.0f32);
    for (v, l) in x.iter_mut().zip(&low) {
        let h = *v - l;
        ex += k * (v.abs() - ex);
        eh += k * (h.abs() - eh);
        // The high band may carry at most half the envelope.
        let g = if eh > 0.5 * ex && eh > 1e-6 { 0.5 * ex / eh } else { 1.0 };
        *v = l + g * h;
    }
}

const N: usize = 512;
const HOP: usize = 128;

/// In-place radix-2 complex FFT (`inverse`: unscaled inverse).
fn fft(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = std::f32::consts::TAU / len as f32 * if inverse { 1.0 } else { -1.0 };
        let (ws, wc) = ang.sin_cos();
        for s in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (a, b) = (s + k, s + k + len / 2);
                let tr = re[b] * cr - im[b] * ci;
                let ti = re[b] * ci + im[b] * cr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
        }
        len <<= 1;
    }
}

/// STFT (sqrt-Hann, 512 / hop 128) → `f(magnitudes)` (frames × bins,
/// edited in place; phases kept) → overlap-add.
fn stft_process(x: &mut [f32], f: fn(&mut [Vec<f32>])) {
    let n = x.len();
    if n < N {
        return;
    }
    let win: Vec<f32> = (0..N).map(|i| (std::f32::consts::PI * i as f32 / N as f32).sin()).collect();
    let bins = N / 2 + 1;
    let frames = (n + N) / HOP;
    let padded: Vec<f32> = std::iter::repeat_n(0.0, N).chain(x.iter().copied()).chain(std::iter::repeat_n(0.0, N)).collect();
    let mut mags = Vec::with_capacity(frames);
    let mut phases = Vec::with_capacity(frames);
    for t in 0..frames {
        let mut re: Vec<f32> = (0..N).map(|i| padded[t * HOP + i] * win[i]).collect();
        let mut im = vec![0.0; N];
        fft(&mut re, &mut im, false);
        mags.push((0..bins).map(|k| re[k].hypot(im[k])).collect::<Vec<f32>>());
        phases.push((0..bins).map(|k| im[k].atan2(re[k])).collect::<Vec<f32>>());
    }
    f(&mut mags);
    let mut out = vec![0.0f32; padded.len()];
    let mut norm = vec![0.0f32; padded.len()];
    for t in 0..frames {
        let (mut re, mut im) = (vec![0.0; N], vec![0.0; N]);
        for k in 0..bins {
            let (s, c) = phases[t][k].sin_cos();
            re[k] = mags[t][k] * c;
            im[k] = mags[t][k] * s;
            if k > 0 && k < N / 2 {
                re[N - k] = re[k];
                im[N - k] = -im[k];
            }
        }
        fft(&mut re, &mut im, true);
        for i in 0..N {
            out[t * HOP + i] += re[i] / N as f32 * win[i];
            norm[t * HOP + i] += win[i] * win[i];
        }
    }
    for (i, v) in x.iter_mut().enumerate() {
        let w = norm[N + i];
        *v = if w > 1e-6 { out[N + i] / w } else { 0.0 };
    }
}

fn spectral_gate(m: &mut [Vec<f32>]) {
    let bins = m.first().map_or(0, Vec::len);
    for k in 0..bins {
        let mut col: Vec<f32> = m.iter().map(|f| f[k]).collect();
        let q = col.len() / 10;
        let floor = *col.select_nth_unstable_by(q, f32::total_cmp).1;
        for f in m.iter_mut() {
            let r = 1.5 * floor / f[k].max(1e-9);
            f[k] *= (1.0 - r * r).max(0.1 * 0.1).sqrt();
        }
    }
}

fn mag_smooth(m: &mut [Vec<f32>]) {
    let src = m.to_vec();
    for t in 1..m.len().saturating_sub(1) {
        for k in 0..m[t].len() {
            let (a, b, c) = (src[t - 1][k], src[t][k], src[t + 1][k]);
            m[t][k] = a.max(b).min(a.min(b).max(c)); // median of 3
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_round_trip_is_identity() {
        let mut x: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.05).sin() * 0.3 + (i as f32 * 0.31).cos() * 0.1).collect();
        let y = x.clone();
        stft_process(&mut x, |_| {});
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-3, "max err {err}");
    }

    #[test]
    fn lowpass_passes_low_and_cuts_high() {
        let tone = |f: f32| -> Vec<f32> { (0..24000).map(|i| (std::f32::consts::TAU * f * i as f32 / 24000.0).sin()).collect() };
        let rms = |x: &[f32]| (x[4000..].iter().map(|v| v * v).sum::<f32>() / (x.len() - 4000) as f32).sqrt();
        let (mut lo, mut hi) = (tone(500.0), tone(11000.0));
        PostFilter::LowPass.apply(&mut lo, 24000);
        PostFilter::LowPass.apply(&mut hi, 24000);
        assert!(rms(&lo) > 0.65 && rms(&hi) < 0.15, "{} {}", rms(&lo), rms(&hi));
    }
}

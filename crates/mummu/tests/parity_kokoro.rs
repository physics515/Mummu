//! Kokoro-82M parity gate vs the **fp32 PyTorch reference** (`hexgrad/kokoro`
//! `KModel.forward_with_tokens`, same `kokoro-v1_0.pth`), vocoder noise off
//! on both sides (`torch.rand`/`randn_like` → 0 in the reference; `noise_seed:
//! None` here).
//!
//! Golden files come from `tools/kokoro_reference.py` (one `s{i}.dur.i32` and
//! `s{i}.pcm.f32` per line of `ids.txt`, Tang's own phoneme ids). Ignored by
//! default; run with
//!
//! ```text
//! MUMMU_KOKORO_PTH=path/to/kokoro-v1_0.pth \
//! MUMMU_KOKORO_GOLDEN=path/to/golden \
//! MUMMU_KOKORO_VOICE=path/to/af_heart.f32 \
//!   cargo test -p mummu --release --test parity_kokoro -- --ignored --nocapture
//! ```
//!
//! `MUMMU_KOKORO_GPU=1` runs the same gate on wgpu; `MUMMU_KOKORO_HALF=1`
//! runs it with the vocoder's convolutions in f16, `MUMMU_KOKORO_INT8=1` with
//! its stride-1 convolutions on the int8 host kernel. `MUMMU_KOKORO_INT8_DECODER=1` adds the decoder blocks. `MUMMU_KOKORO_STREAM=N`
//! runs [`Kokoro::synth_stream`] with an `N`-step first window instead.
//!
//! Gate: durations **identical** on every sentence; audio within
//! [`MAX_ABS`] sample-wise and SNR ≥ [`MIN_SNR_DB`] against the reference.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::PathBuf;

use mummu::models::kokoro::{Kokoro, read_voice};

/// Largest tolerated |Δsample| (full scale ±1).
const MAX_ABS: f32 = 0.25;
/// Smallest tolerated signal-to-error ratio.
const MIN_SNR_DB: f64 = 20.0;
/// Vocoder noise seed; the reference replays the same splitmix64 stream.
const SEED: u64 = 42;

/// Largest tolerated spectral convergence `‖|S| − |S_ref|‖ / ‖|S_ref|‖`
/// (512-point Hann STFT, hop 256): the phase-insensitive check.
const MAX_SPECTRAL: f64 = 0.05;

/// Magnitude spectrogram, 512-point periodic Hann, hop 256 (naive DFT; test-only).
fn spectrogram(x: &[f32]) -> Vec<f64> {
    const N: usize = 512;
    const H: usize = 256;
    let win: Vec<f64> = (0..N)
        .map(|n| (std::f64::consts::PI * n as f64 / N as f64).sin().powi(2))
        .collect();
    let cs: Vec<(f64, f64)> = (0..N)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / N as f64;
            (a.cos(), a.sin())
        })
        .collect();
    let mut out = vec![];
    let mut f = 0;
    while f + N <= x.len() {
        let fr: Vec<f64> = (0..N).map(|n| f64::from(x[f + n]) * win[n]).collect();
        for k in 0..=N / 2 {
            let (mut re, mut im) = (0.0, 0.0);
            for (n, v) in fr.iter().enumerate() {
                let (c, s) = cs[(k * n) % N];
                re += v * c;
                im -= v * s;
            }
            out.push(re.hypot(im));
        }
        f += H;
    }
    out
}

fn env(k: &str) -> PathBuf {
    std::env::var_os(k).map_or_else(|| panic!("set {k}"), PathBuf::from)
}

fn read<T: Copy>(p: &std::path::Path, f: fn([u8; 4]) -> T) -> Vec<T> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .chunks_exact(4)
        .map(|c| f([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
#[ignore = "needs kokoro-v1_0.pth + golden files"]
fn kokoro_matches_pytorch_fp32() {
    let device = if std::env::var_os("MUMMU_KOKORO_GPU").is_some() {
        mummu::backend::gpu_device()
    } else {
        mummu::backend::cpu_device()
    };
    let mut model = Kokoro::load(&env("MUMMU_KOKORO_PTH"), &device).expect("load");
    model.set_half_vocoder(std::env::var_os("MUMMU_KOKORO_HALF").is_some());
    // Default: Mummu's own choice (int8 + calibrated decoder on the CPU).
    // `MUMMU_KOKORO_FP32=1`: everything fp32, as a diagnostic.
    if std::env::var_os("MUMMU_KOKORO_FP32").is_some() {
        model.set_int8_vocoder(false).expect("fp32 vocoder");
        model.set_int8_decoder(false).expect("fp32 decoder");
    }
    let voice = read_voice(&env("MUMMU_KOKORO_VOICE")).expect("voice");
    let golden = env("MUMMU_KOKORO_GOLDEN");
    let ids = std::fs::read_to_string(golden.join("ids.txt")).expect("ids.txt");
    match std::env::var("MUMMU_KOKORO_INT8_DECODER").as_deref() {
        // `cal=PATH`: calibrate on PATH's sentences (one id list per line);
        // keep them disjoint from the golden set.
        Ok(v) if v.starts_with("cal=") => {
            let cal: Vec<Vec<u32>> = std::fs::read_to_string(&v[4..])
                .expect("calibration ids")
                .lines()
                .map(|l| l.split_whitespace().map(|t| t.parse().expect("id")).collect())
                .collect();
            model
                .set_int8_decoder_calibrated(&cal, &voice)
                .expect("int8 decoder (calibrated)");
        }
        // `json=PATH`: saved calibration.
        Ok(v) if v.starts_with("json=") => model
            .set_int8_decoder_from(&std::fs::read_to_string(&v[5..]).expect("calibration"))
            .expect("int8 decoder (saved calibration)"),
        Ok(_) => model.set_int8_decoder(true).expect("int8 decoder"),
        Err(_) => {}
    }
    for (i, line) in ids.lines().enumerate() {
        let ids: Vec<u32> = line
            .split_whitespace()
            .map(|t| t.parse().expect("id"))
            .collect();
        let style = Kokoro::style_row(&voice, ids.len());
        let out = match std::env::var("MUMMU_KOKORO_STREAM") {
            Ok(n) => {
                let n: usize = n.parse().expect("MUMMU_KOKORO_STREAM steps");
                model
                    .synth_stream(&ids, style, 1.0, Some(SEED), n, |_| {})
                    .expect("synth")
                    .0
            }
            Err(_) => model.synth(&ids, style, 1.0, Some(SEED)).expect("synth"),
        };
        let want_dur = read(&golden.join(format!("s{i}.dur.i32")), i32::from_le_bytes);
        let got_dur: Vec<i32> = out.durations.iter().map(|&d| d as i32).collect();
        assert_eq!(got_dur, want_dur, "sentence {i}: durations differ");
        let want = read(&golden.join(format!("s{i}.pcm.f32")), f32::from_le_bytes);
        assert_eq!(out.pcm.len(), want.len(), "sentence {i}: length");
        let (mut sig, mut err, mut max) = (0f64, 0f64, 0f32);
        for (a, b) in out.pcm.iter().zip(&want) {
            sig += f64::from(*b) * f64::from(*b);
            err += f64::from(a - b) * f64::from(a - b);
            max = max.max((a - b).abs());
        }
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        let (a, b) = (spectrogram(&out.pcm), spectrogram(&want));
        let num: f64 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f64 = b.iter().map(|y| y * y).sum();
        let sc = (num / den).sqrt();
        println!(
            "sentence {i}: {} tokens, {} frames, max|Δ| {max:.2e}, SNR {snr:.1} dB, spectral convergence {sc:.4}",
            ids.len(),
            got_dur.iter().sum::<i32>()
        );
        assert!(
            max <= MAX_ABS && snr >= MIN_SNR_DB && sc <= MAX_SPECTRAL,
            "sentence {i}: audio off (max {max}, SNR {snr}, spectral {sc})"
        );
    }
}

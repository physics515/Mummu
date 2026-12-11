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
//! The model runs as Mummu configures it ([`mummu::auto`]); `MUMMU_AUTO=off`
//! for full precision. `MUMMU_KOKORO_GPU=1` runs on wgpu, `MUMMU_KOKORO_STREAM=N`
//! runs [`Kokoro::synth_stream`] with an `N`-step first window.
//!
//! Gate: durations **identical** on every sentence, and the audio
//! **intelligible**: with a Whisper checkpoint ([`mummu::eval::asr`]) each
//! sentence's transcript may have at most 5 points more word error rate,
//! against the reference audio's own transcript, than the reference audio
//! has; without one, [`mummu::auto::Output::acceptable`] (log-spectral
//! distance ≤ 2 dB). SNR, max|Δ| and spectral convergence
//! against the reference are printed as diagnostics only.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::PathBuf;

use mummu::models::kokoro::{Kokoro, read_voice};

/// Vocoder noise seed; the reference replays the same splitmix64 stream.
const SEED: u64 = 42;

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
    let model = Kokoro::load(&env("MUMMU_KOKORO_PTH"), &device).expect("load");
    // Mummu's own choice (`mummu::auto`); `MUMMU_AUTO=off` for the plain
    // fp32 diagnostic.
    let voice = read_voice(&env("MUMMU_KOKORO_VOICE")).expect("voice");
    let golden = env("MUMMU_KOKORO_GOLDEN");
    let ids = std::fs::read_to_string(golden.join("ids.txt")).expect("ids.txt");
    let mut wers: Vec<f64> = Vec::new();
    let mut bad: Vec<String> = Vec::new();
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
        let rate = mummu::models::kokoro::SAMPLE_RATE;
        let lsd = mummu::auto::log_spectral_distance(&out.pcm, &want, rate);
        println!("sentence {i}: log-spectral distance {lsd:.2} dB");
        // Intelligibility when Whisper is available: the expected text is
        // the reference audio's own transcript, and Mummu's output may score
        // at most 5 WER points worse against it than the reference does.
        if let Some(w) = mummu::eval::asr() {
            let heard = mummu::eval::transcribe(&w, &want, rate).expect("transcribe reference");
            let said = mummu::eval::transcribe(&w, &out.pcm, rate).expect("transcribe output");
            let (ref_wer, got_wer) = (mummu::eval::wer(&heard, &heard), mummu::eval::wer(&heard, &said));
            println!("sentence {i}: reference heard {heard:?}");
            println!("sentence {i}: mummu heard     {said:?}  WER {:.1} % (reference {:.1} %)", got_wer * 100.0, ref_wer * 100.0);
            wers.push(got_wer);
            if got_wer > ref_wer + mummu::auto::AUDIO_MAX_WER_RISE + 1e-9 {
                bad.push(format!("sentence {i}: WER {:.1} % > reference {:.1} % + 5 points", got_wer * 100.0, ref_wer * 100.0));
            }
            continue;
        }
        let got = mummu::auto::Output::Audio { pcm: out.pcm.clone(), rate, text: None };
        let base = mummu::auto::Output::Audio { pcm: want.clone(), rate, text: None };
        assert!(got.acceptable(&base), "sentence {i}: audio not acceptable (LSD {lsd:.2} dB)");
    }
    if !wers.is_empty() {
        println!("mean WER {:.1} % over {} sentences", wers.iter().sum::<f64>() / wers.len() as f64 * 100.0, wers.len());
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

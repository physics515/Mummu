//! Branch drop × post-vocoder filter study:
//! `kokoro-postfilter PTH OUTDIR [LABEL]`.
//!
//! Synthesises Kokoro's auto sample (six sentences) at every
//! `kokoro.vocoder.branch_drop` level, each raw and through every
//! [`PostFilter`], and reports per combination: synth time, filter cost
//! (ms per second of audio), log-spectral distance to the default output
//! (all knobs exact) and Whisper WER against the sentences' text. WAVs go to
//! `OUTDIR/<combination>/s{i}.wav`. The default clips are saved as
//! `OUTDIR/default.f32` on the first run; with `MUMMU_KOKORO_PRUNED` set
//! (distilled weights, pinned branch level) run again with a LABEL and the
//! saved default is the reference.

use std::path::Path;
use std::time::Instant;

use mummu::auto::{AutoModel, Output};
use mummu::models::kokoro::{Kokoro, SAMPLE_RATE, SAMPLE_TEXT};
use mummu::postfilter::PostFilter;

fn clips(m: &Kokoro) -> (Vec<Vec<f32>>, f64) {
    let mut best = f64::MAX;
    let mut out = Vec::new();
    for _ in 0..2 {
        let t = Instant::now();
        let Output::Clips { clips, .. } = m.run_sample().expect("sample") else { panic!("not clips") };
        best = best.min(t.elapsed().as_secs_f64());
        out = clips;
    }
    (out, best)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 3, "usage: kokoro-postfilter PTH OUTDIR [LABEL]");
    let dir = Path::new(&a[2]);
    std::fs::create_dir_all(dir).expect("outdir");
    let mut m = Kokoro::load(Path::new(&a[1]), &mummu::backend::cpu_device()).expect("load");
    let knobs = m.knobs();
    for i in 0..knobs.len() {
        m.set_knob(i, 0);
    }
    let bd = knobs.iter().position(|k| k.name == "kokoro.vocoder.branch_drop").expect("branch knob");
    let rate = SAMPLE_RATE;
    let ref_path = dir.join("default.f32");
    let pruned = std::env::var_os("MUMMU_KOKORO_PRUNED").is_some();
    let (default, t_default) = if pruned {
        let b = std::fs::read(&ref_path).expect("run once without MUMMU_KOKORO_PRUNED first");
        let mut v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut out = Vec::new();
        while !v.is_empty() {
            let n = v.remove(0) as usize;
            out.push(v.drain(..n).collect::<Vec<f32>>());
        }
        (out, f64::NAN)
    } else {
        let (c, t) = clips(&m);
        let mut b = Vec::new();
        for x in &c {
            b.extend_from_slice(&(x.len() as f32).to_le_bytes());
            x.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        }
        std::fs::write(&ref_path, b).expect("save default");
        (c, t)
    };
    let audio_s: f64 = default.iter().map(|c| c.len() as f64).sum::<f64>() / f64::from(rate);
    let wer = |c: &[Vec<f32>]| -> f64 {
        c.iter().zip(SAMPLE_TEXT).filter_map(|(x, t)| mummu::eval::speech_wer(x, rate, t)).sum::<f64>() / c.len() as f64
    };
    let lsd = |c: &[Vec<f32>]| -> (f64, f64) {
        let v: Vec<f64> = c.iter().zip(&default).map(|(x, d)| mummu::auto::log_spectral_distance(x, d, rate)).collect();
        (v.iter().sum::<f64>() / v.len() as f64, v.iter().copied().fold(0.0, f64::max))
    };
    let save = |name: &str, c: &[Vec<f32>]| {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).expect("dir");
        for (i, x) in c.iter().enumerate() {
            write_wav(&d.join(format!("s{i}.wav")), x);
        }
    };
    println!("audio {audio_s:.2} s over {} sentences; default synth {:.0} ms, WER {:.3}", default.len(), t_default * 1e3, wer(&default));
    println!("{:<34} {:>9} {:>8} {:>10} {:>8} {:>8} {:>6}", "combination", "synth ms", "speedup", "filt ms/s", "LSD avg", "LSD max", "WER");
    let levels: Vec<usize> = if pruned { vec![usize::MAX] } else { (0..knobs[bd].settings).collect() };
    for l in levels {
        let (base_name, raw, t) = if l == usize::MAX {
            let (c, t) = clips(&m);
            (a.get(3).cloned().unwrap_or_else(|| "pruned".into()), c, t)
        } else {
            m.set_knob(bd, l);
            let (c, t) = clips(&m);
            (if l == 0 { "default".to_string() } else { format!("branch_drop_{l}") }, c, t)
        };
        for f in std::iter::once(None).chain(PostFilter::ALL.map(Some)) {
            let mut c = raw.clone();
            let t0 = Instant::now();
            if let Some(f) = f {
                c.iter_mut().for_each(|x| f.apply(x, rate));
            }
            let ft = t0.elapsed().as_secs_f64();
            let name = match f {
                Some(f) => format!("{base_name}+{}", f.name()),
                None => base_name.clone(),
            };
            let (la, lm) = lsd(&c);
            println!(
                "{name:<34} {:>9.0} {:>7.2}x {:>10.2} {la:>8.2} {lm:>8.2} {:>6.3}",
                (t + ft) * 1e3,
                if t_default.is_nan() { f64::NAN } else { t_default / (t + ft) },
                ft * 1e3 / audio_s,
                wer(&c)
            );
            save(&name, &c);
        }
    }
}

/// 16-bit PCM mono WAV.
fn write_wav(p: &Path, pcm: &[f32]) {
    let n = pcm.len() as u32 * 2;
    let mut b = Vec::with_capacity(44 + n as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + n).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    b.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&n.to_le_bytes());
    for v in pcm {
        b.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(p, b).expect("write wav");
}

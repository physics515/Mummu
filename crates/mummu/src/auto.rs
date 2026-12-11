//! **Automatic per-model optimisation.** A model describes itself through
//! [`AutoModel`] (a sample input, its quantisable layers, where its pool
//! goes); [`tune`] then picks and caches, per (weights, machine):
//!
//! - the worker count and CPU pinning (fastest CPUs first, timed on the
//!   sample),
//! - int8 calibration for every [`QuantSite`] (per-channel activation maxima
//!   recorded on the sample, used for SmoothQuant migration).
//!
//! - every lossy [`Knob`] (frame gating, conv channel experts, magnitude
//!   thresholding, LSTM pruning / low rank, …): the fastest setting whose
//!   sample output stays [`Output::acceptable`] against full precision, and
//!   only when it is measurably faster than the exact setting.
//!
//! Results live in [`crate::persist`], so the first load pays for the tune
//! and later loads read it. New models get every rule here by implementing
//! the trait; a rule added here reaches every model that implements it.

use std::sync::Arc;

/// A layer that can run in int8 after calibration.
pub trait QuantSite {
    /// Start recording per-input-channel `max |x|`.
    fn begin_calibration(&mut self);
    /// Stop recording (or install `amax` from a cache) and switch int8 on.
    ///
    /// # Errors
    /// The layer can't be quantised.
    fn quantise(&mut self, amax: Option<Vec<f32>>) -> Result<(), String>;
    /// The calibration in use.
    fn calibration(&self) -> Option<Vec<f32>>;
    /// Back to full precision (keeps the calibration).
    fn release(&mut self);
}

/// A lossy shortcut with ordered settings: 0 is exact (off), higher levels
/// are more aggressive (assumed monotone in quality loss). [`tune`] keeps
/// the fastest acceptable level. `MUMMU_KNOB_<NAME>=level` forces one
/// (name upper-cased, non-alphanumerics as `_`); `MUMMU_KNOBS=off` turns
/// every knob off.
pub trait Knob {
    /// Stable name (cache key and env override).
    fn name(&self) -> String;
    /// Number of settings (≥ 1).
    fn levels(&self) -> usize;
    /// Switch to `level` (< [`Self::levels`]).
    fn set(&mut self, level: usize);
    /// What `level` means, for traces.
    fn describe(&self, level: usize) -> String {
        format!("level {level}")
    }
}

/// A model's sample output, by kind: decides how [`tune`] judges whether an
/// optimisation kept the output good (not closeness to any reference: each
/// kind's measure is what a listener / reader would notice).
pub enum Output {
    /// Mono audio at `rate` Hz.
    Audio { pcm: Vec<f32>, rate: u32 },
    /// Several mono clips at `rate` Hz (e.g. one per sentence), judged by
    /// the worst clip: a loss confined to short utterances is not averaged
    /// away by long ones.
    Clips { clips: Vec<Vec<f32>>, rate: u32 },
    /// Next-token logits, `vocab` per row: judged by top-1 agreement.
    Logits { rows: Vec<f32>, vocab: usize },
    /// Embeddings, `dim` per row: judged by cosine.
    Embeddings { rows: Vec<f32>, dim: usize },
}

/// Largest acceptable log-spectral distance (dB) for audio.
pub const AUDIO_MAX_LSD_DB: f64 = 2.0;

impl Output {
    /// Is `self` (optimised) as good as `base` (full precision)?
    #[must_use]
    pub fn acceptable(&self, base: &Self) -> bool {
        self.distance(base) <= 1.0
    }

    /// Normalised distance: ≤ 1 acceptable.
    #[must_use]
    pub fn distance(&self, base: &Self) -> f64 {
        match (self, base) {
            (Self::Audio { pcm: a, rate }, Self::Audio { pcm: b, .. }) => {
                log_spectral_distance(a, b, *rate) / AUDIO_MAX_LSD_DB
            }
            (Self::Clips { clips: a, rate }, Self::Clips { clips: b, .. }) if a.len() == b.len() => a
                .iter()
                .zip(b)
                .map(|(a, b)| log_spectral_distance(a, b, *rate) / AUDIO_MAX_LSD_DB)
                .fold(0.0, f64::max),
            (Self::Logits { rows: a, vocab }, Self::Logits { rows: b, .. }) => {
                let am = |r: &[f32]| r.iter().enumerate().fold((0, f32::MIN), |m, (i, v)| if *v > m.1 { (i, *v) } else { m }).0;
                let n = a.len() / vocab;
                let agree = (0..n)
                    .filter(|i| am(&a[i * vocab..(i + 1) * vocab]) == am(&b[i * vocab..(i + 1) * vocab]))
                    .count();
                // 98 % top-1 agreement is the bar.
                (1.0 - agree as f64 / n.max(1) as f64) / 0.02
            }
            (Self::Embeddings { rows: a, dim }, Self::Embeddings { rows: b, .. }) => {
                let n = a.len() / dim;
                let worst = (0..n)
                    .map(|i| {
                        let (x, y) = (&a[i * dim..(i + 1) * dim], &b[i * dim..(i + 1) * dim]);
                        let d: f64 = x.iter().zip(y).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum();
                        let nx: f64 = x.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
                        let ny: f64 = y.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
                        d / (nx * ny).max(1e-12)
                    })
                    .fold(1.0f64, f64::min);
                // cosine ≥ 0.99.
                (1.0 - worst) / 0.01
            }
            _ => f64::INFINITY,
        }
    }
}

/// Mean log-spectral distance (dB) over 25 ms frames, 40 log-spaced bands
/// up to 8 kHz (speech-relevant), ignoring near-silent frames.
#[must_use]
pub fn log_spectral_distance(a: &[f32], b: &[f32], rate: u32) -> f64 {
    let n = a.len().min(b.len());
    let win = (rate as usize / 40).max(64);
    let hop = win / 2;
    let bands: Vec<f64> = (0..=40).map(|i| 80.0 * (8000.0f64 / 80.0).powf(f64::from(i) / 40.0)).collect();
    let spec = |x: &[f32]| -> Vec<f64> {
        bands
            .windows(2)
            .map(|w| {
                let (lo, hi) = (w[0], w[1]);
                let k0 = (lo * win as f64 / f64::from(rate)).floor() as usize;
                let k1 = ((hi * win as f64 / f64::from(rate)).ceil() as usize).max(k0 + 1);
                let mut e = 0.0;
                for k in k0..k1 {
                    let (mut re, mut im) = (0.0f64, 0.0f64);
                    for (t, v) in x.iter().enumerate() {
                        let h = 0.5 - 0.5 * (std::f64::consts::TAU * t as f64 / win as f64).cos();
                        let ph = std::f64::consts::TAU * (k * t) as f64 / win as f64;
                        re += f64::from(*v) * h * ph.cos();
                        im -= f64::from(*v) * h * ph.sin();
                    }
                    e += re * re + im * im;
                }
                e
            })
            .collect()
    };
    let (mut sum, mut cnt) = (0.0, 0usize);
    let mut s = 0;
    while s + win <= n {
        let (fa, fb) = (&a[s..s + win], &b[s..s + win]);
        if fb.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / win as f64 > 1e-6 {
            let (sa, sb) = (spec(fa), spec(fb));
            let d: f64 = sa
                .iter()
                .zip(&sb)
                .map(|(p, q)| (10.0 * ((p + 1e-10) / (q + 1e-10)).log10()).powi(2))
                .sum::<f64>()
                / sa.len() as f64;
            sum += d.sqrt();
            cnt += 1;
        }
        s += hop * 4; // every 4th hop: plenty for a mean
    }
    if cnt == 0 { 0.0 } else { sum / cnt as f64 }
}

/// What [`tune`] needs from a model.
pub trait AutoModel {
    /// Stable id of the weights (changes when they do).
    fn weights_id(&self) -> String;
    /// Run the model's representative sample input once.
    ///
    /// # Errors
    /// The model fails.
    fn run_sample(&self) -> Result<Output, String>;
    /// Layers that may run in int8 (empty: none), each with a group id:
    /// [`tune`] keeps or drops whole groups (layers that must switch
    /// together, or a block).
    fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)>;
    /// Run future work on `pool` (None: the caller's).
    fn set_pool(&mut self, pool: Option<Arc<rayon::ThreadPool>>);
    /// Lossy knobs (default: none), in tuning order.
    fn knobs(&mut self) -> Vec<Box<dyn Knob + '_>> {
        Vec::new()
    }
    /// Gather what the knobs need (calibration statistics, clusterings,
    /// routers) from a run of the sample, or restore it from `cached` (a
    /// string this returned before). Returns the state to cache.
    ///
    /// # Errors
    /// The model fails.
    fn prepare_knobs(&mut self, _cached: Option<&str>) -> Result<Option<String>, String> {
        Ok(None)
    }
}

/// A content id for a weights file: its length plus a hash of its first and
/// last MiB (cheap on multi-GB files, changes with any re-export).
#[must_use]
pub fn file_id(path: &std::path::Path) -> String {
    use std::hash::{Hash, Hasher};
    use std::io::{Read, Seek, SeekFrom};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    if let Ok(mut f) = std::fs::File::open(path) {
        let len = f.metadata().map_or(0, |m| m.len());
        len.hash(&mut h);
        let mut buf = vec![0u8; 1 << 20];
        let n = f.read(&mut buf).unwrap_or(0);
        buf[..n].hash(&mut h);
        if f.seek(SeekFrom::End(-(1i64 << 20).min(len as i64))).is_ok() {
            let n = f.read(&mut buf).unwrap_or(0);
            buf[..n].hash(&mut h);
        }
    }
    format!("{:016x}", h.finish())
}

/// Tune `m` for this machine (cached). On a non-CPU device pass
/// `cpu = false`: nothing host-side is changed.
///
/// # Errors
/// Sampling, quantising or building the pool fails.
pub fn tune<M: AutoModel>(m: &mut M, cpu: bool) -> Result<(), String> {
    // `MUMMU_AUTO=off`: diagnostic baseline (no tuning, fp32 everywhere).
    if !cpu || std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return Ok(());
    }
    let key = format!("{}-{}", m.weights_id(), crate::persist::cpu_fingerprint());
    let on = calibrate(m, &format!("calib-{key}"))?;
    let ranked = crate::backend::cpus_ranked();
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let tkey = format!("threads-{key}");
    // "n" or "n busy": a tune taken while the machine was loaded is
    // provisional and is redone on a later, quiet load.
    let cached = crate::persist::read(&tkey).and_then(|v| {
        let mut it = v.split_whitespace();
        let n: usize = it.next()?.parse().ok()?;
        Some((n, it.next() == Some("busy")))
    });
    let n = match cached {
        Some((n, busy)) if !busy || machine_busy(all) => n,
        _ => {
            let busy = machine_busy(all);
            let n = tune_threads(m, &ranked, all)?;
            crate::persist::write(&tkey, &if busy { format!("{n} busy") } else { n.to_string() });
            n
        }
    };
    m.set_pool(Some(Arc::new(pool_of(&ranked, n)?)));
    tune_knobs(m, &format!("knobs-v4-{key}"), &on)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct KnobCache {
    state: Option<String>,
    levels: Vec<(String, usize)>,
}

fn env_name(n: &str) -> String {
    n.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' }).collect()
}

/// Best-of-two wall time of the sample.
fn time_sample<M: AutoModel>(m: &M) -> Result<(f64, Output), String> {
    let mut best = f64::MAX;
    let mut out = None;
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let o = m.run_sample()?;
        best = best.min(t.elapsed().as_secs_f64());
        out = Some(o);
    }
    Ok((best, out.expect("ran")))
}

/// Pick each knob's level in order: the fastest whose output stays
/// acceptable against full precision, if ≥ 3 % faster than the level before
/// (else exact). Cached with the knobs' prepared state.
fn tune_knobs<M: AutoModel>(m: &mut M, key: &str, on: &[bool]) -> Result<(), String> {
    if std::env::var("MUMMU_KNOBS").is_ok_and(|v| v == "off" || v == "0") {
        return Ok(());
    }
    let trace = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace");
    let forced = |name: &str| -> Option<usize> {
        std::env::var(format!("MUMMU_KNOB_{}", env_name(name))).ok()?.parse().ok()
    };
    let apply_forced = |m: &mut M| {
        for mut k in m.knobs() {
            if let Some(l) = forced(&k.name()) {
                k.set(l.min(k.levels() - 1));
                if trace {
                    eprintln!("mummu::auto: knob {} forced to {}", k.name(), k.describe(l));
                }
            }
        }
    };
    let cached = crate::persist::read(key).and_then(|s| serde_json::from_str::<KnobCache>(&s).ok());
    if let Some(c) = cached {
        m.prepare_knobs(c.state.as_deref())?;
        for mut k in m.knobs() {
            if let Some((_, l)) = c.levels.iter().find(|(n, _)| *n == k.name()) {
                k.set((*l).min(k.levels() - 1));
                if trace && *l > 0 {
                    eprintln!("mummu::auto: knob {} at {} (cached)", k.name(), k.describe(*l));
                }
            }
        }
        apply_forced(m);
        return Ok(());
    }
    let state = m.prepare_knobs(None)?;
    if m.knobs().is_empty() {
        return Ok(());
    }
    // Full-precision reference: the quality bar every knob is judged by.
    for (_, s) in m.quant_sites() {
        s.release();
    }
    let base = m.run_sample()?;
    apply(m, on)?;
    if trace {
        let out = m.run_sample()?;
        eprintln!("mummu::auto: knobs off: distance {:.3}", out.distance(&base));
    }
    let n = m.knobs().len();
    let mut levels = Vec::with_capacity(n);
    for i in 0..n {
        let (name, count) = {
            let ks = m.knobs();
            (ks[i].name(), ks[i].levels())
        };
        // Ascending levels; each acceptable one is timed back-to-back with
        // the incumbent (load on a shared machine drifts between trials).
        let mut cur = 0usize;
        for l in 1..count {
            m.knobs()[i].set(l);
            let (t, o) = time_sample(m)?;
            let d = o.distance(&base);
            if d > 1.0 {
                if trace {
                    eprintln!("mummu::auto: knob {name} {}: distance {d:.3} (not acceptable)", m.knobs()[i].describe(l));
                }
                break;
            }
            m.knobs()[i].set(cur);
            let (tc, _) = time_sample(m)?;
            if trace {
                let dl = m.knobs()[i].describe(l);
                let dc = m.knobs()[i].describe(cur);
                eprintln!("mummu::auto: knob {name} {dl}: {t:.3}s vs {dc} {tc:.3}s, distance {d:.3}");
            }
            if t < tc * 0.97 {
                cur = l;
            }
        }
        m.knobs()[i].set(cur);
        if trace {
            eprintln!("mummu::auto: knob {name} -> {}", m.knobs()[i].describe(cur));
        }
        levels.push((name, cur));
    }
    if let Ok(j) = serde_json::to_string(&KnobCache { state, levels }) {
        crate::persist::write(key, &j);
    }
    apply_forced(m);
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Calib {
    amax: Vec<Option<Vec<f32>>>,
    on: Vec<bool>,
}

fn apply<M: AutoModel>(m: &mut M, on: &[bool]) -> Result<(), String> {
    for ((_, s), on) in m.quant_sites().into_iter().zip(on) {
        if *on { s.quantise(None)? } else { s.release() }
    }
    Ok(())
}

/// Calibrate every site on the sample, quantise, and if the output is no
/// longer acceptable drop (back to full precision) the group whose int8
/// costs the most, until it is. Cached with the calibration.
fn calibrate<M: AutoModel>(m: &mut M, key: &str) -> Result<Vec<bool>, String> {
    let n = m.quant_sites().len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(c) = crate::persist::read(key)
        .and_then(|s| serde_json::from_str::<Calib>(&s).ok())
        .filter(|c| c.amax.len() == n && c.on.len() == n)
    {
        for ((_, s), a) in m.quant_sites().into_iter().zip(c.amax) {
            s.quantise(a)?;
        }
        apply(m, &c.on)?;
        return Ok(c.on);
    }
    m.quant_sites().into_iter().for_each(|(_, s)| s.begin_calibration());
    let base = m.run_sample()?; // full precision while recording
    let groups: Vec<usize> = m.quant_sites().iter().map(|(g, _)| *g).collect();
    let mut on = vec![true; n];
    for (_, s) in m.quant_sites() {
        s.quantise(None)?;
    }
    let trace = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace");
    let mut dist = m.run_sample()?.distance(&base);
    if trace {
        eprintln!("mummu::auto: all {n} sites int8 -> distance {dist:.3}");
    }
    let mut ids: Vec<usize> = groups.clone();
    ids.sort_unstable();
    ids.dedup();
    while dist > 1.0 {
        // The group whose return to full precision helps most.
        let mut best: Option<(f64, usize)> = None;
        for &g in &ids {
            let trial: Vec<bool> = on.iter().zip(&groups).map(|(o, gg)| *o && *gg != g).collect();
            if trial == on {
                continue;
            }
            apply(m, &trial)?;
            let d = m.run_sample()?.distance(&base);
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, g));
            }
        }
        let Some((d, g)) = best else { break };
        on.iter_mut().zip(&groups).filter(|(_, gg)| **gg == g).for_each(|(o, _)| *o = false);
        dist = d;
        if trace {
            eprintln!("mummu::auto: group {g} back to full precision -> distance {dist:.3}");
        }
    }
    apply(m, &on)?;
    let amax = m.quant_sites().iter().map(|(_, s)| s.calibration()).collect();
    if let Ok(j) = serde_json::to_string(&Calib { amax, on: on.clone() }) {
        crate::persist::write(key, &j);
    }
    Ok(on)
}

/// Is the machine loaded enough to skew timings (1-minute load average
/// above half the CPUs)? False where unknown.
fn machine_busy(cpus: usize) -> bool {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .is_some_and(|l| l > cpus as f64 * 0.5)
}

fn pool_of(ranked: &[usize], n: usize) -> Result<rayon::ThreadPool, String> {
    crate::backend::pinned_pool(ranked.iter().take(n).copied().collect(), n)
        .map_err(|e| format!("thread pool: {e}"))
}

/// Time the sample on pools of the fastest 2, 4, 8, … CPUs and at each
/// frequency-cluster boundary; the fastest count wins.
fn tune_threads<M: AutoModel>(m: &mut M, ranked: &[usize], all: usize) -> Result<usize, String> {
    let freq = |c: usize| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"))
            .unwrap_or_default()
    };
    let mut cands: Vec<usize> = std::iter::successors(Some(2usize), |n| n.checked_mul(2))
        .take_while(|n| *n <= all)
        .collect();
    cands.extend((1..ranked.len()).filter(|&i| freq(ranked[i]) != freq(ranked[i - 1])));
    cands.push(all);
    cands.retain(|n| *n >= 2);
    cands.sort_unstable();
    cands.dedup();
    let mut best = (f64::MAX, all);
    for n in cands {
        m.set_pool(Some(Arc::new(pool_of(ranked, n)?)));
        m.run_sample()?; // warm
        let t = std::time::Instant::now();
        m.run_sample()?;
        let dt = t.elapsed().as_secs_f64();
        if dt < best.0 {
            best = (dt, n);
        }
    }
    Ok(best.1)
}

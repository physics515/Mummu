//! **Automatic per-model optimisation.** A model describes itself through
//! [`AutoModel`] (a sample input, its quantisable layers, where its pool
//! goes); [`tune`] then picks and caches, per (weights, machine):
//!
//! - the worker count and CPU pinning (fastest CPUs first, timed on the
//!   sample),
//! - int8 calibration for every [`QuantSite`] (per-channel activation maxima
//!   recorded on the sample, used for SmoothQuant migration).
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
}

/// What [`tune`] needs from a model.
pub trait AutoModel {
    /// Stable id of the weights (changes when they do).
    fn weights_id(&self) -> String;
    /// Run the model's representative sample input once.
    ///
    /// # Errors
    /// The model fails.
    fn run_sample(&self) -> Result<(), String>;
    /// Layers to calibrate and run in int8 (empty: none).
    fn quant_sites(&mut self) -> Vec<&mut dyn QuantSite>;
    /// Run future work on `pool` (None: the caller's).
    fn set_pool(&mut self, pool: Option<Arc<rayon::ThreadPool>>);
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
    calibrate(m, &format!("calib-{key}"))?;
    let ranked = crate::backend::cpus_ranked();
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let tkey = format!("threads-{key}");
    let n = match crate::persist::read(&tkey).and_then(|v| v.trim().parse().ok()) {
        Some(n) => n,
        None => {
            let n = tune_threads(m, &ranked, all)?;
            crate::persist::write(&tkey, &n.to_string());
            n
        }
    };
    m.set_pool(Some(Arc::new(pool_of(&ranked, n)?)));
    Ok(())
}

fn calibrate<M: AutoModel>(m: &mut M, key: &str) -> Result<(), String> {
    if m.quant_sites().is_empty() {
        return Ok(());
    }
    let cached: Option<Vec<Option<Vec<f32>>>> =
        crate::persist::read(key).and_then(|s| serde_json::from_str(&s).ok());
    if let Some(c) = cached.filter(|c| c.len() == m.quant_sites().len()) {
        for (s, a) in m.quant_sites().into_iter().zip(c) {
            s.quantise(a)?;
        }
        return Ok(());
    }
    m.quant_sites().into_iter().for_each(QuantSite::begin_calibration);
    m.run_sample()?;
    let mut out = Vec::new();
    for s in m.quant_sites() {
        s.quantise(None)?;
        out.push(s.calibration());
    }
    if let Ok(j) = serde_json::to_string(&out) {
        crate::persist::write(key, &j);
    }
    Ok(())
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

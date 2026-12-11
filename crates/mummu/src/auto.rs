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
    /// Back to full precision (keeps the calibration).
    fn release(&mut self);
}

/// A model's sample output, by kind: decides how [`tune`] judges whether an
/// optimisation kept the output good (not closeness to any reference: each
/// kind's measure is what a listener / reader would notice).
pub enum Output {
    /// Mono audio at `rate` Hz, optionally of speech meant to say `text`.
    /// With `text` and a Whisper checkpoint ([`crate::eval::asr`]) it is
    /// judged by intelligibility: the transcript's word error rate may rise
    /// at most [`AUDIO_MAX_WER_RISE`] over the full-precision run's.
    /// Otherwise (no text, no ASR) by log-spectral distance.
    Audio { pcm: Vec<f32>, rate: u32, text: Option<String> },
    /// Next-token logits, `vocab` per row: judged by top-1 agreement.
    Logits { rows: Vec<f32>, vocab: usize },
    /// Embeddings, `dim` per row: judged by cosine.
    Embeddings { rows: Vec<f32>, dim: usize },
    /// Per-probe correctness of a task set ([`crate::eval::run_probes`]):
    /// at most [`TASK_MAX_DROP`] fewer probes right than full precision.
    Task { correct: Vec<bool> },
}

/// Largest acceptable rise in speech word error rate (absolute, 5 points).
pub const AUDIO_MAX_WER_RISE: f64 = 0.05;

/// Largest acceptable drop in correctly answered task probes.
pub const TASK_MAX_DROP: usize = 1;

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
            (Self::Audio { pcm: a, rate, text }, Self::Audio { pcm: b, rate: rb, .. }) => {
                let by_wer = text.as_deref().and_then(|t| {
                    let w = crate::eval::asr()?;
                    let got = crate::eval::wer(t, &crate::eval::transcribe(&w, a, *rate).ok()?);
                    let base = crate::eval::wer(t, &crate::eval::transcribe(&w, b, *rb).ok()?);
                    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace") {
                        eprintln!("mummu::auto: WER {got:.3} vs full precision {base:.3}");
                    }
                    Some((got - base).max(0.0) / AUDIO_MAX_WER_RISE)
                });
                by_wer.unwrap_or_else(|| log_spectral_distance(a, b, *rate) / AUDIO_MAX_LSD_DB)
            }
            (Self::Task { correct: a }, Self::Task { correct: b }) => {
                let n = |v: &[bool]| v.iter().filter(|c| **c).count();
                n(b).saturating_sub(n(a)) as f64 / TASK_MAX_DROP as f64
            }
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
    /// Lossy (or placement) knobs [`tune_knobs`] may turn. Default: none.
    fn knobs(&self) -> Vec<Knob> {
        Vec::new()
    }
    /// Put knob `knob` at `setting` (`0` = exact / off).
    fn set_knob(&mut self, _knob: usize, _setting: usize) {}
}

/// One optimisation a model exposes: settings `0..settings`, `0` exact (or
/// off), higher more aggressive. [`tune_knobs`] picks the most aggressive
/// setting whose sample [`Output`] is still [`Output::acceptable`] against
/// the all-exact run AND that is measurably faster than setting 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Knob {
    /// Stable name (part of the cache key).
    pub name: String,
    /// Number of settings (≥ 1).
    pub settings: usize,
}

/// A setting must beat setting 0 by this share of its time to count as
/// "measurably faster".
pub const KNOB_SPEED_MARGIN: f64 = 0.03;

/// Best of two timed sample runs (seconds) and the first run's output.
fn timed_sample<M: AutoModel>(m: &M) -> Result<(Output, f64), String> {
    let t = std::time::Instant::now();
    let out = m.run_sample()?;
    let a = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    m.run_sample()?;
    Ok((out, a.min(t.elapsed().as_secs_f64())))
}

/// Search one knob with every other knob where it is: returns the chosen
/// setting (left applied). `base` is the all-exact output.
///
/// # Errors
/// The sample fails.
pub fn search_knob<M: AutoModel>(m: &mut M, knob: usize, settings: usize, base: &Output) -> Result<usize, String> {
    let trace = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace");
    m.set_knob(knob, 0);
    m.run_sample()?; // warm
    let (_, t0) = timed_sample(m)?;
    let mut best = 0;
    for s in 1..settings {
        m.set_knob(knob, s);
        let (out, t) = timed_sample(m)?;
        let ok = out.acceptable(base);
        if trace {
            eprintln!(
                "mummu::auto: knob {knob} setting {s}: distance {:.3}, {:.1} ms vs {:.1} ms",
                out.distance(base),
                t * 1e3,
                t0 * 1e3
            );
        }
        if !ok {
            break; // settings are ordered: more aggressive only gets worse
        }
        if t < t0 * (1.0 - KNOB_SPEED_MARGIN) {
            best = s;
        }
    }
    m.set_knob(knob, best);
    Ok(best)
}

/// Pick and apply every knob's setting (cached per weights × machine; a
/// choice made on a busy machine is redone on a quiet load). Runs on any
/// device: unlike [`tune`] it changes nothing host-specific.
/// `MUMMU_AUTO=off` leaves every knob at 0.
///
/// # Errors
/// The sample fails.
pub fn tune_knobs<M: AutoModel>(m: &mut M) -> Result<Vec<usize>, String> {
    let knobs = m.knobs();
    if knobs.is_empty() {
        return Ok(Vec::new());
    }
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        (0..knobs.len()).for_each(|i| m.set_knob(i, 0));
        return Ok(vec![0; knobs.len()]);
    }
    let key = format!("{}-{}", m.weights_id(), crate::persist::cpu_fingerprint());
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let cached: Vec<Option<usize>> = knobs
        .iter()
        .map(|k| {
            let v = crate::persist::read(&format!("knob-{key}-{}", k.name))?;
            let mut it = v.split_whitespace();
            let s: usize = it.next()?.parse().ok()?;
            let busy = it.next() == Some("busy");
            (s < k.settings && (!busy || machine_busy(all))).then_some(s)
        })
        .collect();
    if cached.iter().all(Option::is_some) {
        let picks: Vec<usize> = cached.into_iter().map(Option::unwrap_or_default).collect();
        picks.iter().enumerate().for_each(|(i, s)| m.set_knob(i, *s));
        return Ok(picks);
    }
    (0..knobs.len()).for_each(|i| m.set_knob(i, 0));
    let base = m.run_sample()?;
    let busy = machine_busy(all);
    let mut picks = Vec::with_capacity(knobs.len());
    for (i, k) in knobs.iter().enumerate() {
        let s = search_knob(m, i, k.settings, &base)?;
        crate::persist::write(
            &format!("knob-{key}-{}", k.name),
            &if busy { format!("{s} busy") } else { s.to_string() },
        );
        picks.push(s);
    }
    Ok(picks)
}

/// Linux `MemAvailable` in bytes (`None` elsewhere): what placement sizes
/// its fast tier from.
#[must_use]
pub fn mem_available_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// A causal LM's sample for [`AutoModel::run_sample`]: the prompt, then a
/// fixed continuation (the model's own greedy output, recorded on the first
/// call, which [`tune_knobs`] makes with every knob exact) fed one token at
/// a time; one logits row per position. Teacher-forced, so one changed
/// token never cascades.
pub struct LmSample {
    pub prompt: Vec<u32>,
    pub steps: usize,
    seq: std::sync::OnceLock<Vec<u32>>,
}

impl LmSample {
    #[must_use]
    pub const fn new(prompt: Vec<u32>, steps: usize) -> Self {
        Self { prompt, steps, seq: std::sync::OnceLock::new() }
    }

    /// Run the sample on `m`.
    ///
    /// # Errors
    /// Empty prompt or a logits read-back failure.
    pub fn run<M: crate::models::CausalLm>(&self, m: &M, device: &burn::tensor::Device) -> Result<Output, String> {
        if self.prompt.is_empty() {
            return Err("empty sample prompt".into());
        }
        let host = |t: burn::tensor::Tensor<2>| -> Result<Vec<f32>, String> {
            t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))
        };
        let argmax = |r: &[f32]| -> u32 {
            let i = r.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
            u32::try_from(i).unwrap_or(0)
        };
        let mut cache = m.new_cache();
        let mut rows = host(m.forward(&self.prompt, 0, &mut cache, device))?;
        let vocab = rows.len();
        let cont: Vec<u32> = match self.seq.get() {
            Some(s) => s.clone(),
            None => {
                let mut s = Vec::with_capacity(self.steps);
                let mut last = argmax(&rows);
                for i in 0..self.steps {
                    s.push(last);
                    let r = host(m.forward(&[last], self.prompt.len() + i, &mut cache, device))?;
                    last = argmax(&r);
                    rows.extend(r);
                }
                let _ = self.seq.set(s);
                return Ok(Output::Logits { rows, vocab });
            }
        };
        for (i, t) in cont.iter().enumerate() {
            rows.extend(host(m.forward(&[*t], self.prompt.len() + i, &mut cache, device))?);
        }
        Ok(Output::Logits { rows, vocab })
    }
}

/// [`AutoModel`] for a causal LM whose only tunables are knobs (closures
/// over the model's shared pools): what qwen35 and qwen4exp hand to
/// [`tune_knobs`].
pub struct LmKnobs<'a, M: crate::models::CausalLm> {
    pub model: &'a M,
    pub id: String,
    pub sample: LmSample,
    pub device: burn::tensor::Device,
    pub knobs: Vec<(Knob, Box<dyn Fn(usize) + 'a>)>,
}

impl<M: crate::models::CausalLm> AutoModel for LmKnobs<'_, M> {
    fn weights_id(&self) -> String {
        self.id.clone()
    }
    fn run_sample(&self) -> Result<Output, String> {
        self.sample.run(self.model, &self.device)
    }
    fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
        Vec::new()
    }
    fn set_pool(&mut self, _pool: Option<Arc<rayon::ThreadPool>>) {}
    fn knobs(&self) -> Vec<Knob> {
        self.knobs.iter().map(|(k, _)| k.clone()).collect()
    }
    fn set_knob(&mut self, knob: usize, setting: usize) {
        if let Some((_, f)) = self.knobs.get(knob) {
            f(setting);
        }
    }
}

/// The text an LM's tuning sample starts from (tokenized by the model's
/// own tokenizer): ordinary assistant prose, so the judged continuation is
/// the kind of output a reader sees.
pub const LM_SAMPLE_TEXT: &str = "The water cycle describes how water moves between the oceans, the air and the land. Explain it simply, step by step:";

/// Greedy continuation length of an LM sample (50 logits rows with the
/// prompt's: one disagreement is the 98 % bar).
pub const LM_SAMPLE_STEPS: usize = 49;

/// Keep-fractions the FFN router knob steps through (setting 0 exact).
pub const FFN_KEEP_STEPS: [f32; 7] = [1.0, 0.97, 0.94, 0.9, 0.85, 0.8, 0.7];

/// The shared FFN-router knob over `pool`.
#[must_use]
pub fn ffn_router_knob(pool: Arc<crate::nn::ExpertPool>) -> (Knob, Box<dyn Fn(usize)>) {
    (
        Knob { name: "ffn-keep".into(), settings: FFN_KEEP_STEPS.len() },
        Box::new(move |s| pool.set_keep_fraction(FFN_KEEP_STEPS[s.min(FFN_KEEP_STEPS.len() - 1)])),
    )
}

/// Tune a partitioned dense model's FFN router (and lookahead prefetch,
/// when its pool stages): the one call every model with a shared pool makes.
///
/// # Errors
/// The sample fails.
pub fn tune_ffn_router<M: crate::models::CausalLm>(
    model: &M,
    pool: Arc<crate::nn::ExpertPool>,
    id: String,
    prompt: Vec<u32>,
    device: &burn::tensor::Device,
) -> Result<Vec<usize>, String> {
    let mut m = LmKnobs {
        model,
        id,
        sample: LmSample::new(prompt, LM_SAMPLE_STEPS),
        device: device.clone(),
        knobs: {
            let mut k = vec![ffn_router_knob(Arc::clone(&pool))];
            if pool.stageable() {
                k.push(prefetch_knob(pool));
            }
            k
        },
    };
    tune_knobs(&mut m)
}

/// Router-lookahead prefetch over `pool` (lossless; on only when faster):
/// every pooled MoE and partitioned dense FFN offers it when its pool stages.
#[must_use]
pub fn prefetch_knob(pool: Arc<crate::nn::ExpertPool>) -> (Knob, Box<dyn Fn(usize)>) {
    (
        Knob { name: "lookahead-prefetch".into(), settings: 2 },
        Box::new(move |s| pool.set_prefetch(s == 1)),
    )
}

/// The miss split over `pool` (lossless): a share of each routed layer's
/// non-resident experts runs on `device` while the host computes the rest,
/// the share tuned per layer by the AIMD controller.
#[must_use]
pub fn miss_split_knob(pool: Arc<crate::nn::ExpertPool>, device: burn::tensor::Device) -> (Knob, Box<dyn Fn(usize)>) {
    (
        Knob { name: "moe-miss-split".into(), settings: 2 },
        Box::new(move |s| pool.set_miss_split((s == 1).then(|| device.clone()))),
    )
}

/// Hot placement for a staging pool (lossless): the hottest units (persisted
/// hotness under `id`, else the hits seen so far) stay staged on `device`
/// within `budget_bytes`; off evicts them again.
#[must_use]
pub fn hot_stage_knob(
    pool: Arc<crate::nn::ExpertPool>,
    device: burn::tensor::Device,
    id: String,
    budget_bytes: u64,
) -> (Knob, Box<dyn Fn(usize)>) {
    (
        Knob { name: "hot-placement".into(), settings: 2 },
        Box::new(move |s| {
            let hits = if s == 0 { Vec::new() } else { hotness_for(&pool, &id) };
            let one = (0..pool.num_layers())
                .find(|&l| pool.row_len(l) > 0)
                .map_or(0, |l| pool.get(l, 0).stage_bytes())
                .max(1);
            let n_hot = if s == 0 { 0 } else { usize::try_from(budget_bytes / one).unwrap_or(usize::MAX) };
            let promote = |l: usize, e: usize| {
                let x = pool.get(l, e);
                x.stage(&device);
                Some(x)
            };
            let demote = |l: usize, e: usize| {
                let x = pool.get(l, e);
                x.evict();
                Some(x)
            };
            pool.place_hot(&hits, n_hot, &promote, &demote);
        }),
    )
}

/// The routing hotness to place by: fresh hits (merged into what is
/// persisted under `id`) when there are any, else the persisted vector.
fn hotness_for(pool: &crate::nn::ExpertPool, id: &str) -> Vec<u64> {
    let merged = pool.persist_hotness(id);
    if merged.iter().any(|h| *h > 0) { merged } else { pool.saved_hotness(id).unwrap_or(merged) }
}

/// Every auto knob a pooled routed MoE gets: the top-k cap (lossy), then,
/// when the pool stages onto `device`, lookahead prefetch, the miss split
/// and hot placement (lossless, on only when measured faster).
#[must_use]
pub fn pooled_moe_knobs(
    pool: &Arc<crate::nn::ExpertPool>,
    k: usize,
    device: &burn::tensor::Device,
    id: &str,
    hot_budget_bytes: u64,
) -> Vec<(Knob, Box<dyn Fn(usize)>)> {
    let mut knobs = vec![moe_top_k_knob(Arc::clone(pool), k)];
    if pool.stageable() {
        knobs.push(prefetch_knob(Arc::clone(pool)));
        knobs.push(miss_split_knob(Arc::clone(pool), device.clone()));
        knobs.push(hot_stage_knob(Arc::clone(pool), device.clone(), id.to_string(), hot_budget_bytes));
    }
    knobs
}

/// The routed-MoE top-k knob: setting `s` caps k at `k - s`, down to `k/2`.
#[must_use]
pub fn moe_top_k_knob(pool: Arc<crate::nn::ExpertPool>, k: usize) -> (Knob, Box<dyn Fn(usize)>) {
    let k = k.max(1);
    (
        Knob { name: format!("moe-top-k-{k}"), settings: k - k / 2 + usize::from(k > 1) },
        Box::new(move |s| pool.set_top_k_cap(if s == 0 { 0 } else { (k - s).max(1) })),
    )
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
fn calibrate<M: AutoModel>(m: &mut M, key: &str) -> Result<(), String> {
    let n = m.quant_sites().len();
    if n == 0 {
        return Ok(());
    }
    if let Some(c) = crate::persist::read(key)
        .and_then(|s| serde_json::from_str::<Calib>(&s).ok())
        .filter(|c| c.amax.len() == n && c.on.len() == n)
    {
        for ((_, s), a) in m.quant_sites().into_iter().zip(c.amax) {
            s.quantise(a)?;
        }
        return apply(m, &c.on);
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
    if let Ok(j) = serde_json::to_string(&Calib { amax, on }) {
        crate::persist::write(key, &j);
    }
    Ok(())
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

#[cfg(test)]
mod knob_tests {
    use super::*;

    /// A fake model: knob setting `s` takes `20 - 4·s` ms (or flat when
    /// `flat`), and its argmax goes wrong on every row past `bad_from`.
    struct Fake {
        s: usize,
        bad_from: usize,
        flat: bool,
    }

    impl AutoModel for Fake {
        fn weights_id(&self) -> String {
            "fake".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            let ms = if self.flat { 12 } else { 20 - 4 * self.s as u64 };
            std::thread::sleep(std::time::Duration::from_millis(ms));
            let n = 50;
            let mut rows = vec![0f32; n * 2];
            for i in 0..n {
                let wrong = self.s >= self.bad_from && i < 5;
                rows[i * 2 + usize::from(wrong)] = 1.0;
            }
            Ok(Output::Logits { rows, vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 5 }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
    }

    #[test]
    fn knob_search_picks_most_aggressive_acceptable_and_faster() {
        let mut m = Fake { s: 0, bad_from: 4, flat: false };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 5, &base).unwrap(), 3);
        assert_eq!(m.s, 3);
    }

    #[test]
    fn knob_search_keeps_exact_when_not_faster() {
        let mut m = Fake { s: 0, bad_from: 9, flat: true };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 5, &base).unwrap(), 0);
    }

    #[test]
    fn knob_search_keeps_exact_when_first_step_degrades() {
        let mut m = Fake { s: 0, bad_from: 1, flat: false };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 5, &base).unwrap(), 0);
    }

    #[test]
    fn top_k_knob_spans_k_down_to_half() {
        let pool = Arc::new(crate::nn::ExpertPool::new(vec![vec![]]));
        let (k, f) = moe_top_k_knob(Arc::clone(&pool), 8);
        assert_eq!(k.settings, 5);
        f(4);
        assert_eq!(pool.top_k(8), 4);
        f(0);
        assert_eq!(pool.top_k(8), 8);
    }
}

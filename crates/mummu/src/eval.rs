//! **Output-quality evaluators**: is the output *good* — intelligible
//! speech, correct answers — rather than close to some reference
//! implementation. [`crate::auto`] judges every optimisation with these, and
//! the parity tests gate on them.
//!
//! - Speech: [`wer`] of a [`crate::models::whisper`] transcript against the
//!   text that was meant ([`transcribe`] / [`speech_wer`]).
//! - Language models: [`PROBES`], short prompts with checkable answers,
//!   scored by exact match of the greedy output ([`run_probes`]).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use crate::models::whisper::{self, Whisper};

/// Lowercase, punctuation stripped (apostrophes dropped inside words, other
/// marks become spaces), whitespace-split words.
#[must_use]
pub fn normalize_words(s: &str) -> Vec<String> {
    let mut t = String::with_capacity(s.len());
    for c in s.chars() {
        if c == '\'' || c == '\u{2019}' {
            continue;
        }
        if c.is_alphanumeric() {
            t.extend(c.to_lowercase());
        } else {
            t.push(' ');
        }
    }
    t.split_whitespace().map(str::to_string).collect()
}

/// Word error rate of `hypothesis` against `reference` (both
/// [`normalize_words`]): word-level Levenshtein distance over the reference
/// length. 0 = perfect; may exceed 1 with many insertions. An empty
/// reference scores 0 for an empty hypothesis, else 1.
#[must_use]
pub fn wer(reference: &str, hypothesis: &str) -> f64 {
    let (r, h) = (normalize_words(reference), normalize_words(hypothesis));
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rw) in r.iter().enumerate() {
        let mut cur = vec![i + 1; h.len() + 1];
        for (j, hw) in h.iter().enumerate() {
            let sub = prev[j] + usize::from(rw != hw);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[h.len()] as f64 / r.len() as f64
}

/// Where a Whisper checkpoint lives, if anywhere: `MUMMU_WHISPER_DIR`, the
/// path cached under the [`crate::persist`] key `whisper-dir`,
/// `<persist dir>/whisper-tiny.en`, `~/Projects/whisper-tiny.en`. A
/// directory counts when it holds `model.safetensors`.
#[must_use]
pub fn whisper_dir() -> Option<PathBuf> {
    let ok = |p: PathBuf| p.join("model.safetensors").is_file().then_some(p);
    std::env::var_os("MUMMU_WHISPER_DIR")
        .map(PathBuf::from)
        .and_then(ok)
        .or_else(|| crate::persist::read("whisper-dir").map(|s| PathBuf::from(s.trim())).and_then(ok))
        .or_else(|| ok(crate::persist::dir().join("whisper-tiny.en")))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Projects/whisper-tiny.en")).and_then(ok))
}

/// The process's Whisper (loaded once on the CPU), or `None` when no
/// checkpoint is found or it fails to load. `MUMMU_ASR=off` disables it.
#[must_use]
pub fn asr() -> Option<Arc<Whisper>> {
    static W: OnceLock<Option<Arc<Whisper>>> = OnceLock::new();
    W.get_or_init(|| {
        if std::env::var("MUMMU_ASR").is_ok_and(|v| v == "off" || v == "0") {
            return None;
        }
        let dir = whisper_dir()?;
        match Whisper::load(&dir, &crate::backend::cpu_device()) {
            Ok(w) => Some(Arc::new(w)),
            Err(e) => {
                eprintln!("mummu::eval: whisper at {} failed to load: {e}", dir.display());
                None
            }
        }
    })
    .clone()
}

/// Transcript of mono `pcm` at `rate` Hz (resampled to 16 kHz; split into
/// ≤ 30 s windows). Memoised by content, so a baseline judged many times is
/// transcribed once.
///
/// # Errors
/// Decoding the tokens fails.
pub fn transcribe(w: &Whisper, pcm: &[f32], rate: u32) -> Result<String, String> {
    use std::hash::{Hash, Hasher};
    static MEMO: OnceLock<Mutex<std::collections::HashMap<u64, String>>> = OnceLock::new();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    rate.hash(&mut h);
    pcm.iter().for_each(|v| v.to_bits().hash(&mut h));
    let key = h.finish();
    let memo = MEMO.get_or_init(Mutex::default);
    if let Some(t) = memo.lock().ok().and_then(|m| m.get(&key).cloned()) {
        return Ok(t);
    }
    let x = whisper::resample(pcm, rate, whisper::SAMPLE_RATE);
    let win = 30 * whisper::SAMPLE_RATE as usize;
    let mut parts = Vec::new();
    for chunk in x.chunks(win) {
        parts.push(w.transcribe(chunk)?);
    }
    let t = parts.join(" ");
    if let Ok(mut m) = memo.lock() {
        m.insert(key, t.clone());
    }
    Ok(t)
}

/// WER of `pcm` (at `rate`) spoken as `text`, with the process's
/// [`asr`]; `None` without one.
#[must_use]
pub fn speech_wer(pcm: &[f32], rate: u32, text: &str) -> Option<f64> {
    let w = asr()?;
    transcribe(&w, pcm, rate).ok().map(|t| wer(text, &t))
}

/// One LM task probe: a prompt and the answer its greedy completion must
/// start with (compared as [`normalize_words`]).
#[derive(Debug, Clone, Copy)]
pub struct Probe {
    pub prompt: &'static str,
    pub answer: &'static str,
}

/// Short prompts with one checkable answer each: arithmetic, capitals,
/// common completions. Plain-text Q/A, so base and chat models both read
/// them; [`run_probes`] adds a two-shot prefix fixing the answer format.
pub const PROBES: &[Probe] = &[
    Probe { prompt: "What is 2 + 3?", answer: "5" },
    Probe { prompt: "What is 7 + 6?", answer: "13" },
    Probe { prompt: "What is 9 - 4?", answer: "5" },
    Probe { prompt: "What is 6 * 7?", answer: "42" },
    Probe { prompt: "What is 12 + 30?", answer: "42" },
    Probe { prompt: "What is 100 - 1?", answer: "99" },
    Probe { prompt: "What is 8 * 8?", answer: "64" },
    Probe { prompt: "What is the capital of France?", answer: "Paris" },
    Probe { prompt: "What is the capital of Japan?", answer: "Tokyo" },
    Probe { prompt: "What is the capital of Italy?", answer: "Rome" },
    Probe { prompt: "What is the capital of Germany?", answer: "Berlin" },
    Probe { prompt: "What is the capital of Spain?", answer: "Madrid" },
    Probe { prompt: "What is the capital of Egypt?", answer: "Cairo" },
    Probe { prompt: "What color is the sky on a clear day?", answer: "Blue" },
    Probe { prompt: "How many days are in a week?", answer: "7" },
    Probe { prompt: "How many legs does a spider have?", answer: "8" },
    Probe { prompt: "What is the opposite of hot?", answer: "Cold" },
    Probe { prompt: "What comes after Monday?", answer: "Tuesday" },
    Probe { prompt: "What is the largest planet in the solar system?", answer: "Jupiter" },
    Probe { prompt: "What is the chemical symbol for water?", answer: "H2O" },
];

const SHOTS: &str = "Answer with one word or number.\nQ: What is 1 + 1?\nA: 2\nQ: What is the capital of Canada?\nA: Ottawa\n";

/// The full prompt text of `p` (two-shot prefix + `Q: …\nA:`).
#[must_use]
pub fn probe_prompt(p: &Probe) -> String {
    format!("{SHOTS}Q: {}\nA:", p.prompt)
}

/// Does `completion` answer `p` (its first line's words start with the
/// answer's words)?
#[must_use]
pub fn probe_correct(p: &Probe, completion: &str) -> bool {
    let first = completion.trim_start().lines().next().unwrap_or("");
    let (got, want) = (normalize_words(first), normalize_words(p.answer));
    !want.is_empty() && got.len() >= want.len() && got[..want.len()] == want[..]
}

/// Run every [`PROBES`] entry greedily (≤ 8 new tokens) through any
/// [`crate::models::CausalLm`]; returns `Output::Task` with per-probe
/// correctness. Blocks on the model's async decode.
///
/// # Errors
/// Tokenising or decoding fails.
pub fn run_probes<M: crate::models::CausalLm>(
    model: &M,
    tokenizer: &tokenizers::Tokenizer,
    device: &burn::tensor::Device,
) -> Result<crate::auto::Output, String> {
    let mut correct = Vec::with_capacity(PROBES.len());
    for p in PROBES {
        let enc = tokenizer.encode(probe_prompt(p), false).map_err(|e| e.to_string())?;
        let ids = pollster::block_on(model.greedy_generate(enc.get_ids(), 8, device))?;
        let text = tokenizer.decode(&ids, true).map_err(|e| e.to_string())?;
        correct.push(probe_correct(p, &text));
    }
    Ok(crate::auto::Output::Task { correct })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wer_normalises_and_counts_edits() {
        assert!(wer("Hello, World!", "hello world").abs() < 1e-12);
        assert!((wer("the cat sat", "the cat sat down") - 1.0 / 3.0).abs() < 1e-12);
        assert!((wer("the cat sat", "a cat") - 2.0 / 3.0).abs() < 1e-12);
        assert!((wer("don't stop", "dont stop")).abs() < 1e-12);
        assert!((wer("a b c d", "") - 1.0).abs() < 1e-12);
        assert!(wer("", "").abs() < 1e-12);
    }

    #[test]
    fn probes_match_first_words() {
        let p = Probe { prompt: "", answer: "Paris" };
        assert!(probe_correct(&p, " Paris.\nQ: next"));
        assert!(probe_correct(&p, "paris is the capital"));
        assert!(!probe_correct(&p, " Lyon"));
        assert!(!probe_correct(&p, ""));
        assert_eq!(PROBES.len(), 20);
    }
}

//! **Onboarding**: any model into the standard blocks, one execution path.
//!
//! 1. [`ir`] — the block IR: a [`Graph`] of [`Node`]s over the canonical
//!    `nn` blocks (linear, GQA attention incl. bidirectional / output-gate,
//!    Gated `DeltaNet`, `SwiGLU`, `MoE`/expert pool, short conv, norms,
//!    embedding, head, elementwise), each with its [`Origin`] (exact /
//!    distilled / partitioned + score). `Conv1d`/`ConvT1d` and `Lstm` are
//!    recorded but not yet runnable.
//! 2. [`ingest`] — graphs from the existing per-family loaders (no second
//!    weight parse).
//! 3. [`run`] — the one runner over a graph, with per-node state (KV,
//!    `DeltaNet`, conv); a [`Graph`] is a [`crate::models::CausalLm`]
//!    (speculative rollback included).
//! 4. [`moe`] — dense → `MoE` for any graph's FFNs, judged by
//!    [`crate::auto`].

pub mod ingest;
pub mod ir;
pub mod moe;
pub mod pool;
pub mod static_step;
pub mod run;

pub use ir::{AttnKind, Block, Graph, Head, Modality, Node, Origin, Slot, StateKind};
pub use run::{GraphCache, NodeState};

use std::path::Path;

use burn::tensor::Device;

/// A GGUF onboarded: its graph, plus the tokenizer the file carries.
pub struct Onboarded {
    pub graph: Graph,
    pub tokenizer: Option<tokenizers::Tokenizer>,
    /// The dense→MoE decision (None when not run).
    pub moe: Option<moe::Decision>,
}

/// Options of [`onboard_gguf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Offer the dense→MoE split to [`crate::auto`].
    pub dense_moe: bool,
    /// Re-quantize the linear weights at load (Q4 = the packed GEMV/GEMM
    /// path); `Off` keeps the loader's f32.
    pub quant: crate::quant::QuantPolicy,
}

impl Default for Options {
    fn default() -> Self {
        Self { dense_moe: true, quant: crate::quant::QuantPolicy::Q4 }
    }
}

/// Load a GGUF through its family loader, ingest it, and (per `opts`) run
/// the dense→MoE pass. Families onboarded so far: qwen2, qwen3.
///
/// # Errors
/// An unsupported architecture, a load failure, or a failing tune sample.
pub fn onboard_gguf(path: &Path, device: &Device, opts: Options) -> Result<Onboarded, String> {
    let f = crate::gguf::GgufFile::open(path).map_err(|e| e.to_string())?;
    let tokenizer = crate::tokenizer::tokenizer_from_gguf(&f).ok();
    let mut graph = match f.architecture() {
        Some("qwen2") => {
            let mut m = crate::models::qwen2::load_from_gguf(path, device).map_err(|e| e.to_string())?;
            m.quantize_linears(opts.quant);
            ingest::qwen2(&m)
        }
        Some("qwen3") => {
            let mut m = crate::models::qwen3::load_from_gguf(path, device).map_err(|e| e.to_string())?;
            m.quantize_linears(opts.quant);
            ingest::qwen3(&m)
        }
        other => return Err(format!("onboard: architecture {other:?} not onboarded yet")),
    };
    drop(f);
    let mut decision = None;
    if opts.dense_moe
        && let Some(tok) = &tokenizer
    {
        let prompt = tok
            .encode(crate::auto::LM_SAMPLE_TEXT, false)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec();
        decision = Some(moe::tune(&mut graph, &crate::auto::file_id(path), prompt, device)?);
    }
    Ok(Onboarded { graph, tokenizer, moe: decision })
}

#[cfg(test)]
mod tests;

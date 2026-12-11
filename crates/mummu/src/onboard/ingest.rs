//! Ingest: build a [`Graph`] from what the existing per-family loaders
//! produce. Weights are never re-parsed — the loader's `nn` modules are
//! handed to the nodes (a module clone shares its tensors; nothing is
//! copied).

use std::sync::Arc;

use burn::nn::{Embedding, Linear, RmsNorm};

use super::ir::{AttnKind, Block, Graph, Head, Modality, Origin, Rope, StateKind};
use crate::models::qwen2::LoadedQwen2;
use crate::models::minilm::LoadedMiniLm;
use crate::models::qwen3::{LoadedQwen3, Qwen3, Qwen3Config};
use crate::nn::{ExpertPool, MoeFfn, GatedDeltaNet, GatedDeltaNetConfig, GqaAttention, HeadShape, ShortConv, SwiGluMlp};

/// The residual stream.
const X: usize = 0;
/// The branch being computed.
const H: usize = 1;

/// The token mixer of a pre-norm layer.
enum Mixer {
    Attn(GqaAttention),
    /// LFM2's double-gated short conv, kernel length.
    Conv(ShortConv, usize),
    /// Gated `DeltaNet` linear attention (Qwen3.5).
    Delta(GatedDeltaNet, GatedDeltaNetConfig),
}

/// One pre-norm decoder layer: `x += mixer(norm(x)); x += ffn(norm(x))`.
struct PreNormLayer {
    attn_norm: RmsNorm,
    attn: Mixer,
    ffn_norm: RmsNorm,
    ffn: Ffn,
}

/// The FFN of a pre-norm layer.
enum Ffn {
    /// Dense `SwiGLU` — converted to experts on ingest.
    Dense(SwiGluMlp),
    /// A checkpoint's own `MoE` (router + experts), its expert compute in
    /// the model's [`crate::nn::ExpertPool`] row when it has one.
    Moe { ffn: MoeFfn, top_k: usize, norm_topk_prob: bool, pool: Option<(Arc<ExpertPool>, usize)> },
}

/// A pre-norm GQA + `SwiGLU` decoder (the Qwen2/Qwen3/Llama family).
struct PreNormDecoder {
    embed: Embedding,
    layers: Vec<PreNormLayer>,
    norm: RmsNorm,
    /// `None`: an encoder (no head at all); `Some(None)`: tied.
    head: Option<Option<Linear>>,
    shape: HeadShape,
    theta: f32,
    /// Rotated dims per head (`head_dim` unless partial RoPE).
    rope_dim: usize,
    hidden: usize,
    vocab: usize,
    eos: Vec<u32>,
    max_positions: Option<usize>,
}

impl PreNormDecoder {
    fn into_graph(self) -> Graph {
        let modality = if self.head.is_some() { Modality::CausalLm } else { Modality::Encoder };
        let mut g = Graph::new(modality, self.hidden, self.vocab, self.eos);
        g.max_positions = self.max_positions;
        g.push(Block::Embed(self.embed), &[], X, Origin::Exact);
        let rope = Rope { dim: if self.rope_dim == 0 { self.shape.head_dim } else { self.rope_dim }, theta: self.theta };
        let mlps: Vec<SwiGluMlp> = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                Ffn::Dense(m) => Some(m.clone()),
                Ffn::Moe { .. } => None,
            })
            .collect();
        let mut parts = super::moe::convert(&mlps).into_iter();
        for l in self.layers {
            g.push(Block::RmsNorm(l.attn_norm), &[X], H, Origin::Exact);
            let mixer = match l.attn {
                Mixer::Attn(attn) => Block::Attn {
                    attn,
                    kind: AttnKind::Causal,
                    shape: self.shape,
                    rope: Some(rope),
                    output_gate: false,
                    state: g.new_state(StateKind::Kv),
                },
                Mixer::Conv(conv, kernel) => Block::ShortConv { conv, kernel, state: g.new_state(StateKind::Conv) },
                Mixer::Delta(net, cfg) => Block::Delta { net, cfg, state: g.new_state(StateKind::Delta) },
            };
            g.push(mixer, &[H], H, Origin::Exact);
            g.push(Block::Add, &[X, H], X, Origin::Exact);
            g.push(Block::RmsNorm(l.ffn_norm), &[X], H, Origin::Exact);
            match l.ffn {
                Ffn::Dense(_) => {
                    let part = parts.next().expect("one part per dense FFN");
                    g.push(Block::Ffn(part), &[H], H, Origin::Partitioned { score: 1.0 });
                }
                Ffn::Moe { ffn, top_k, norm_topk_prob, pool } => {
                    g.push(Block::Moe { ffn, top_k, norm_topk_prob, pool }, &[H], H, Origin::Exact);
                }
            }
            g.push(Block::Add, &[X, H], X, Origin::Exact);
        }
        g.push(Block::RmsNorm(self.norm), &[X], X, Origin::Exact);
        if let Some(head) = self.head {
            g.push(Block::Head(head.map_or(Head::Tied, Head::Linear)), &[X], X, Origin::Exact);
        }
        g.finalize().expect("the pre-norm decoder graph is well-formed");
        g
    }
}

/// A Qwen2 / Qwen2.5 checkpoint as a graph (shares `m`'s weights).
#[must_use]
pub fn qwen2(m: &LoadedQwen2) -> Graph {
    let c = &m.config;
    PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .map(|l| PreNormLayer {
                attn_norm: l.input_layernorm.clone(),
                attn: Mixer::Attn(l.self_attn.clone()),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: Ffn::Dense(l.mlp.clone()),
            })
            .collect(),
        norm: m.model.norm.clone(),
        head: Some(m.model.lm_head.clone()),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: c.max_position_embeddings,
    }
    .into_graph()
}

/// A Qwen3 checkpoint as a causal-LM graph (shares `m`'s weights). The
/// per-head q/k norms live inside [`GqaAttention`].
#[must_use]
pub fn qwen3(m: &LoadedQwen3) -> Graph {
    qwen3_stack(&m.model, &m.config, true)
}

/// A Qwen3 stack as a graph: with its head (`lm`) or as an encoder that
/// ends at the final norm (embedders).
#[must_use]
pub fn qwen3_stack(model: &Qwen3, c: &Qwen3Config, lm: bool) -> Graph {
    PreNormDecoder {
        embed: model.embed_tokens.clone(),
        layers: model
            .layers
            .iter()
            .map(|l| PreNormLayer {
                attn_norm: l.input_layernorm.clone(),
                attn: Mixer::Attn(l.self_attn.clone()),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: Ffn::Dense(l.mlp.clone()),
            })
            .collect(),
        norm: model.norm.clone(),
        head: lm.then(|| model.lm_head.clone()),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: c.max_position_embeddings,
    }
    .into_graph()
}

/// A BERT / `MiniLM` encoder as a graph: post-LN, bidirectional attention,
/// `GELU` FFN, no head (shares `m`'s weights).
#[must_use]
pub fn minilm(m: &LoadedMiniLm) -> Graph {
    let c = &m.config;
    let e = &m.model.embeddings;
    let mut g = Graph::new(Modality::Encoder, c.hidden_size, c.vocab_size, Vec::new());
    g.max_positions = Some(c.max_position_embeddings);
    g.push(Block::Embed(e.word_embeddings.clone()), &[], X, Origin::Exact);
    g.push(
        Block::PosEmbed { pos: e.position_embeddings.clone(), types: Some(e.token_type_embeddings.clone()) },
        &[X],
        X,
        Origin::Exact,
    );
    g.push(Block::LayerNorm(e.layer_norm.clone()), &[X], X, Origin::Exact);
    let nh = c.num_attention_heads;
    let shape = HeadShape { num_heads: nh, num_kv_heads: nh, head_dim: c.hidden_size / nh };
    for l in &m.model.layers {
        g.push(
            Block::Attn {
                attn: l.attention.clone(),
                kind: AttnKind::Bidirectional,
                shape,
                rope: None,
                output_gate: false,
                state: usize::MAX,
            },
            &[X],
            H,
            Origin::Exact,
        );
        g.push(Block::Add, &[H, X], X, Origin::Exact);
        g.push(Block::LayerNorm(l.attn_layer_norm.clone()), &[X], X, Origin::Exact);
        g.push(Block::Linear(l.intermediate.clone()), &[X], H, Origin::Exact);
        g.push(Block::Gelu, &[H], H, Origin::Exact);
        g.push(Block::Linear(l.output.clone()), &[H], H, Origin::Exact);
        g.push(Block::Add, &[H, X], X, Origin::Exact);
        g.push(Block::LayerNorm(l.output_layer_norm.clone()), &[X], X, Origin::Exact);
    }
    g.finalize().expect("the BERT graph is well-formed");
    g
}

/// An LFM2 hybrid (attention + double-gated short conv layers, tied head)
/// as a graph (shares `m`'s weights).
#[must_use]
pub fn lfm2(m: &crate::models::lfm2::LoadedLfm2) -> Graph {
    let c = &m.config;
    PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .map(|l| PreNormLayer {
                attn_norm: l.operator_norm.clone(),
                attn: match (&l.conv, &l.self_attn) {
                    (Some(conv), None) => Mixer::Conv(conv.clone(), c.conv_l_cache),
                    (None, Some(attn)) => Mixer::Attn(attn.clone()),
                    _ => unreachable!("an LFM2 layer has exactly one mixer"),
                },
                ffn_norm: l.ffn_norm.clone(),
                ffn: Ffn::Dense(l.feed_forward.clone()),
            })
            .collect(),
        norm: m.model.embedding_norm.clone(),
        head: Some(None),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim(),
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: c.max_position_embeddings,
    }
    .into_graph()
}

/// A Qwen3.5 hybrid (gated attention with partial `RoPE` + Gated `DeltaNet`
/// layers) as a graph. The plain checkpoint only: no Hadamard folds, no
/// remote FFN pool (those stay on the model's private path for now).
#[must_use]
pub fn qwen35(m: &crate::models::qwen35::LoadedQwen35) -> Graph {
    let c = &m.config;
    PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .map(|l| PreNormLayer {
                attn_norm: l.input_norm.clone(),
                attn: match (&l.self_attn, &l.linear_attn) {
                    (Some(a), None) => Mixer::Attn(a.clone()),
                    (None, Some(d)) => Mixer::Delta(d.clone(), c.gdn()),
                    _ => unreachable!("a qwen35 layer has exactly one mixer"),
                },
                ffn_norm: l.post_attn_norm.clone(),
                ffn: Ffn::Dense(l.mlp.clone()),
            })
            .collect(),
        norm: m.model.norm.clone(),
        head: Some(m.model.lm_head.clone()),
        shape: c.head_shape(),
        theta: c.rope_theta,
        rope_dim: c.rope_dim,
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: None,
    }
    .into_graph()
}

/// An `OLMoE` checkpoint (GQA with q/k norm + a softmax top-k `MoE`) as a
/// graph. Its experts stay where the loader put them — in the model's
/// [`ExpertPool`] when it has one.
#[must_use]
pub fn olmoe(m: &crate::models::olmoe::LoadedOlmoe) -> Graph {
    let c = &m.config;
    PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .enumerate()
            .map(|(li, l)| PreNormLayer {
                attn_norm: l.input_layernorm.clone(),
                attn: Mixer::Attn(l.self_attn.clone()),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: Ffn::Moe {
                    ffn: l.mlp.clone(),
                    top_k: c.num_experts_per_tok,
                    norm_topk_prob: c.norm_topk_prob,
                    pool: m.pool.as_ref().map(|p| (Arc::clone(p), li)),
                },
            })
            .collect(),
        norm: m.model.norm.clone(),
        head: Some(m.model.lm_head.clone()),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim(),
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: None,
    }
    .into_graph()
}

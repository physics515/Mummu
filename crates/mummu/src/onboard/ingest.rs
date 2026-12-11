//! Ingest: build a [`Graph`] from what the existing per-family loaders
//! produce. Weights are never re-parsed — the loader's `nn` modules are
//! handed to the nodes (a module clone shares its tensors; nothing is
//! copied).

use burn::nn::{Embedding, Linear, RmsNorm};

use super::ir::{AttnKind, Block, Graph, Head, Modality, Origin, Rope, StateKind};
use crate::models::qwen2::LoadedQwen2;
use crate::models::minilm::LoadedMiniLm;
use crate::models::qwen3::{LoadedQwen3, Qwen3, Qwen3Config};
use crate::nn::{GqaAttention, HeadShape, SwiGluMlp};

/// The residual stream.
const X: usize = 0;
/// The branch being computed.
const H: usize = 1;

/// One pre-norm decoder layer: `x += attn(norm(x)); x += ffn(norm(x))`.
struct PreNormLayer {
    attn_norm: RmsNorm,
    attn: GqaAttention,
    ffn_norm: RmsNorm,
    ffn: SwiGluMlp,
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
        let rope = Rope { dim: self.shape.head_dim, theta: self.theta };
        for l in self.layers {
            let state = g.new_state(StateKind::Kv);
            g.push(Block::RmsNorm(l.attn_norm), &[X], H, Origin::Exact);
            g.push(
                Block::Attn {
                    attn: l.attn,
                    kind: AttnKind::Causal,
                    shape: self.shape,
                    rope: Some(rope),
                    output_gate: false,
                    state,
                },
                &[H],
                H,
                Origin::Exact,
            );
            g.push(Block::Add, &[X, H], X, Origin::Exact);
            g.push(Block::RmsNorm(l.ffn_norm), &[X], H, Origin::Exact);
            g.push(Block::Ffn { dense: Some(l.ffn), part: None }, &[H], H, Origin::Exact);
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
                attn: l.self_attn.clone(),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: l.mlp.clone(),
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
                attn: l.self_attn.clone(),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: l.mlp.clone(),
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

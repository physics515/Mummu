//! Ingest: build a [`Graph`] from what the existing per-family loaders
//! produce. Weights are never re-parsed — the loader's `nn` modules are
//! handed to the nodes (a module clone shares its tensors; nothing is
//! copied).

use burn::nn::{Embedding, Linear, RmsNorm};

use super::ir::{AttnKind, Block, Graph, Head, Modality, Origin, Rope, StateKind};
use crate::models::qwen2::LoadedQwen2;
use crate::models::qwen3::LoadedQwen3;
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
    head: Option<Linear>,
    shape: HeadShape,
    theta: f32,
    hidden: usize,
    vocab: usize,
    eos: Vec<u32>,
}

impl PreNormDecoder {
    fn into_graph(self) -> Graph {
        let mut g = Graph::new(Modality::CausalLm, self.hidden, self.vocab, self.eos);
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
        let head = self.head.map_or(Head::Tied, Head::Linear);
        g.push(Block::Head(head), &[X], X, Origin::Exact);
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
        head: m.model.lm_head.clone(),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        },
        theta: c.rope_theta,
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
    }
    .into_graph()
}

/// A Qwen3 checkpoint as a graph (shares `m`'s weights). The per-head q/k
/// norms live inside [`GqaAttention`].
#[must_use]
pub fn qwen3(m: &LoadedQwen3) -> Graph {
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
        head: m.model.lm_head.clone(),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        },
        theta: c.rope_theta,
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
    }
    .into_graph()
}

//! Graph-runner parity with the hand-written forwards, state rollback, and
//! the dense→MoE split's exactness.

use burn::tensor::Tensor;

use super::ir::{Block, Graph, Origin, StateKind};
use crate::models::CausalLm;

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Prefill, then three decode steps, through both models: per-step logits
/// cosine >= 0.999 (and close in absolute terms), then 24 greedy tokens equal.
fn parity<A: CausalLm, B: CausalLm>(old: &A, new: &B) {
    let device = crate::backend::cpu_device();
    let prompt = [3u32, 14, 15, 9, 26, 5];
    let (mut ca, mut cb) = (old.new_cache(), new.new_cache());
    let mut steps = vec![(prompt.to_vec(), 0usize)];
    steps.extend([(vec![42], 6), (vec![7], 7), (vec![1], 8)]);
    for (ids, past) in steps {
        let a = host(old.forward(&ids, past, &mut ca, &device));
        let b = host(new.forward(&ids, past, &mut cb, &device));
        let c = cosine(&a, &b);
        let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(c >= 0.999, "logit cosine {c} at past {past}");
        assert!(max < 1e-4, "max |Δlogit| {max} at past {past}");
    }
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let ga = rt.block_on(old.greedy_generate(&prompt, 24, &device)).unwrap();
    let gb = rt.block_on(new.greedy_generate(&prompt, 24, &device)).unwrap();
    assert_eq!(ga, gb, "greedy sequences differ");
}

/// The deleted hand-written qwen2/qwen3 forward, kept as the parity
/// reference: embed, N x {norm, attn, +, norm, `SwiGLU`, +}, norm, head.
struct Reference<'a> {
    embed: &'a burn::nn::Embedding,
    layers: Vec<(&'a burn::nn::RmsNorm, &'a crate::nn::GqaAttention, &'a burn::nn::RmsNorm, &'a crate::nn::SwiGluMlp)>,
    norm: &'a burn::nn::RmsNorm,
    head: Option<&'a burn::nn::Linear>,
    shape: crate::nn::HeadShape,
    theta: f32,
    hidden: usize,
}

macro_rules! reference {
    ($m:expr) => {{
        let m = $m;
        Reference {
            embed: &m.model.embed_tokens,
            layers: m
                .model
                .layers
                .iter()
                .map(|l| (&l.input_layernorm, &l.self_attn, &l.post_attention_layernorm, &l.mlp))
                .collect(),
            norm: &m.model.norm,
            head: m.model.lm_head.as_ref(),
            shape: crate::nn::HeadShape {
                num_heads: m.config.num_attention_heads,
                num_kv_heads: m.config.num_key_value_heads,
                head_dim: m.config.head_dim,
            },
            theta: m.config.rope_theta,
            hidden: m.config.hidden_size,
        }
    }};
}

impl CausalLm for Reference<'_> {
    type Cache = Vec<crate::nn::LayerKv>;
    fn new_cache(&self) -> Self::Cache {
        vec![None; self.layers.len()]
    }
    fn is_eos(&self, _id: u32) -> bool {
        false
    }
    fn forward(&self, ids: &[u32], past: usize, cache: &mut Self::Cache, device: &burn::tensor::Device) -> Tensor<2> {
        use burn::tensor::{Int, TensorData};
        let t = ids.len();
        let ids32: Vec<i32> = ids.iter().map(|&i| i32::try_from(i).unwrap()).collect();
        let input = Tensor::<1, Int>::from_data(TensorData::new(ids32, [t]), (device, crate::backend::int_dtype(device)))
            .reshape([1, t]);
        let mut x = self.embed.forward(input);
        let (cos, sin) = crate::nn::rope_tables(t, past, self.shape.head_dim, self.theta, device);
        let mask = (t > 1).then(|| crate::nn::causal_mask(t, past, device));
        for ((n1, attn, n2, mlp), kv) in self.layers.iter().zip(cache.iter_mut()) {
            let h = attn.forward(n1.forward(x.clone()), self.shape, &cos, &sin, mask.as_ref(), kv);
            x = x.add(h);
            let h2 = n2.forward(x.clone());
            x = x.add(mlp.forward(h2));
        }
        let last = crate::models::logit_rows(self.norm.forward(x), self.hidden);
        match self.head {
            Some(h) => crate::nn::linear2(h, last),
            None => last.matmul(self.embed.weight.val().swap_dims(0, 1)),
        }
    }
}

#[test]
fn qwen2_graph_matches_the_hand_written_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen2::toy_for_tests(32, &device);
    let g = super::ingest::qwen2(&m);
    assert_eq!(g.state, vec![StateKind::Kv; 2]);
    parity(&reference!(&m), &g);
    // The migrated model runs the same graph.
    parity(&reference!(&m), &m);
}

#[test]
fn qwen3_graph_matches_the_hand_written_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen3::toy_for_tests(&device);
    let g = super::ingest::qwen3(&m);
    parity(&reference!(&m), &g);
    parity(&reference!(&m), &m);
}

#[test]
fn graph_speculative_decode_rolls_back_exactly() {
    let device = crate::backend::cpu_device();
    let g = super::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &device));
    crate::decode::spec_check::rollback_exact(&g);
    let (drafted, _) = crate::decode::spec_check::greedy_identical(&g, 40);
    assert!(drafted > 0, "prompt lookup must have drafted");
}

#[test]
fn finalize_moves_last_reads_and_clones_the_rest() {
    let device = crate::backend::cpu_device();
    let g = super::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &device));
    // Node 1 is the first norm: it reads the residual, which the Add reads
    // again, so it must clone; node 2 (attention) reads its own branch last.
    assert!(matches!(g.nodes[1].block, Block::RmsNorm(_)));
    assert_eq!(g.nodes[1].take, vec![false]);
    assert_eq!(g.nodes[2].take, vec![true]);
    assert_eq!(g.nodes[3].take, vec![true, true]);
}

#[test]
fn finalize_rejects_a_read_before_write() {
    let mut g = Graph::new(super::Modality::CausalLm, 4, 4, Vec::new());
    g.push(Block::Add, &[0, 1], 0, Origin::Exact);
    assert!(g.finalize().unwrap_err().contains("before any write"));
}

#[test]
fn dense_moe_split_is_exact_with_every_cluster_and_settles() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen2::toy_for_tests(128, &device);
    let mut g = super::ingest::qwen2(&m);
    let pool = super::moe::partition(&mut g, "", 4, &device).expect("dense FFNs split");
    assert_eq!(pool.num_layers(), 2);
    assert_eq!(pool.experts_per_layer(), 4);
    let (_, set) = super::moe::knob(&g, std::sync::Arc::clone(&pool));
    set(1); // every cluster: exact
    parity(&reference!(&m), &g);
    // A lossy keep-fraction still runs and changes something.
    set(super::moe::knob(&g, pool).0.settings - 1);
    let mut c = g.new_cache();
    let _ = g.forward(&[3, 4, 5], 0, &mut c, &device);
    set(1);
    super::moe::settle(&mut g, 1, 1.0);
    for n in &g.nodes {
        if let Block::Ffn { dense, part } = &n.block {
            assert!(dense.is_none() && part.is_some());
            assert!(matches!(n.origin, Origin::Partitioned { .. }));
        }
    }
    parity(&reference!(&m), &g);
    // Settling on dense drops the clusters instead.
    let mut g = super::ingest::qwen2(&m);
    super::moe::partition(&mut g, "", 4, &device).unwrap();
    super::moe::settle(&mut g, 0, 1.0);
    assert!(g.nodes.iter().all(|n| !matches!(&n.block, Block::Ffn { part: Some(_), .. })));
}

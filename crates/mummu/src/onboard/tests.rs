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

#[test]
fn qwen2_graph_matches_the_hand_written_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen2::toy_for_tests(32, &device);
    let g = super::ingest::qwen2(&m);
    assert_eq!(g.state, vec![StateKind::Kv; 2]);
    parity(&m, &g);
}

#[test]
fn qwen3_graph_matches_the_hand_written_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen3::toy_for_tests(&device);
    let g = super::ingest::qwen3(&m);
    parity(&m, &g);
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
    parity(&m, &g);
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
    parity(&m, &g);
    // Settling on dense drops the clusters instead.
    let mut g = super::ingest::qwen2(&m);
    super::moe::partition(&mut g, "", 4, &device).unwrap();
    super::moe::settle(&mut g, 0, 1.0);
    assert!(g.nodes.iter().all(|n| !matches!(&n.block, Block::Ffn { part: Some(_), .. })));
}

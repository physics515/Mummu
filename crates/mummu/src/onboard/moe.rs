//! Dense → `MoE` at load, for any graph: every dense `SwiGLU` FFN node's
//! neurons are clustered ([`crate::partition::cluster_neurons`], the same
//! training-free `MoEfication` k-means the pack importer uses) and each
//! cluster becomes one executor in a shared [`ExpertPool`] — so the pool's
//! coverage router, `lookahead_dense` prefetch and hot placement apply to
//! dense models exactly as to native experts.
//!
//! Running every cluster is exact (a `SwiGLU` is a sum over its neurons);
//! the router's keep-fraction below 1 skips low-energy clusters per row
//! (lossy). Whether either is worth it is measured, not assumed:
//! [`tune`] offers the split to [`crate::auto::tune_knobs`] as one knob
//! (setting 0 = the dense block), which keeps it only when the sample runs
//! faster with an acceptable output. The loser's weights are dropped.
//!
//! Cached through [`crate::persist`]: the neuron permutation per weights id
//! (k-means is the expensive part), and the knob's choice per weights ×
//! machine (by `tune_knobs`). A cached "dense" choice skips the split.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use burn::module::Param;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::ir::{Block, Graph, Origin, PartFfn};
use crate::auto::{FFN_KEEP_STEPS, Knob, LmKnobs, LmSample};
use crate::nn::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights};

/// Bump when the clustering or the cache format changes.
const PASS_VERSION: u32 = 1;
/// The knob's name (part of [`crate::auto::tune_knobs`]' cache key).
pub const KNOB_NAME: &str = "onboard-dense-moe";

/// Cluster block: clusters stay whole multiples of the pack's quant block,
/// so a split model can later be stored per-cluster quantized.
const CLUSTER_BLOCK: usize = 32;

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("FFN weight reads back as f32")
}

/// The persisted neuron order of FFN `layer`, or a fresh clustering.
fn permutation(id: &str, layer: usize, gate: &[f32], up: &[f32], hidden: usize, inter: usize, clusters: usize) -> Vec<usize> {
    let key = format!("onboard-perm-v{PASS_VERSION}-{id}-c{clusters}-l{layer}");
    if let Some(p) = crate::persist::read(&key)
        .and_then(|s| serde_json::from_str::<Vec<usize>>(&s).ok())
        .filter(|p| p.len() == inter)
    {
        return p;
    }
    let (perm, _) = crate::partition::cluster_neurons(gate, up, hidden, inter, clusters, layer as u64);
    if !id.is_empty()
        && let Ok(s) = serde_json::to_string(&perm)
    {
        crate::persist::write(&key, &s);
    }
    perm
}

/// Split every dense FFN node of `g` into clusters (kept beside the dense
/// block until [`settle`]); returns the shared pool, or `None` when the
/// graph has no dense FFN. `id` keys the permutation cache (empty: no
/// caching). Nodes start on the dense path (`g.moe_on` is left as is).
///
/// # Panics
/// A weight fails to read back.
pub fn partition(g: &mut Graph, id: &str, want_clusters: usize, device: &Device) -> Option<Arc<ExpertPool>> {
    let ffns = g.ffn_nodes();
    let mut slots: Vec<Vec<Arc<dyn ExpertExec>>> = Vec::with_capacity(ffns.len());
    for (layer, &ni) in ffns.iter().enumerate() {
        let Block::Ffn { dense: Some(m), .. } = &g.nodes[ni].block else {
            return None;
        };
        // A packed (quantized) FFN is clustered in f32 and each cluster
        // re-packed at Q4 — the same packed GEMV/GEMM path the dense block
        // runs on, so the two are compared like for like.
        let packed = matches!(m.gate_proj.weight.val().dtype(), burn::tensor::DType::QFloat(_));
        let float = |w: Tensor<2>| if packed { w.dequantize() } else { w };
        let gate_w = float(m.gate_proj.weight.val()); // [hidden, inter]
        let up_w = float(m.up_proj.weight.val());
        let down_w = float(m.down_proj.weight.val()); // [inter, hidden]
        let [hidden, inter] = gate_w.dims();
        let clusters = crate::partition::cluster_count(inter, want_clusters, CLUSTER_BLOCK);
        let perm = permutation(id, layer, &host(gate_w.clone()), &host(up_w.clone()), hidden, inter, clusters);
        let span = inter / clusters;
        let row: Vec<Arc<dyn ExpertExec>> = perm
            .chunks(span)
            .map(|cols| {
                let idx: Vec<i32> = cols.iter().map(|&j| i32::try_from(j).expect("neuron index fits i32")).collect();
                let idx = Tensor::<1, Int>::from_data(
                    TensorData::new(idx, [cols.len()]),
                    (device, crate::backend::int_dtype(device)),
                );
                let pack = |w: Tensor<2>| {
                    let q = crate::quant::QuantPolicy::Q4;
                    Param::from_tensor(if packed && q.eligible(&w.dims()) { crate::quant::quantize_weight(q, w) } else { w })
                };
                let weights = ExpertWeights {
                    gate: pack(gate_w.clone().select(1, idx.clone())),
                    up: pack(up_w.clone().select(1, idx.clone())),
                    down: pack(down_w.clone().select(0, idx)),
                };
                let bytes = (3 * hidden * cols.len() * if packed { 1 } else { 4 }) as u64;
                Arc::new(DeviceExpert {
                    weights,
                    device: device.clone(),
                    tier: crate::tier::Tier {
                        device: 0,
                        precision: if packed { crate::pack::Precision::Q4 } else { crate::pack::Precision::F32 },
                    },
                    bytes,
                    native_ok: std::sync::atomic::AtomicBool::new(true),
                }) as Arc<dyn ExpertExec>
            })
            .collect();
        slots.push(row);
    }
    if slots.is_empty() {
        return None;
    }
    let pool = Arc::new(ExpertPool::new(slots));
    for (layer, &ni) in ffns.iter().enumerate() {
        if let Block::Ffn { part, .. } = &mut g.nodes[ni].block {
            *part = Some(PartFfn { pool: Arc::clone(&pool), layer });
        }
    }
    Some(pool)
}

/// The dense→MoE knob over `g`'s switch and `pool`: setting 0 runs the
/// dense blocks; setting `s ≥ 1` runs the clusters at router keep-fraction
/// [`FFN_KEEP_STEPS`]`[s - 1]` (1 = every cluster, exact).
#[must_use]
pub fn knob(g: &Graph, pool: Arc<ExpertPool>) -> (Knob, Box<dyn Fn(usize)>) {
    let on = Arc::clone(&g.moe_on);
    (
        Knob { name: KNOB_NAME.into(), settings: 1 + FFN_KEEP_STEPS.len() },
        Box::new(move |s| {
            on.store(s > 0, Ordering::Relaxed);
            pool.set_keep_fraction(FFN_KEEP_STEPS[s.saturating_sub(1).min(FFN_KEEP_STEPS.len() - 1)]);
        }),
    )
}

/// Keep what `setting` chose and drop the other copy of the FFN weights:
/// setting 0 drops the clusters; any other drops the dense blocks and
/// marks the nodes [`Origin::Partitioned`] with `score`.
pub fn settle(g: &mut Graph, setting: usize, score: f32) {
    g.moe_on.store(setting > 0, Ordering::Relaxed);
    for n in &mut g.nodes {
        if let Block::Ffn { dense, part } = &mut n.block {
            if part.is_none() {
                continue;
            }
            if setting == 0 {
                *part = None;
            } else {
                *dense = None;
                n.origin = Origin::Partitioned { score };
            }
        }
    }
}

/// What [`tune`] decided.
#[derive(Debug, Clone)]
pub struct Decision {
    /// The knob's setting (0 = dense kept).
    pub setting: usize,
    /// Router keep-fraction when split.
    pub keep: Option<f32>,
    /// Whether the choice came from the persist cache.
    pub cached: bool,
    /// Wall time of the partition + search.
    pub secs: f64,
}

/// Dense→MoE for any graph: partition, let [`crate::auto`] judge the split
/// against the dense blocks on an LM sample (`prompt`), keep the winner.
/// `id` is the weights id (see [`crate::auto::file_id`]).
///
/// # Errors
/// The sample fails.
pub fn tune(g: &mut Graph, id: &str, prompt: Vec<u32>, device: &Device) -> Result<Decision, String> {
    let started = std::time::Instant::now();
    let key = format!("knob-onboard-v{PASS_VERSION}-{id}-{}-{KNOB_NAME}", crate::persist::cpu_fingerprint());
    // A cached "dense" needs no clusters at all.
    if crate::persist::read(&key).is_some_and(|v| v.split_whitespace().next() == Some("0")) {
        return Ok(Decision { setting: 0, keep: None, cached: true, secs: started.elapsed().as_secs_f64() });
    }
    let Some(pool) = partition(g, id, crate::partition::DEFAULT_CLUSTERS, device) else {
        return Ok(Decision { setting: 0, keep: None, cached: false, secs: started.elapsed().as_secs_f64() });
    };
    let picks = {
        let k = knob(g, Arc::clone(&pool));
        let mut m = LmKnobs {
            model: &*g,
            id: format!("onboard-v{PASS_VERSION}-{id}"),
            sample: LmSample::new(prompt, crate::auto::LM_SAMPLE_STEPS),
            device: device.clone(),
            knobs: vec![k],
        };
        crate::auto::tune_knobs(&mut m)?
    };
    // `tune_knobs` persisted the pick under the same key read above.
    let setting = picks.first().copied().unwrap_or(0);
    settle(g, setting, 1.0);
    Ok(Decision {
        setting,
        keep: (setting > 0).then(|| FFN_KEEP_STEPS[setting - 1]),
        cached: false,
        secs: started.elapsed().as_secs_f64(),
    })
}

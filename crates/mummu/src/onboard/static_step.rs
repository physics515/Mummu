//! Static-shape decode for any graph: the runner's per-node state in fixed,
//! preallocated buffers (attention KV in one [`StaticKv`], each device-side
//! `DeltaNet` in a [`DeltaStatic`]), so a decode step can be captured once
//! per bucket and replayed ([`crate::capture`], [`crate::batch`]). The step
//! is the same node walk as the dynamic forward.
//!
//! Whether a model uses it is measured, not assumed: [`tune`] times the
//! captured step against the dynamic one on the model's own greedy decode,
//! requires identical tokens, and persists the verdict per weights ×
//! machine; [`Graph::static_on`] carries it.

use std::sync::atomic::Ordering;

use burn::tensor::{Device, Int, Tensor};

use super::ir::{AttnKind, Block, Graph, Modality, StateKind};
use super::run::{Exec, NodeState, Until};
use crate::capture::{StaticDecode, StaticState};
use crate::nn::gdn::DeltaStatic;
use crate::nn::static_kv::{StaticKv, StaticKvConfig};

/// Where one graph state lives in a [`GraphStatic`].
#[derive(Debug, Clone, Copy)]
enum Idx {
    Kv(usize),
    Delta(usize),
}

/// The fixed-shape state of a graph's decode.
pub struct GraphStatic {
    kv: Option<StaticKv>,
    delta: Vec<DeltaStatic>,
    /// Per graph state index.
    index: Vec<Idx>,
    shape: (usize, usize),
}

impl GraphStatic {
    pub(super) fn kv_layer(&mut self, state: usize) -> &mut crate::nn::LayerKv {
        let Idx::Kv(l) = self.index[state] else { unreachable!("a KV node's state is KV") };
        self.kv.as_mut().expect("a graph with attention has a KV store").layer_mut(l)
    }

    pub(super) fn delta(&mut self, state: usize) -> &mut DeltaStatic {
        let Idx::Delta(d) = self.index[state] else { unreachable!("a DeltaNet node's state is DeltaNet") };
        &mut self.delta[d]
    }
}

impl GraphStatic {
    /// The key bucket a step whose furthest slot is at `max_pos` attends.
    #[must_use]
    pub fn kv_bucket(&self, max_pos: usize) -> usize {
        self.kv.as_ref().map_or(max_pos, |kv| kv.bucket_for(max_pos))
    }
}

impl StaticState for GraphStatic {
    /// Copies of every `DeltaNet` state: a recurrence advances whenever the
    /// step runs, unlike the KV writes (assignments).
    type Mark = Vec<(Tensor<3>, Tensor<4>)>;

    fn mark(&self) -> Self::Mark {
        self.delta
            .iter()
            .map(|d| (crate::nn::static_kv::copy_of(&d.conv), crate::nn::static_kv::copy_of(&d.state)))
            .collect()
    }

    fn rewind(&mut self, mark: Self::Mark) {
        for (d, (conv, state)) in self.delta.iter_mut().zip(mark) {
            crate::nn::static_kv::overwrite(&mut d.conv, conv);
            crate::nn::static_kv::overwrite(&mut d.state, state);
        }
    }

    fn shape(&self) -> (usize, usize) {
        self.shape
    }

    fn resize(&mut self, slots: usize, max_ctx: usize) {
        let old = self.shape.0;
        if let Some(kv) = &mut self.kv {
            kv.resize(slots, max_ctx);
        }
        self.shape = (slots, max_ctx.max(self.shape.1));
        if slots == old {
            return;
        }
        let kept = slots.min(old);
        for d in &mut self.delta {
            let [_, c, taps] = d.conv.dims();
            d.conv = Tensor::<3>::zeros([slots, c, taps], (&d.conv.device(), d.conv.dtype()))
                .slice_assign([0..kept, 0..c, 0..taps], d.conv.clone().narrow(0, 0, kept));
            let [_, h, k, v] = d.state.dims();
            d.state = Tensor::<4>::zeros([slots, h, k, v], (&d.state.device(), d.state.dtype()))
                .slice_assign([0..kept, 0..h, 0..k, 0..v], d.state.clone().narrow(0, 0, kept));
        }
    }

    fn move_slot(&mut self, from: usize, to: usize) {
        if let Some(kv) = &mut self.kv {
            kv.move_slot(from, to);
        }
        for d in &mut self.delta {
            crate::nn::static_kv::move_row(&mut d.conv, from, to);
            crate::nn::static_kv::move_row(&mut d.state, from, to);
        }
    }
}

impl Graph {
    /// The shared KV store's shape: every causal attention node must agree
    /// on heads and `RoPE` (one [`StaticKv`] serves them all). `None` when
    /// they disagree; `Some(None)` when there is no attention.
    fn static_kv_shape(&self) -> Option<Option<(usize, usize, usize, f32)>> {
        let mut shape = None;
        for n in &self.nodes {
            if let Block::Attn { kind: AttnKind::Causal, shape: s, rope, .. } = &n.block {
                let r = (*rope)?;
                let this = (s.num_kv_heads, s.head_dim, r.dim, r.theta);
                match shape {
                    None => shape = Some(this),
                    Some(prev) if prev != this => return None,
                    Some(_) => {}
                }
            }
        }
        Some(shape)
    }

    fn kv_config(&self, slots: usize, max_ctx: usize) -> Option<StaticKvConfig> {
        let (kv_heads, head_dim, rope_dim, rope_theta) = self.static_kv_shape()??;
        let layers = self.state.iter().filter(|k| **k == StateKind::Kv).count();
        Some(StaticKvConfig { slots, max_ctx, layers, kv_heads, head_dim, rope_dim, rope_theta })
    }

    /// Can this graph take the static step on `device`? A causal LM whose
    /// state is attention KV and device-side `DeltaNet` only (a short conv
    /// and the fused host `DeltaNet` step have no static form yet), with
    /// uniform attention, every weight on `device`, FFN at keep-all
    /// (a lossy router reads back), and the auto verdict ([`Self::static_on`])
    /// not off.
    #[must_use]
    pub fn static_ok(&self, device: &Device) -> bool {
        let host_delta = crate::flex::gdn::enabled() && crate::backend::is_flex(device);
        self.modality == Modality::CausalLm
            && self.static_on.load(Ordering::Relaxed)
            && !crate::nn::refarith::enabled()
            && self.static_kv_shape().is_some()
            && self.state.iter().all(|k| match k {
                StateKind::Kv => true,
                StateKind::Delta => !host_delta,
                StateKind::Conv | StateKind::Ple | StateKind::Memory | StateKind::Index => false,
            })
            && self.nodes.iter().all(|n| n.device.as_ref().is_none_or(|d| d == device))
            && self.nodes.iter().all(|n| match &n.block {
                Block::Embed(e) => e.weight.val().device() == *device,
                Block::Moe { .. } | Block::Routed(_) | Block::PosSlice(_) | Block::Features => false,
                // Keep-all runs the whole layer as tensors (capturable); a
                // lossy keep-fraction routes on the host.
                Block::Ffn(p) => p.pool.keep_fraction() >= 1.0 && p.pool.has_whole(p.layer) && p.remote.is_none(),
                // Folded bases and multi-device placement: dynamic only.
                Block::Attn { had: Some(_), .. } | Block::Delta { had: Some(_), .. } | Block::Rotate { .. } => false,
                _ => true,
            })
    }

    fn delta_dims(&self) -> Vec<([usize; 2], [usize; 3])> {
        let mut out = vec![([0; 2], [0; 3]); self.state.len()];
        for n in &self.nodes {
            if let Block::Delta { cfg, state, .. } = &n.block {
                out[*state] = ([cfg.conv_dim(), cfg.conv_kernel - 1], [cfg.n_v_heads, cfg.d_state, cfg.d_state]);
            }
        }
        out
    }

    /// Bytes [`Self::new_static`] allocates.
    #[must_use]
    pub fn static_bytes(&self, slots: usize, max_ctx: usize, device: &Device) -> u64 {
        let kv = self.kv_config(slots, max_ctx).map_or(0, |c| StaticKv::bytes(c, device));
        let width = crate::nn::static_kv::dtype_width(crate::backend::float_dtype(device)) as u64;
        let delta: u64 = self
            .delta_dims()
            .iter()
            .zip(&self.state)
            .filter(|(_, k)| **k == StateKind::Delta)
            .map(|(([c, t], [h, k, v]), _)| (slots * (c * t + h * k * v)) as u64 * width)
            .sum();
        kv + delta
    }

    /// A zeroed static state for `slots` sequences of `max_ctx` positions.
    #[must_use]
    pub fn new_static(&self, slots: usize, max_ctx: usize, device: &Device) -> GraphStatic {
        let kv = self.kv_config(slots, max_ctx).map(|c| StaticKv::new(c, device));
        let dims = self.delta_dims();
        let dtype = crate::backend::float_dtype(device);
        let (mut index, mut delta, mut layer) = (Vec::new(), Vec::new(), 0);
        for (i, k) in self.state.iter().enumerate() {
            match k {
                StateKind::Kv => {
                    index.push(Idx::Kv(layer));
                    layer += 1;
                }
                StateKind::Delta => {
                    let ([c, t], [h, kk, v]) = dims[i];
                    index.push(Idx::Delta(delta.len()));
                    delta.push(DeltaStatic {
                        conv: Tensor::<3>::zeros([slots, c, t], (device, dtype)),
                        state: Tensor::<4>::zeros([slots, h, kk, v], (device, dtype)),
                    });
                }
                StateKind::Conv | StateKind::Ple | StateKind::Memory | StateKind::Index => unreachable!("static_ok refuses conv, PLE and indexer state"),
            }
        }
        GraphStatic { kv, delta, index, shape: (slots, max_ctx) }
    }

    /// One static decode step for the state's first `k` slots (see
    /// [`StaticDecode::forward_static`]): the same node walk as the
    /// dynamic forward.
    pub fn step_static(
        &self,
        tokens: &Tensor<2, Int>,
        positions: &Tensor<1, Int>,
        st: &mut GraphStatic,
        len: usize,
    ) -> Tensor<2> {
        assert_eq!(tokens.dims()[1], 1, "forward_static: one token per slot");
        let step = st.kv.as_ref().expect("a static graph has attention").step_inputs(positions, len);
        let device = tokens.device();
        let mut cx = Exec::Static { tokens, positions, step: &step, st };
        self.walk(&mut cx, &device, &Until::Logits).expect("a causal-LM graph ends in a Head")
    }

    /// Copy a prefilled dynamic state into `slot` of the static one.
    ///
    /// # Panics
    /// A KV entry that was never prefilled, or a `DeltaNet` state without
    /// device tensors.
    pub fn seed_static_states(&self, st: &mut GraphStatic, slot: usize, states: &[NodeState]) {
        for (i, s) in states.iter().enumerate() {
            match (st.index[i], s) {
                (Idx::Kv(l), NodeState::Kv(kv)) => {
                    let (k, v) = kv.as_ref().expect("seed_static: a prefilled cache");
                    st.kv.as_mut().expect("KV store").seed(l, slot, k.clone(), v.clone());
                }
                (Idx::Delta(d), NodeState::Delta(ds)) => {
                    let dst = &mut st.delta[d];
                    let conv = ds.conv.clone().expect("seed_static: a prefilled DeltaNet conv window");
                    let state = ds.state.clone().expect("seed_static: a prefilled DeltaNet memory");
                    let [_, c, t] = dst.conv.dims();
                    dst.conv = dst.conv.clone().slice_assign([slot..slot + 1, 0..c, 0..t], conv);
                    let [_, h, k, v] = dst.state.dims();
                    dst.state = dst.state.clone().slice_assign([slot..slot + 1, 0..h, 0..k, 0..v], state);
                }
                _ => unreachable!("static index matches the graph's state kinds"),
            }
        }
    }
}

impl StaticDecode for Graph {
    type State = GraphStatic;

    fn static_supported(&self, device: &Device) -> bool {
        self.static_ok(device)
    }
    fn static_bytes(&self, slots: usize, max_ctx: usize, device: &Device) -> u64 {
        Self::static_bytes(self, slots, max_ctx, device)
    }
    fn static_state(&self, slots: usize, max_ctx: usize, device: &Device) -> GraphStatic {
        self.new_static(slots, max_ctx, device)
    }
    fn trained_context(&self) -> Option<usize> {
        self.max_positions
    }
    fn forward_static(&self, tokens: &Tensor<2, Int>, positions: &Tensor<1, Int>, st: &mut GraphStatic, len: usize) -> Tensor<2> {
        self.step_static(tokens, positions, st, len)
    }
    fn seed_static(&self, st: &mut GraphStatic, slot: usize, cache: &Self::Cache) {
        self.seed_static_states(st, slot, &cache.states);
    }
}

/// What [`tune`] measured.
#[derive(Debug, Clone)]
pub struct StaticVerdict {
    pub on: bool,
    /// Tokens/s dynamic, static (captured); `None` when cached.
    pub tok_s: Option<(f64, f64)>,
    pub cached: bool,
}

/// Decide the static step for `g`: decode `steps` greedy tokens from
/// `prompt` both ways (best of two each), keep static only when its tokens
/// are identical and it is at least [`crate::auto::KNOB_SPEED_MARGIN`]
/// faster. Cached per `id` × machine.
///
/// # Errors
/// A decode fails.
pub fn tune(g: &Graph, id: &str, prompt: &[u32], steps: usize, device: &Device) -> Result<StaticVerdict, String> {
    let key = format!("onboard-static-v1-{id}-{}", crate::persist::cpu_fingerprint());
    if let Some(v) = crate::persist::read(&key) {
        let on = v.trim() == "1";
        g.static_on.store(on, Ordering::Relaxed);
        return Ok(StaticVerdict { on, tok_s: None, cached: true });
    }
    g.static_on.store(true, Ordering::Relaxed);
    if !g.static_ok(device) {
        g.static_on.store(false, Ordering::Relaxed);
        crate::persist::write(&key, "0");
        return Ok(StaticVerdict { on: false, tok_s: None, cached: false });
    }
    let run = |mode: crate::capture::StepMode| -> Result<(Vec<u32>, f64), String> {
        let mut best = (Vec::new(), f64::MAX);
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let ids = crate::capture::generate_batch_greedy(g, &[prompt], steps, device, mode)?
                .pop()
                .unwrap_or_default();
            best = (ids, best.1.min(t.elapsed().as_secs_f64()));
        }
        Ok(best)
    };
    let (dyn_ids, dyn_t) = run(crate::capture::StepMode::Dynamic)?;
    let (st_ids, st_t) = run(crate::capture::StepMode::Captured)?;
    let on = st_ids == dyn_ids && st_t < dyn_t * (1.0 - crate::auto::KNOB_SPEED_MARGIN);
    g.static_on.store(on, Ordering::Relaxed);
    crate::persist::write(&key, if on { "1" } else { "0" });
    let rate = |t: f64| dyn_ids.len() as f64 / t;
    Ok(StaticVerdict { on, tok_s: Some((rate(dyn_t), rate(st_t))), cached: false })
}

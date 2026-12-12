//! The one runner: walks a [`Graph`] in order over a slot arena, with
//! per-node decode state ([`GraphCache`]), and is the [`CausalLm`] every
//! onboarded model decodes through.

use burn::tensor::{Device, Int, Tensor, TensorData};

use super::ir::{AttnKind, Block, Graph, Head, Modality, StateKind};
use crate::models::CausalLm;
use crate::nn::{ConvState, DeltaState, LayerKv, PositionTables, causal_mask, rope_tables};
use crate::spec::SpecCache;

/// One stateful node's decode state.
pub enum NodeState {
    Kv(LayerKv),
    Delta(DeltaState),
    Conv(ConvState),
    Ple(PleState),
    /// Cross-attention memory k/v `[b, nkv, s, hd]`.
    Memory(Option<(Tensor<4>, Tensor<4>)>),
}

/// A PLE node's state: the conv history (made on first use) and the last
/// `ngram - 1` token ids the hash reads.
#[derive(Clone, Default)]
pub struct PleState {
    pub conv: Option<crate::models::qwen4exp::ple::PleConvState>,
    pub history: Vec<u32>,
}

impl NodeState {
    fn fresh(kind: StateKind) -> Self {
        match kind {
            StateKind::Kv => Self::Kv(None),
            StateKind::Delta => Self::Delta(DeltaState::empty()),
            StateKind::Conv => Self::Conv(None),
            StateKind::Ple => Self::Ple(PleState::default()),
            StateKind::Memory => Self::Memory(None),
        }
    }
}

/// Per-generation state of a [`Graph`], one entry per state index.
pub struct GraphCache {
    pub states: Vec<NodeState>,
}

impl SpecCache for GraphCache {
    fn can_truncate(&self) -> bool {
        self.states.iter().all(|s| matches!(s, NodeState::Kv(_) | NodeState::Memory(_)))
    }

    fn truncate_to(&mut self, len: usize) {
        for s in &mut self.states {
            if let NodeState::Kv(kv) = s
                && let Some((k, v)) = kv.take()
            {
                let have = k.dims()[2];
                *kv = Some(if have > len { (k.narrow(2, 0, len), v.narrow(2, 0, len)) } else { (k, v) });
            }
        }
    }

    fn snapshot(&self) -> Self {
        Self {
            states: self
                .states
                .iter()
                .map(|s| match s {
                    NodeState::Kv(kv) => NodeState::Kv(kv.clone()),
                    NodeState::Conv(c) => NodeState::Conv(c.clone()),
                    NodeState::Ple(p) => NodeState::Ple(p.clone()),
                    NodeState::Memory(m) => NodeState::Memory(m.clone()),
                    NodeState::Delta(d) => NodeState::Delta(DeltaState {
                        conv: d.conv.clone(),
                        state: d.state.clone(),
                        host_conv: d.host_conv.clone(),
                        host_state: d.host_state.clone(),
                        middle: d.middle.clone(),
                    }),
                })
                .collect(),
        }
    }
}

/// Position tables shared by every attention node with the same `RoPE`.
pub(super) struct Positions {
    tables: Vec<((usize, u32), (Tensor<4>, Tensor<4>))>,
    mask: Option<Tensor<4>>,
}

impl Positions {
    fn get(&mut self, dim: usize, theta: f32, t: usize, past: usize, device: &Device) -> &(Tensor<4>, Tensor<4>) {
        let key = (dim, theta.to_bits());
        if let Some(i) = self.tables.iter().position(|(k, _)| *k == key) {
            return &self.tables[i].1;
        }
        self.tables.push((key, rope_tables(t, past, dim, theta, device)));
        &self.tables.last().expect("just pushed").1
    }
}

/// How a walk executes: the ordinary path over a growing per-node cache,
/// or the fixed-shape static step ([`super::static_step`]).
pub(super) enum Exec<'a> {
    Dynamic {
        ids: &'a [u32],
        past: usize,
        cache: &'a mut GraphCache,
        pos: Positions,
        /// Rows already in hidden (primal) space, standing in for the
        /// embedding of `ids` (image patches spliced into a prompt).
        embeds: Option<Tensor<3>>,
    },
    Static {
        tokens: &'a Tensor<2, Int>,
        positions: &'a Tensor<1, Int>,
        step: &'a crate::nn::static_kv::StepInputs,
        st: &'a mut super::static_step::GraphStatic,
    },
}

/// What a run stops at.
pub(super) enum Until {
    /// Through the head: logits.
    Logits,
    /// Up to (not including) the head: the final hidden state.
    Hidden,
}

impl Graph {
    /// A fresh cache for one generation.
    #[must_use]
    pub fn fresh_cache(&self) -> GraphCache {
        GraphCache { states: self.state.iter().map(|k| NodeState::fresh(*k)).collect() }
    }

    fn embed_weight(&self) -> Tensor<2> {
        self.nodes
            .iter()
            .find_map(|n| match &n.block {
                Block::Embed(e) => Some(e.weight.val()),
                _ => None,
            })
            .expect("a tied head needs an Embed node")
    }

    fn run(
        &self,
        ids: &[u32],
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
    ) -> Result<Tensor<2>, Tensor<3>> {
        self.run_from(ids, None, past, cache, device, until)
    }

    fn run_from(
        &self,
        ids: &[u32],
        embeds: Option<Tensor<3>>,
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
    ) -> Result<Tensor<2>, Tensor<3>> {
        let t = ids.len();
        assert!(t >= 1, "onboard graph: need at least one token");
        assert_eq!(cache.states.len(), self.state.len(), "onboard graph: cache from another graph");
        let mut cx = Exec::Dynamic {
            ids,
            past,
            cache,
            pos: Positions {
                tables: Vec::new(),
                // A single-token step attends to every cached key: no mask.
                mask: (t > 1).then(|| causal_mask(t, past, device)),
            },
            embeds,
        };
        self.walk(&mut cx, device, until)
    }

    /// One walk over the nodes, dynamic or static (see [`Exec`]).
    pub(super) fn walk(&self, cx: &mut Exec<'_>, device: &Device, until: &Until) -> Result<Tensor<2>, Tensor<3>> {
        let mut slots: Vec<Option<Tensor<3>>> = vec![None; self.num_slots];
        let mut spliced = false;
        let mut last = 0;
        for (ni, n) in self.nodes.iter().enumerate() {
            let nd = n.device.as_ref().unwrap_or(device);
            let mut arg = |k: usize| -> Tensor<3> {
                let s = n.inputs[k];
                let t = if n.take[k] {
                    slots[s].take().expect("slot written")
                } else {
                    slots[s].clone().expect("slot written")
                };
                if t.device() == *nd { t } else { t.to_device(nd) }
            };
            let y = match &n.block {
                Block::Embed(_) if matches!(cx, Exec::Dynamic { embeds: Some(_), .. }) => {
                    let Exec::Dynamic { embeds, .. } = cx else { unreachable!() };
                    spliced = true;
                    embeds.take().expect("matched Some")
                }
                // Spliced rows are already primal: the table's restore is skipped.
                Block::Rotate { inverse: true, .. } if spliced && ni > 0 && matches!(self.nodes[ni - 1].block, Block::Embed(_)) => arg(0),
                Block::Embed(e) => match cx {
                    Exec::Dynamic { ids, .. } => {
                        let t = ids.len();
                        let ids32: Vec<i32> =
                            ids.iter().map(|&i| i32::try_from(i).expect("token id fits i32")).collect();
                        let td = e.weight.val().device();
                        let input = Tensor::<1, Int>::from_data(
                            TensorData::new(ids32, [t]),
                            (&td, crate::backend::int_dtype(&td)),
                        )
                        .reshape([1, t]);
                        e.forward(input)
                    }
                    Exec::Static { tokens, .. } => e.forward((*tokens).clone()),
                },
                Block::PosEmbed { pos, types } => {
                    let x = arg(0);
                    let at = match cx {
                        Exec::Dynamic { ids, past, .. } => Tensor::<1, Int>::arange(
                            i64::try_from(*past).expect("position fits i64")
                                ..i64::try_from(*past + ids.len()).expect("position fits i64"),
                            device,
                        )
                        .reshape([1, ids.len()]),
                        Exec::Static { positions, .. } => {
                            let k = positions.dims()[0];
                            (*positions).clone().reshape([k, 1])
                        }
                    };
                    let [b, tt] = at.dims();
                    let x = x.add(pos.forward(at));
                    match types {
                        Some(ty) => x.add(ty.forward(Tensor::<2, Int>::zeros([b, tt], device))),
                        None => x,
                    }
                }
                Block::Gelu => burn::tensor::activation::gelu(arg(0)),
                Block::RmsNorm(m) => m.forward(arg(0)),
                Block::LayerNorm(m) => m.forward(arg(0)),
                Block::Linear(l) => crate::nn::linear(l, arg(0)),
                Block::Rotate { rot, inverse } => {
                    let x = arg(0);
                    let c = rot.on(&x.device());
                    if *inverse { c.inverse(x) } else { c.forward(x) }
                }
                Block::Attn { attn, kind, shape, rope, state, had, .. } => match (kind, &mut *cx) {
                    (AttnKind::Causal, Exec::Dynamic { cache, pos, .. }) if rope.is_none() => {
                        let mask = pos.mask.clone().map(|m| if nd == device { m } else { m.to_device(nd) });
                        let NodeState::Kv(kv) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        attn.forward_unrotated(arg(0), *shape, mask.as_ref(), kv, None)
                    }
                    (AttnKind::Causal, Exec::Dynamic { ids, past, cache, pos, .. }) => {
                        let r = rope.expect("causal attention carries its RoPE");
                        let (cos, sin) = pos.get(r.dim, r.theta, ids.len(), *past, device).clone();
                        let mask = pos.mask.clone();
                        let (cos, sin, mask) = if nd == device {
                            (cos, sin, mask)
                        } else {
                            (cos.to_device(nd), sin.to_device(nd), mask.map(|m| m.to_device(nd)))
                        };
                        let NodeState::Kv(kv) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        let lh = had.as_ref().map(|h| h.on(nd));
                        attn.forward_folded(
                            arg(0),
                            *shape,
                            &PositionTables { cos: &cos, sin: &sin, mask: mask.as_ref() },
                            kv,
                            lh.as_ref(),
                        )
                    }
                    (AttnKind::Causal, Exec::Static { step, st, .. }) => {
                        attn.forward_static(arg(0), *shape, step, st.kv_layer(*state))
                    }
                    (AttnKind::Bidirectional, _) => attn.forward_bidirectional(arg(0), *shape, None),
                    (AttnKind::Full, _) => attn.forward_unrotated(arg(0), *shape, None, &mut None, None),
                    (AttnKind::Cross { memory }, Exec::Dynamic { cache, .. }) => {
                        let NodeState::Memory(Some(m)) = &cache.states[*memory] else {
                            panic!("cross-attention before set_memory")
                        };
                        attn.forward_unrotated(arg(0), *shape, None, &mut None, Some(m))
                    }
                    (AttnKind::Cross { .. }, Exec::Static { .. }) => unreachable!("static_ok refuses memory state"),
                },
                Block::Delta { net, cfg, state, had } => match cx {
                    Exec::Dynamic { cache, .. } => {
                        let NodeState::Delta(d) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        let lh = had.as_ref().map(|h| h.on(nd));
                        net.forward(arg(0), cfg, d, lh.as_ref())
                    }
                    Exec::Static { st, .. } => net.forward_static(arg(0), cfg, st.delta(*state), None),
                },
                Block::ShortConv { conv, kernel, state } => match cx {
                    Exec::Dynamic { cache, .. } => {
                        let NodeState::Conv(c) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        conv.forward(arg(0), *kernel, c)
                    }
                    Exec::Static { .. } => unreachable!("static_ok refuses conv state"),
                },
                Block::Ffn(p) => {
                    let x = arg(0);
                    let [b, tt, h] = x.dims();
                    let xt = x.reshape([b * tt, h]);
                    if let Some(r) = &p.remote
                        && let Some(sched) = r.plan.as_ref().and_then(|plan| plan.layers.get(r.layer))
                    {
                        r.pool.apply_schedule(r.layer, sched, nd);
                    }
                    p.pool.lookahead_dense(p.layer, &xt, nd);
                    let mut y = p.pool.run_dense(p.layer, xt.clone(), None).expect("a converted FFN has experts");
                    if let Some(r) = &p.remote {
                        r.pool.lookahead_dense(r.layer, &xt, nd);
                        if let Some(more) = r.pool.run_dense(r.layer, xt, None) {
                            let yd = y.device();
                            y = y.add(more.to_device(&yd));
                        }
                    }
                    y.reshape([b, tt, h])
                }
                Block::Moe { ffn, top_k, norm_topk_prob, pool } => {
                    // The next MoE's router, for the pool's lookahead prefetch.
                    let next = self.nodes[ni + 1..].iter().find_map(|m| match &m.block {
                        Block::Moe { ffn, .. } => Some(ffn),
                        _ => None,
                    });
                    ffn.forward_next(arg(0), *top_k, *norm_topk_prob, pool.as_ref().map(|(p, l)| (&**p, *l)), next)
                }
                Block::Features => match cx {
                    Exec::Dynamic { embeds, .. } => embeds.take().expect("a features graph runs on features"),
                    Exec::Static { .. } => unreachable!("static_ok refuses feature graphs"),
                },
                Block::Conv(c) => c.forward(arg(0)),
                Block::Transpose => arg(0).swap_dims(1, 2),
                Block::PosSlice(table) => {
                    let x = arg(0);
                    let t = x.dims()[1];
                    let past = match cx {
                        Exec::Dynamic { past, .. } => *past,
                        Exec::Static { .. } => unreachable!("static_ok refuses sliced positions"),
                    };
                    x + table.weight.val().slice([past..past + t]).unsqueeze_dim::<3>(0)
                }
                Block::HcExpand { streams } => {
                    let x = crate::nn::refarith::perturb_embedding(arg(0));
                    let [b, t, e] = x.dims();
                    x.reshape([b, t, 1, e]).repeat_dim(2, *streams).reshape([b, t, streams * e])
                }
                Block::HcMix(hc) => match hc.mix(arg(0)) {
                    (mixed, Some(inject)) => Tensor::cat(vec![mixed, inject], 2),
                    (mixed, None) => mixed,
                },
                Block::HcCombine { streams } => {
                    let (res, out, mix) = (arg(0), arg(1), arg(2));
                    let w = mix.dims()[2];
                    let inject = mix.narrow(2, w - streams, *streams);
                    crate::models::qwen4exp::hc::hc_combine(res, out, inject, *streams)
                }
                Block::Narrow { start, len } => arg(0).narrow(2, *start, *len),
                Block::LogitSpan => {
                    let x = arg(0);
                    let (start, n) = crate::models::logit_span(x.dims()[1]);
                    x.narrow(1, start, n)
                }
                Block::Ple(p) => match cx {
                    Exec::Dynamic { ids, cache, .. } => {
                        let NodeState::Ple(st) = &mut cache.states[p.state] else { unreachable!("checked by finalize") };
                        let emb = p
                            .input
                            .table
                            .embed_tensor(&p.input.hash, &st.history, ids, nd)
                            .unwrap_or_else(|err| panic!("PLE rows: {err}"));
                        let conv = st.conv.get_or_insert_with(|| p.block.new_state(1));
                        let y = p.block.forward(arg(0), emb, conv);
                        if p.advance {
                            p.input.hash.advance_history(&mut st.history, ids);
                        }
                        y
                    }
                    Exec::Static { .. } => unreachable!("static_ok refuses PLE state"),
                },
                Block::Indexer { limit } => {
                    if let (Some(limit), Exec::Dynamic { ids, past, .. }) = (limit, &*cx) {
                        assert!(
                            *past + ids.len() <= *limit,
                            "indexer: {past}+{} tokens exceed {limit}, the longest context where \
                             dense attention equals the model's sparse (QSA) attention; the QSA indexer's \
                             scorer is not implemented, so this would compute a different model",
                            ids.len()
                        );
                    }
                    arg(0)
                }
                Block::Routed(r) => routed(r, arg(0)),
                Block::Add => arg(0).add(arg(1)),
                Block::Mul => arg(0).mul(arg(1)),
                Block::Head(head) => {
                    let x = arg(0);
                    if matches!(until, Until::Hidden) {
                        return Err(x);
                    }
                    let rows = match cx {
                        Exec::Dynamic { .. } => crate::models::logit_rows(x, self.hidden),
                        Exec::Static { .. } => {
                            let k = x.dims()[0];
                            x.reshape([k, self.hidden])
                        }
                    };
                    return Ok(match head {
                        Head::Linear(l) => crate::nn::linear2(l, rows),
                        // Run where the table lives; move only the logits.
                        Head::Tied => {
                            let table = self.embed_weight();
                            let out = rows.device();
                            let td = table.device();
                            rows.to_device(&td).matmul(table.swap_dims(0, 1)).to_device(&out)
                        }
                    });
                }
                Block::Conv1d(_) | Block::ConvT1d(_) => {
                    unimplemented!("Conv1d/ConvT1d lower onto the shared nn conv (claude/onboard-conv)")
                }
                Block::Lstm { .. } => unimplemented!("Lstm is a distillation reference, not a run target"),
            };
            slots[n.output] = Some(y);
            last = n.output;
        }
        Err(slots[last].take().expect("graph wrote its last slot"))
    }

    /// The final hidden state of every new position, `[1, t, hidden]` (what
    /// the head reads; what an embedder pools).
    ///
    /// # Panics
    /// Empty `ids`, or a cache from another graph.
    /// The forward over rows already in hidden space (`x`: `[1, t, hidden]`)
    /// instead of token ids — how image patches enter a prompt. Logits for
    /// the last row when `need_logits`; otherwise only the caches advance.
    pub fn forward_embeds(&self, x: Tensor<3>, past: usize, cache: &mut GraphCache, device: &Device, need_logits: bool) -> Option<Tensor<2>> {
        let ids = vec![0u32; x.dims()[1]];
        let until = if need_logits { Until::Logits } else { Until::Hidden };
        self.run_from(&ids, Some(x), past, cache, device, &until).ok()
    }

    /// A [`Modality::FeatureEncoder`] graph over `features`: its output.
    pub fn encode(&self, features: Tensor<3>, device: &Device) -> Tensor<3> {
        let ids = vec![0u32; features.dims()[1]];
        let mut cache = self.fresh_cache();
        match self.run_from(&ids, Some(features), 0, &mut cache, device, &Until::Hidden) {
            Err(h) => h,
            Ok(_) => unreachable!("an encoder has no head"),
        }
    }

    /// Project `memory` (`[b, s, hidden]`, an encoder's output) into every
    /// cross-attention node's state in `cache`.
    pub fn set_memory(&self, cache: &mut GraphCache, memory: &Tensor<3>) {
        for n in &self.nodes {
            if let Block::Attn { attn, kind: AttnKind::Cross { memory: m }, shape, .. } = &n.block {
                cache.states[*m] = NodeState::Memory(Some(attn.project_kv(memory.clone(), shape.num_kv_heads, shape.head_dim)));
            }
        }
    }

    pub fn hidden(&self, ids: &[u32], past: usize, cache: &mut GraphCache, device: &Device) -> Tensor<3> {
        match self.run(ids, past, cache, device, &Until::Hidden) {
            Err(h) => h,
            Ok(_) => unreachable!("Until::Hidden never returns logits"),
        }
    }
}

impl Graph {
    /// Logits of the head restricted to vocabulary `rows`: `hidden`
    /// `[n, hidden]` → `[n, rows.len()]` (a reranker reads two tokens, not
    /// the vocabulary).
    ///
    /// # Panics
    /// No head, empty `rows`, or a row outside the vocabulary.
    #[must_use]
    pub fn head_rows(&self, hidden: Tensor<2>, rows: &[u32], device: &Device) -> Tensor<2> {
        assert!(!rows.is_empty(), "head_rows: no rows");
        assert!(
            rows.iter().all(|&r| usize::try_from(r).is_ok_and(|r| r < self.vocab)),
            "head_rows: a row is outside the vocabulary ({})",
            self.vocab
        );
        let idx: Vec<i32> = rows.iter().map(|&r| i32::try_from(r).expect("row fits i32")).collect();
        let idx = Tensor::<1, Int>::from_data(
            TensorData::new(idx, [rows.len()]),
            (device, crate::backend::int_dtype(device)),
        );
        let head = self
            .nodes
            .iter()
            .find_map(|n| match &n.block {
                Block::Head(h) => Some(h),
                _ => None,
            })
            .expect("head_rows: the graph has no head");
        match head {
            // burn's Linear stores [d_in, d_out] = [hidden, vocab].
            Head::Linear(l) => hidden.matmul(l.weight.val().select(1, idx)),
            Head::Tied => {
                let table = self.embed_weight();
                let (out, td) = (hidden.device(), table.device());
                let idx = idx.to_device(&td);
                hidden.to_device(&td).matmul(table.select(0, idx).swap_dims(0, 1)).to_device(&out)
            }
        }
    }
}

impl CausalLm for Graph {
    type Cache = GraphCache;

    fn new_cache(&self) -> Self::Cache {
        self.fresh_cache()
    }

    fn forward(&self, new_ids: &[u32], past: usize, cache: &mut Self::Cache, device: &Device) -> Tensor<2> {
        debug_assert_eq!(self.modality, Modality::CausalLm);
        self.run(new_ids, past, cache, device, &Until::Logits)
            .expect("a causal-LM graph ends in a Head")
    }

    fn is_eos(&self, id: u32) -> bool {
        self.eos.contains(&id)
    }
}

/// A [`Block::Routed`] over `x [b, t, E]`: the router's top-k experts on
/// the host plus the gated shared expert (the pool row's whole weights).
fn routed(r: &super::ir::RoutedFfn, x: Tensor<3>) -> Tensor<3> {
    let [b, t, e] = x.dims();
    let device = x.device();
    let host = |x: Tensor<2>| -> Vec<f32> { x.into_data().convert::<f32>().try_into_vec::<f32>().expect("activation readback") };
    let xt = x.reshape([b * t, e]);
    let logits = host(xt.clone().matmul(r.router.weight.val()));
    let k = r.pool.top_k(r.top_k);
    let xs = host(xt.clone());
    if r.pool.prefetching()
        && let Some(next) = &r.next_router
    {
        // Lookahead: the next router on this mixed state predicts its experts.
        let scores: Vec<f32> = burn::tensor::activation::softmax(xt.clone().matmul(next.weight.val()), 1)
            .sum_dim(0)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap_or_default();
        r.pool.predict_and_stage(r.layer + 1, &scores, k, r.pool.prefetch_budget(), &device);
    }
    let members = (r.route)(&logits, b * t, r.n_experts, k).unwrap_or_else(|err| panic!("layer {} routed experts: {err}", r.layer));
    r.pool.score_ran(r.layer, &|x| members.get(x).is_some_and(|m| !m.is_empty()));
    let routed = r.pool.run_routed_host(r.layer, &xs, b * t, e, &members);
    let routed = Tensor::<3>::from_data(TensorData::new(routed, [b, t, e]), (&device, crate::backend::float_dtype(&device)));
    let Some(gate) = &r.shared_gate else { return routed };
    let shared = r.pool.run_dense(r.layer, xt.clone(), None).expect("the shared expert is the row's whole weights");
    let sgate = burn::tensor::activation::sigmoid(xt.matmul(gate.val().reshape([e, 1])));
    routed.add(shared.mul(sgate).reshape([b, t, e]))
}

/// [`CausalLm::forward`] of `g` over a plain per-layer KV cache (a decoder
/// whose only state is attention): the cache type the migrated families
/// keep, so static capture, batching and serve stay untouched. The entries
/// are moved in and back out — no copy.
///
/// # Panics
/// `g` has non-KV state, or `cache` does not hold one entry per state.
pub fn forward_kv(g: &Graph, ids: &[u32], past: usize, cache: &mut Vec<LayerKv>, device: &Device) -> Tensor<2> {
    assert!(g.state.iter().all(|k| *k == StateKind::Kv), "forward_kv: graph has non-KV state");
    assert_eq!(cache.len(), g.state.len(), "forward_kv: cache has {} layers, graph {}", cache.len(), g.state.len());
    let mut gc = GraphCache { states: cache.drain(..).map(NodeState::Kv).collect() };
    let out = g.forward(ids, past, &mut gc, device);
    cache.extend(gc.states.into_iter().map(|s| match s {
        NodeState::Kv(kv) => kv,
        _ => unreachable!("checked above"),
    }));
    out
}

/// [`CausalLm::forward`] of `g` over a model's own per-layer cache type:
/// its entries are moved into the graph's state (`into`) and back out
/// (`back`) — no copy — so callers keep their cache types.
pub fn forward_mapped<C>(
    g: &Graph,
    ids: &[u32],
    past: usize,
    cache: &mut Vec<C>,
    device: &Device,
    into: impl Fn(C) -> NodeState,
    back: impl Fn(NodeState) -> C,
) -> Tensor<2> {
    assert_eq!(cache.len(), g.state.len(), "forward: cache has {} entries, graph {}", cache.len(), g.state.len());
    let mut gc = GraphCache { states: cache.drain(..).map(into).collect() };
    let out = g.forward(ids, past, &mut gc, device);
    cache.extend(gc.states.into_iter().map(back));
    out
}

/// [`Graph::forward_embeds`] over a model's own cache type (see
/// [`forward_mapped`]).
#[allow(clippy::too_many_arguments)]
pub fn forward_embeds_mapped<C>(
    g: &Graph,
    x: Tensor<3>,
    past: usize,
    cache: &mut [C],
    device: &Device,
    need_logits: bool,
    into: impl Fn(C) -> NodeState,
    back: impl Fn(NodeState) -> C,
    hole: impl Fn() -> C,
) -> Option<Tensor<2>> {
    let mut gc = GraphCache { states: cache.iter_mut().map(|c| into(std::mem::replace(c, hole()))).collect() };
    let out = g.forward_embeds(x, past, &mut gc, device, need_logits);
    for (c, s) in cache.iter_mut().zip(gc.states) {
        *c = back(s);
    }
    out
}

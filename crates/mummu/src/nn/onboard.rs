//! **Onboarding to the expert path.** Any model's conv, transposed conv,
//! bidirectional LSTM or projection becomes a sequence MoE layer
//! ([`MoeLayer`]) on the shared [`ExpertPool`]: its output channels are split
//! into experts ([`ExpertExec`]s with a time halo or carried state), and the
//! dense layer stays as the grouped executor of all of them. Every layer
//! then runs through [`ExpertPool::run_seq`]:
//!
//! - keep 1 (the default): every expert is active, so the grouped executor
//!   runs: the dense layer, bit for bit;
//! - `MUMMU_MOE_UNGROUPED=1`: every expert runs on its own and the pool
//!   scatters their channels: the dense layer again (the test below and the
//!   parity run check it);
//! - keep < 1: the coverage router drops experts (their channels are zero).
//!
//! Experts are contiguous, balanced runs of output channels (whole groups
//! for grouped convs; one per direction for an LSTM). Clustering by
//! co-activation, the learned router and fine-tuning come later; they only
//! change which channels an expert holds and how it is picked, not this path.

use std::ops::Range;
use std::sync::Arc;

use burn::nn::Linear;
use burn::tensor::{Int, Tensor, TensorData};

use super::conv::{Conv, ConvT};
use super::lstm::BiLstm;
use super::moe::{ExpertExec, ExpertPool, SeqLayout, SeqState};
use crate::tier::{Precision, Tier};

/// Default experts per conv / projection layer.
pub const EXPERTS: usize = 8;

/// `units` split into at most `experts` contiguous runs, sizes differing by
/// at most one.
#[must_use]
pub fn split(units: usize, experts: usize) -> Vec<Range<usize>> {
    let n = experts.clamp(1, units.max(1));
    (0..n).map(|e| (e * units / n)..((e + 1) * units / n)).filter(|r| !r.is_empty()).collect()
}

/// The dense form of a layer: all its experts as one grouped executor, in
/// the layer's [`SeqLayout`].
pub trait Dense: Send + Sync {
    fn dense(&self, x: Tensor<3>) -> Tensor<3>;
}

impl Dense for Conv {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

impl Dense for ConvT {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

impl Dense for Linear {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        super::linear(self, x)
    }
}

impl Dense for BiLstm {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        let [_, t, c] = x.dims();
        self.fwd(x.reshape([t, c])).unsqueeze::<3>()
    }
}

/// A layer on the expert path: the dense (grouped) form plus its experts in
/// a one-layer [`ExpertPool`].
pub struct MoeLayer<L> {
    dense: L,
    pool: Arc<ExpertPool>,
    layout: SeqLayout,
    out_dim: usize,
}

impl<L: Dense> MoeLayer<L> {
    /// Through the expert path, whole sequence.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward_with(x, &mut SeqState::new())
    }

    /// Through the expert path with carried `state`.
    pub fn forward_with(&self, x: Tensor<3>, state: &mut SeqState) -> Tensor<3> {
        let grouped = |x: Tensor<3>| self.dense.dense(x);
        self.pool.run_seq(0, x, self.layout, self.out_dim, Some(&grouped), state)
    }
}

impl<L> MoeLayer<L> {
    /// The layer's pool (keep fraction, hit counters, tiers).
    #[must_use]
    pub const fn pool(&self) -> &Arc<ExpertPool> {
        &self.pool
    }

    /// The dense form.
    #[must_use]
    pub const fn inner(&self) -> &L {
        &self.dense
    }

    fn new(dense: L, experts: Vec<Arc<dyn ExpertExec>>, layout: SeqLayout, out_dim: usize) -> Self {
        Self { dense, pool: Arc::new(ExpertPool::new(vec![experts])), layout, out_dim }
    }
}

macro_rules! deref_to_dense {
    ($t:ty) => {
        impl std::ops::Deref for MoeLayer<$t> {
            type Target = $t;
            fn deref(&self) -> &$t {
                &self.dense
            }
        }
        impl std::ops::DerefMut for MoeLayer<$t> {
            fn deref_mut(&mut self) -> &mut $t {
                &mut self.dense
            }
        }
    };
}
// Not for `Linear`: `linear2(&layer, x)` would silently bypass the experts.
deref_to_dense!(Conv);
deref_to_dense!(ConvT);
deref_to_dense!(BiLstm);

impl crate::auto::QuantSite for MoeLayer<Conv> {
    fn begin_calibration(&mut self) {
        self.dense.begin_calibration();
    }
    fn quantise(&mut self, amax: Option<Vec<f32>>) -> Result<(), String> {
        self.dense.quantise(amax)
    }
    fn calibration(&self) -> Option<Vec<f32>> {
        self.dense.calibration()
    }
    fn release(&mut self) {
        self.dense.release();
    }
}

fn f32_bytes(n: usize) -> u64 {
    4 * n as u64
}

const fn host_tier() -> Tier {
    Tier { device: 0, precision: Precision::F32 }
}

fn index(v: Range<usize>, device: &burn::tensor::Device) -> Tensor<1, Int> {
    let idx: Vec<i64> = v.map(|i| i64::try_from(i).expect("channel fits i64")).collect();
    let n = idx.len();
    Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), device)
}

// ------------------------------------------------------------------ conv

/// Output channels `out` of a conv (whole groups when grouped), reading input
/// channels `inp`.
struct ConvExpert {
    conv: Conv,
    inp: Option<Tensor<1, Int>>,
    out: Vec<usize>,
    halo: (usize, usize),
}

impl ExpertExec for ConvExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        let (ci, co) = self.conv.channels();
        f32_bytes(co * ci / self.conv.spec().groups * self.conv.spec().kernel)
    }
    fn run(&self, _x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        unimplemented!("conv expert: sequence form only (run_seq)")
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn halo(&self) -> (usize, usize) {
        self.halo
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        let x = match &self.inp {
            Some(i) => x.select(1, i.clone()),
            None => x,
        };
        self.conv.forward(x)
    }
}

fn conv_experts(c: &Conv, experts: usize) -> Vec<Arc<dyn ExpertExec>> {
    let spec = *c.spec();
    let (ci, co) = c.channels();
    let g = spec.groups;
    let (cig, cog) = (ci / g, co / g);
    let (w, b) = (c.weight(), c.bias());
    let device = w.device();
    let units = if g > 1 { g } else { co };
    split(units, experts)
        .into_iter()
        .map(|r| {
            let (o, inp, gs) = if g > 1 {
                (r.start * cog..r.end * cog, Some(index(r.start * cig..r.end * cig, &device)), r.len())
            } else {
                (r.clone(), None, 1)
            };
            let conv = Conv::new(
                w.clone().narrow(0, o.start, o.len()),
                b.clone().map(|b| b.narrow(0, o.start, o.len())),
                spec.with_groups(gs),
            );
            Arc::new(ConvExpert { conv, inp, out: o.collect(), halo: spec.pads() }) as Arc<dyn ExpertExec>
        })
        .collect()
}

/// A conv on the expert path.
#[must_use]
pub fn conv(c: Conv, experts: usize) -> MoeLayer<Conv> {
    let e = conv_experts(&c, experts);
    let co = c.channels().1;
    MoeLayer::new(c, e, SeqLayout::Channels, co)
}

impl MoeLayer<Conv> {
    /// Replace the weights (dense and experts).
    pub fn set_weights(&mut self, w: Tensor<3>, bias: Option<Tensor<1>>) {
        self.dense.set_weights(w, bias);
        let n = self.pool.row_len(0);
        self.pool = Arc::new(ExpertPool::new(vec![conv_experts(&self.dense, n)]));
    }
}

// --------------------------------------------------------- transposed conv

struct ConvTExpert {
    conv: ConvT,
    inp: Option<Tensor<1, Int>>,
    out: Vec<usize>,
    halo: (usize, usize),
}

impl ExpertExec for ConvTExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        f32_bytes(self.conv.weight().dims().iter().product())
    }
    fn run(&self, _x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        unimplemented!("transposed-conv expert: sequence form only (run_seq)")
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn halo(&self) -> (usize, usize) {
        self.halo
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        let x = match &self.inp {
            Some(i) => x.select(1, i.clone()),
            None => x,
        };
        self.conv.forward(x)
    }
}

/// A transposed conv on the expert path.
#[must_use]
pub fn conv_t(c: ConvT, experts: usize) -> MoeLayer<ConvT> {
    let (w, b) = (c.weight(), c.bias());
    let (stride, pad, out_pad, g) = c.shape();
    let [ci, cog, k] = w.dims();
    let (cig, co) = (ci / g, cog * g);
    let device = w.device();
    let halo = (k.div_ceil(stride), k.div_ceil(stride));
    let units = if g > 1 { g } else { co };
    let e = split(units, experts)
        .into_iter()
        .map(|r| {
            let (wr, o, inp, gs) = if g > 1 {
                (
                    w.clone().narrow(0, r.start * cig, r.len() * cig),
                    r.start * cog..r.end * cog,
                    Some(index(r.start * cig..r.end * cig, &device)),
                    r.len(),
                )
            } else {
                (w.clone().narrow(1, r.start, r.len()), r.clone(), None, 1)
            };
            let conv = ConvT::new(wr, b.clone().map(|b| b.narrow(0, o.start, o.len())), stride, pad, out_pad, gs);
            Arc::new(ConvTExpert { conv, inp, out: o.collect(), halo }) as Arc<dyn ExpertExec>
        })
        .collect();
    MoeLayer::new(c, e, SeqLayout::Channels, co)
}

// -------------------------------------------------------------- projection

/// Output columns `out` of a projection: the row FFN expert.
struct LinearExpert {
    lin: Linear,
    out: Vec<usize>,
}

impl ExpertExec for LinearExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        f32_bytes(self.lin.weight.val().dims().iter().product())
    }
    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let device = self.lin.weight.val().device();
        let x = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), &device);
        super::linear2(&self.lin, x).into_data().convert::<f32>().try_into_vec::<f32>().expect("expert readback")
    }
    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        super::linear2(&self.lin, x)
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        super::linear(&self.lin, x)
    }
}

/// A projection on the expert path.
#[must_use]
pub fn linear(l: Linear, experts: usize) -> MoeLayer<Linear> {
    let w = l.weight.val();
    let out = w.dims()[1];
    let b = l.bias.as_ref().map(burn::module::Param::val);
    let e = split(out, experts)
        .into_iter()
        .map(|r| {
            let lin = super::linear_from(
                w.clone().narrow(1, r.start, r.len()),
                b.clone().map(|b| b.narrow(0, r.start, r.len())),
            );
            Arc::new(LinearExpert { lin, out: r.collect() }) as Arc<dyn ExpertExec>
        })
        .collect();
    MoeLayer::new(l, e, SeqLayout::Rows, out)
}

impl MoeLayer<Linear> {
    /// `[rows, in]` → `[rows, out]` through the expert path.
    pub fn fwd2(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x.unsqueeze::<3>()).squeeze_dim::<2>(0)
    }

    /// `[b, t, in]` → `[b, t, out]` through the expert path.
    pub fn fwd3(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

// ------------------------------------------------------------------- LSTM

/// One direction of a bidirectional LSTM: a recurrent expert whose `(h, c)`
/// carries across calls when the state does.
struct LstmExpert {
    wih: Tensor<2>, // [in, 4H]
    b: Tensor<1>,   // [4H]
    whh: Vec<f32>,  // [H][4H]
    h: usize,
    reverse: bool,
    out: Vec<usize>,
}

impl ExpertExec for LstmExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        f32_bytes(self.wih.dims().iter().product::<usize>() + self.whh.len() + 4 * self.h)
    }
    fn run(&self, _x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        unimplemented!("recurrent expert: sequence form only (run_seq)")
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn run_seq(&self, x: Tensor<3>, e: usize, state: &mut SeqState) -> Tensor<3> {
        let [b, t, c] = x.dims();
        assert_eq!(b, 1, "LSTM expert: batch 1");
        let device = x.device();
        let h4 = 4 * self.h;
        let xw: Vec<f32> = (x.reshape([t, c]).matmul(self.wih.clone()) + self.b.clone().unsqueeze::<2>())
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("lstm readback");
        let seq: Vec<f32> = if self.reverse {
            (0..t).rev().flat_map(|s| xw[s * h4..(s + 1) * h4].iter().copied()).collect()
        } else {
            xw
        };
        let init = state.take::<(Vec<f32>, Vec<f32>)>(e);
        let (y, hc) = super::lstm::lstm_dir_from(&seq, &self.whh, self.h, init);
        state.put(e, hc);
        let y: Vec<f32> = if self.reverse {
            (0..t).rev().flat_map(|s| y[s * self.h..(s + 1) * self.h].iter().copied()).collect()
        } else {
            y
        };
        Tensor::<1>::from_data(TensorData::new(y, [t * self.h]), (&device, crate::backend::float_dtype(&device)))
            .reshape([1, t, self.h])
    }
}

/// A bidirectional LSTM on the expert path: one recurrent expert per
/// direction.
#[must_use]
pub fn lstm(l: BiLstm) -> MoeLayer<BiLstm> {
    let (wih, b, whh, h) = l.parts();
    let h4 = 4 * h;
    let e = (0..2)
        .map(|d| {
            Arc::new(LstmExpert {
                wih: wih.clone().narrow(1, d * h4, h4),
                b: b.clone().narrow(0, d * h4, h4),
                whh: whh[d * h * h4..(d + 1) * h * h4].to_vec(),
                h,
                reverse: d == 1,
                out: (d * h..(d + 1) * h).collect(),
            }) as Arc<dyn ExpertExec>
        })
        .collect();
    MoeLayer::new(l, e, SeqLayout::Rows, 2 * h)
}

impl MoeLayer<BiLstm> {
    /// `[T, in]` → `[T, 2H]` through the expert path.
    pub fn fwd(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x.unsqueeze::<3>()).squeeze_dim::<2>(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::conv::{ConvSpec, Pad};

    type Dev = burn::tensor::Device;

    fn rnd<const D: usize>(shape: [usize; D], seed: u64, dev: &Dev) -> Tensor<D> {
        let n: usize = shape.iter().product();
        let mut s = seed;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        Tensor::<1>::from_data(TensorData::new(v, [n]), dev).reshape(shape)
    }

    fn close(a: Tensor<3>, b: Tensor<3>) {
        assert_eq!(a.dims(), b.dims());
        let d = (a - b).abs().max().into_data().convert::<f32>().try_to_vec::<f32>().expect("host")[0];
        assert!(d < 1e-5, "experts vs dense: {d}");
    }

    /// Every expert run on its own and scattered = the dense layer; with
    /// experts dropped, their channels are zero and the rest unchanged.
    #[test]
    fn every_kind_is_dense_exact() {
        let dev = Dev::default();
        let ungrouped = |l: &dyn Fn(&mut SeqState) -> Tensor<3>| l(&mut SeqState::carrying());
        // conv: plain, dilated, grouped, depthwise
        for (co, ci, g, dil) in [(12, 6, 1, 1), (8, 8, 1, 3), (8, 4, 2, 1), (6, 6, 6, 1)] {
            let spec = ConvSpec::new(3).with_dilation(dil).with_groups(g).with_pad(Pad::Same);
            let c = Conv::new(rnd([co, ci / g, 3], 1, &dev), Some(rnd([co], 2, &dev)), spec);
            let x = rnd([1, ci, 17], 3, &dev);
            let dense = c.forward(x.clone());
            let m = conv(c, 3);
            close(m.forward(x.clone()), dense.clone());
            close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense);
        }
        // transposed conv: plain and grouped
        for (ci, co, g) in [(6, 4, 1), (6, 6, 3)] {
            let c = ConvT::new(rnd([ci, co / g, 5], 4, &dev), Some(rnd([co], 5, &dev)), 2, 1, 1, g);
            let x = rnd([1, ci, 9], 6, &dev);
            let dense = c.forward(x.clone());
            let m = conv_t(c, 2);
            close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense);
        }
        // projection
        let l = super::super::linear_from(rnd([10, 7], 7, &dev), Some(rnd([7], 8, &dev)));
        let x = rnd([1, 5, 10], 9, &dev);
        let dense = super::super::linear(&l, x.clone());
        let m = linear(l, 3);
        close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense);
        // LSTM: both directions, and state carried in two halves = one call
        let h = 4;
        let l = BiLstm::new(rnd([5, 8 * h], 10, &dev), rnd([8 * h], 11, &dev), {
            let w: Tensor<1> = rnd([2 * h * 4 * h], 12, &dev);
            w.into_data().try_into_vec::<f32>().expect("host")
        }, h);
        let x = rnd([1, 6, 5], 13, &dev);
        let [_, t, c] = x.dims();
        let dense = l.fwd(x.clone().reshape([t, c])).unsqueeze::<3>();
        let m = lstm(l);
        close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense.clone());
        let mut s = SeqState::carrying();
        let a = m.forward_with(x.clone().narrow(1, 0, 3), &mut s);
        let b = m.forward_with(x.narrow(1, 3, 3), &mut s);
        // Forward direction streams exactly.
        close(Tensor::cat(vec![a, b], 1).narrow(2, 0, h), dense.narrow(2, 0, h));
    }
}

//! **The one linear path.** Every projection in every model goes through
//! [`linear`] / [`linear2`]: quantized weights take the packed GEMV/GEMM where
//! it applies (decode rows on any backend, prefill on the host), float
//! weights a plain matmul, with optional reference-arithmetic emulation and
//! bias. An optimisation added here reaches every model.
//!
//! Burn's `Linear::forward` is not used because it unsqueezes the weight to
//! the input rank, and a reshape on **packed** quantized storage is broken in
//! burn 0.21 (physical element count differs from the logical one, measured
//! with Q4 on flex and wgpu, 2026-08-21). Here the FLOAT input is flattened
//! and the weight goes into the matmul as stored.

use burn::nn::Linear;
use burn::tensor::Tensor;

/// `[b, t, in]` → `[b, t, out]`.
pub fn linear(lin: &Linear, x: Tensor<3>) -> Tensor<3> {
    let [b, t, d_in] = x.dims();
    let y = linear2(lin, x.reshape([b * t, d_in]));
    let d_out = y.dims()[1];
    y.reshape([b, t, d_out])
}

/// `[rows, in]` → `[rows, out]`.
pub fn linear2(lin: &Linear, x: Tensor<2>) -> Tensor<2> {
    let weight = lin.weight.val(); // [in, out]
    let [w_in, w_out] = weight.dims();
    let x = super::refarith::linear_input2(x, w_in, w_out);
    let y = super::try_q4s_gemv(&x, &weight).unwrap_or_else(|| x.matmul(weight));
    match &lin.bias {
        Some(b) => y + b.val().unsqueeze_dim(0),
        None => y,
    }
}

/// A [`Linear`] over already-loaded tensors: `weight` `[in, out]` (burn's
/// layout, i.e. a PyTorch weight transposed), optional `bias` `[out]`. For
/// models whose loaders read raw tensors rather than through a burn store;
/// the result runs through [`linear`] / [`linear2`] like any other.
#[must_use]
pub fn linear_from(weight: Tensor<2>, bias: Option<Tensor<1>>) -> Linear {
    Linear {
        weight: burn::module::Param::from_tensor(weight),
        bias: bias.map(burn::module::Param::from_tensor),
    }
}

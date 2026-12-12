# Onboarding a model into Mummu

Mummu has **one code path**. Every model (language models, encoders, speech
recognisers, text-to-speech) is converted at load time into the same form: a
graph of shared blocks whose feed-forward work runs through one expert pool.
No model keeps a private forward pass, and no optimisation is written for one
model only.

This document describes how a new model is brought in, and the rule that makes
the library get better with each one: **every feature a model brings is
generalised so that every other model gets it too.**

## Principles

1. **One runtime path.** Models run on the shared graph runner
   (`crate::onboard`). A model's own code is limited to mapping its weights and
   config onto shared blocks.
2. **Everything is MoE.** Every learned layer (dense FFN, linear, conv,
   transposed conv, LSTM) runs through the `ExpertPool`. Dense layers become
   experts at load. With every expert kept ("keep-all"), the pool runs the
   layer's whole weights in one call, so the result is bit-identical to the
   dense model.
3. **Generalise, don't keep or drop.** When a model has something no other
   model has, it becomes a shared block, a pool feature or a runner feature,
   so every model can use it. The only things left model-specific are weight
   names and config fields.
4. **Optimise after convergence.** A model is migrated for correctness first.
   Speed work happens once everything is on the shared architecture, so each
   optimisation lands once and helps every model.
5. **Optimisations are automatic.** The user never sets a flag. `mummu::auto`
   tries each candidate setting (mildest first), keeps it only if it is
   measurably faster and output quality holds, and caches the decision per
   weights × machine.
6. **Quality is judged by usefulness, not closeness.** Text is judged with
   probes and perplexity; speech with Whisper (WER, CER and transcript NLL).
   An output may drift from the reference as long as it stays as useful.

## The onboarding steps

### 1. Ingest
Read the checkpoint (GGUF, safetensors or PyTorch) and config. Map tensors to
graph blocks. Undo storage tricks at load: split fused tensors into their
parts, fold weight-norm and batch-norm, apply fixed scales. The real Qwen4
35B, for example, stores `hc_*_down_inject`, `attn_qkv_gate` and
`ssm_beta_alpha` fused; the loader splits them.

### 2. Build the graph
Express the model as a list of shared nodes (`onboard::ir`): embedding,
attention (causal, bidirectional, cross, sparse via the QSA indexer),
DeltaNet, short conv, conv / transposed conv, LSTM, norms, hyper-connection
mix, per-layer n-gram embeddings, expand (duration alignment), heads. Each
node records where it came from, its state, and its device.

If the model needs a node that doesn't exist, **write it as a generic node**
in `nn/` (see "Generalising a feature" below), not inside the model's file.

### 3. Convert to experts
Every learned layer becomes an expert pool entry:
- FFN: neurons grouped into block-aligned clusters, with the whole layer kept
  as the keep-all slot.
- Conv / transposed conv: balanced groups of output channels (whole groups for
  grouped and depthwise convs).
- LSTM: one recurrent expert per direction, with its state carried across
  calls.
- Existing MoE layers (OLMoE, Qwen4): their own experts, plus any shared
  expert, go into the same pool.

Experts are views into the layer's weights, not copies, so running experts one
by one is the same arithmetic as running the layer.

### 4. Prove parity
Before the model's old code is deleted, the graph must match it:
- **Lib test model:** bit-identical.
- **Real weights:** prefill plus at least 8 greedy steps; report max|Δ| and
  whether the generated tokens match. For speech, the same transcript on real
  speech.

Results recorded so far: qwen2.5-1.5B, OLMoE-1B-7B, Qwen3.5-2B, LFM2.5-1.2B and
Qwen4 35B were all bit-identical (max|Δ| = 0). Whisper-tiny.en gave the same
transcript, with differences of about 2e-5. Kokoro was bit-identical at
keep-all.

### 5. Audit and generalise
List every feature the old code had: runtime paths, caches, diagnostics,
prefetching, streaming, threading. For each one:
- if it already exists in the shared code, use it;
- if it is generally useful, move it into the shared code (see the next section);
- only if it is inherently tied to this one model's weights or config does it
  stay as a mapping detail.

No feature may be silently lost. The audit's list goes in the commit or PR.

### 6. Delete the private path
The old forward moves under `#[cfg(test)]` as the parity reference, and is
removed from the runtime.

### 7. Let auto tune it
Nothing model-specific to do: `auto` sees the new model's quant sites, expert
pools and knobs, and tunes them like any other.

## Generalising a feature

A feature is generalised when any model can use it without new code. Ask:

- **What is the operation, stripped of the model's vocabulary?** Kokoro's
  "duration alignment" is "repeat each row N times": a gather from counts, the
  same primitive the expert pool uses to dispatch tokens. Whisper's encoder
  attention is a cross-attention kind any decoder can use.
- **Where does it live?**
  - **Graph node:** a computation, for example hyper-connections, PLE, QSA, expand, STFT.
  - **Pool feature:** how experts are stored or run, for example int8 experts, remote tiers, remote/local overlap, Hadamard folds.
  - **Runner feature:** how the graph executes, for example static decode, device placement, streaming windows, thread pools, profiling and tracing.
  - **Decode feature:** generation strategy, for example speculative drafters (n-gram, MTP).
- **Does auto decide when it's used?** If it trades speed against anything,
  it becomes a knob that auto measures.

### Examples from the migration

| Came from | Feature | Now shared as |
|---|---|---|
| qwen35 | Hadamard folds | node property; folded keep-all path in the pool |
| qwen35 | remote FFN pool, working-set plan | `ExpertPool` tiers |
| qwen35 | remote/local FFN overlap | pool feature for every tiered MoE |
| qwen35 | `ffn_skip_tau` | the pool's keep-fraction |
| qwen35 | layers split across devices | per-node device placement |
| qwen35 | lookahead verify, pool/residual/layer traces | runner diagnostics under `MUMMU_TRACE` |
| qwen35 | head-skipping `forward_advance` | every graph model |
| qwen3 | embedding pooling, static cache | `onboard::pool`, `static_step` |
| olmoe | next-router prefetch | pool feature |
| qwen4exp | hyper-connections, per-layer n-gram embeddings | `nn/hyper.rs`, `nn/ple.rs` |
| qwen4exp | sparse-attention indexer | `nn/qsa.rs` node |
| qwen4exp | MTP layer | a draft source for speculative decoding, for any model with MTP layers |
| whisper | cross-attention, conv stem | attention kind; shared conv nodes |
| kokoro | STFT/iSTFT with phase-edge fix | `nn/stft.rs` |
| kokoro | streaming windows | `nn::stream` |
| kokoro | pinned thread pool | shared `WorkPool` |
| kokoro | per-chunk int8 conv plan, silence skip | int8 experts, `ExpertPool::run_int8` |
| kokoro | duration alignment | generic expand node (gather from counts) |
| kokoro | shifted-GEMM conv | `nn/conv.rs`, used by every conv |

## Rules of thumb

- **No user flags.** Debug output goes through the single `MUMMU_TRACE=<list>`. Tuning can be disabled with `MUMMU_AUTO=off|trace`.
- **Caches and downloads go under Mummu's managed dirs**, `persist::models_dir()`. Hosted weights are verified by sha256.
- **The default path is never slower than the plain one.** A feature that loses on a machine is switched off there by auto.
- **When in doubt, it's general.**

//! Onboarded graph vs the hand-written qwen2 forward on a real GGUF: logit
//! parity, greedy identity, prefill/decode speed, LM probes; then the
//! dense→MoE pass and what `auto` kept.
//! `MUMMU_GGUF_PATH=/path/qwen2.5-*.gguf cargo test --release -p mummu
//! --test real_onboard_qwen2 -- --ignored --nocapture --test-threads 1`

use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::{Device, Tensor};
use mummu::models::CausalLm;

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let n = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (n(a) * n(b))
}

/// (prefill tok/s, decode tok/s): best of `reps` runs.
fn speed<M: CausalLm>(m: &M, prompt: &[u32], steps: usize, reps: usize, device: &Device) -> (f64, f64) {
    let (mut pre, mut dec) = (0f64, 0f64);
    for _ in 0..reps {
        let mut c = m.new_cache();
        let t = Instant::now();
        let mut last = host(m.forward(prompt, 0, &mut c, device));
        pre = pre.max(prompt.len() as f64 / t.elapsed().as_secs_f64());
        let t = Instant::now();
        for i in 0..steps {
            let id = last.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
            last = host(m.forward(&[id as u32], prompt.len() + i, &mut c, device));
        }
        dec = dec.max(steps as f64 / t.elapsed().as_secs_f64());
    }
    (pre, dec)
}

fn probes(o: &mummu::auto::Output) -> Vec<bool> {
    match o {
        mummu::auto::Output::Task { correct } => correct.clone(),
        _ => panic!("run_probes returns Output::Task"),
    }
}

fn gguf() -> Option<PathBuf> {
    std::env::var_os("MUMMU_GGUF_PATH").map(PathBuf::from).filter(|p| p.exists())
}

#[test]
#[ignore = "needs a local qwen2 GGUF (MUMMU_GGUF_PATH)"]
fn real_qwen2_graph_parity_speed_and_probes() {
    let Some(path) = gguf() else { return };
    let device = mummu::backend::cpu_device();
    let old = mummu::models::qwen2::load_from_gguf(&path, &device).expect("load");
    let new = mummu::onboard::ingest::qwen2(&old);
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer");
    let prompt = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();

    // Parity: prefill + 8 teacher-forced decode steps.
    let (mut ca, mut cb) = (old.new_cache(), new.new_cache());
    let mut worst = 1f64;
    let a = host(old.forward(&prompt, 0, &mut ca, &device));
    let b = host(new.forward(&prompt, 0, &mut cb, &device));
    worst = worst.min(cosine(&a, &b));
    let mut next = a.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0 as u32;
    for i in 0..8 {
        let a = host(old.forward(&[next], prompt.len() + i, &mut ca, &device));
        let b = host(new.forward(&[next], prompt.len() + i, &mut cb, &device));
        worst = worst.min(cosine(&a, &b));
        next = a.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0 as u32;
    }
    eprintln!("parity: worst logit cosine {worst:.7}");
    assert!(worst >= 0.999);
    let ga = pollster::block_on(old.greedy_generate(&prompt, 32, &device)).unwrap();
    let gb = pollster::block_on(new.greedy_generate(&prompt, 32, &device)).unwrap();
    assert_eq!(ga, gb, "greedy differs");
    eprintln!("greedy identical ({} tokens)", ga.len());

    // Speed, interleaved so machine load hits both alike.
    let _ = speed(&old, &prompt, 4, 1, &device);
    let _ = speed(&new, &prompt, 4, 1, &device);
    let mut so = (0f64, 0f64);
    let mut sn = (0f64, 0f64);
    for _ in 0..3 {
        let o = speed(&old, &prompt, 32, 1, &device);
        let n = speed(&new, &prompt, 32, 1, &device);
        so = (so.0.max(o.0), so.1.max(o.1));
        sn = (sn.0.max(n.0), sn.1.max(n.1));
    }
    eprintln!("old: prefill {:.1} tok/s, decode {:.2} tok/s", so.0, so.1);
    eprintln!("new: prefill {:.1} tok/s, decode {:.2} tok/s", sn.0, sn.1);

    let po = probes(&mummu::eval::run_probes(&old, &tok, &device).unwrap());
    let pn = probes(&mummu::eval::run_probes(&new, &tok, &device).unwrap());
    let score = |v: &[bool]| v.iter().filter(|c| **c).count();
    eprintln!("probes: old {}/{}, new {}/{}", score(&po), po.len(), score(&pn), pn.len());
    assert_eq!(po, pn, "probe results differ");
}

#[test]
#[ignore = "needs a local qwen2 GGUF (MUMMU_GGUF_PATH)"]
fn real_qwen2_dense_moe_through_auto() {
    let Some(path) = gguf() else { return };
    let device = mummu::backend::cpu_device();
    // MUMMU_AUTO=trace prints the per-setting distance and times.
    let t = Instant::now();
    let ob = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default()).expect("onboard");
    eprintln!("onboard + dense→MoE decision in {:.1}s: {:?}", t.elapsed().as_secs_f64(), ob.moe);
    let tok = ob.tokenizer.as_ref().expect("tokenizer");
    let p = probes(&mummu::eval::run_probes(&ob.graph, tok, &device).unwrap());
    eprintln!("probes after the decision: {}/{}", p.iter().filter(|c| **c).count(), p.len());
}

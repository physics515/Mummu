//! Speculative decode (prompt-lookup drafter) on a real qwen2 GGUF:
//! greedy output identical to plain decode, plus acceptance and speed-up.
//! `MUMMU_GGUF_PATH=/path/qwen2.5-*.gguf cargo test --release -p mummu
//! --test real_specdec_qwen2 -- --ignored --nocapture`

use std::ops::ControlFlow;
use std::path::PathBuf;

use mummu::decode::{SamplerOptions, speculative_loop, take_spec_stats};
use mummu::spec::Mode;

#[test]
#[ignore = "needs a local qwen2 GGUF (MUMMU_GGUF_PATH)"]
fn real_qwen2_speculative_decode_is_exact_and_reports_speedup() {
    let Some(path) = std::env::var_os("MUMMU_GGUF_PATH").map(PathBuf::from).filter(|p| p.exists()) else {
        eprintln!("MUMMU_GGUF_PATH not set; skipping");
        return;
    };
    let device = mummu::backend::cpu_device();
    let m = mummu::models::qwen2::load_from_gguf(&path, &device).expect("load");
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer");
    // Text the answer repeats (a quote to restate): what prompt lookup drafts from.
    let text = "<|im_start|>user\nRepeat this list exactly, then say done:\n\
        apples, bananas, cherries, dates, elderberries, figs, grapes, honeydew, \
        kiwis, lemons, mangoes, nectarines, oranges, papayas<|im_end|>\n<|im_start|>assistant\n";
    let prompt = tok.encode(text, false).expect("encode").get_ids().to_vec();
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let max = 48;
    let run = |mode: Mode| {
        let t = std::time::Instant::now();
        let g = rt
            .block_on(speculative_loop(
                &m,
                &prompt,
                max,
                &SamplerOptions::greedy(),
                &device,
                |_| ControlFlow::Continue(()),
                mode,
            ))
            .expect("generate");
        (g.ids, t.elapsed().as_secs_f64())
    };
    let _ = run(Mode::Off); // warm
    let (plain, t_plain) = run(Mode::Off);
    let _ = take_spec_stats();
    eprintln!("greedy: {:?}", tok.decode(&plain, true).unwrap_or_default());
    eprintln!("plain: {} tok in {:.2}s = {:.2} tok/s", plain.len(), t_plain, plain.len() as f64 / t_plain);
    for w in [2usize, 4, 6] {
        let (ids, t) = run(Mode::Fixed(w));
        let (drafted, kept) = take_spec_stats();
        assert_eq!(ids, plain, "window {w}: speculative greedy must equal plain greedy");
        eprintln!(
            "window {w}: {:.2} tok/s, speed-up {:.2}x, acceptance {kept}/{drafted} = {:.0}%",
            ids.len() as f64 / t,
            t_plain / t,
            100.0 * kept as f64 / drafted.max(1) as f64
        );
    }
    let (ids, t) = run(Mode::Auto);
    let (drafted, kept) = take_spec_stats();
    assert_eq!(ids, plain, "auto: speculative greedy must equal plain greedy");
    eprintln!("auto: {:.2} tok/s, speed-up {:.2}x, acceptance {kept}/{drafted}", ids.len() as f64 / t, t_plain / t);
}

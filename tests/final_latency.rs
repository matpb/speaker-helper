mod common;
use common::*;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const LIMIT_SECS: f64 = 2.0;
const FRAME_INTERVAL_MS: u64 = 500;

/// Feeds a meeting in 10 s frames at 20 times real time, closes stdin and times the wait for `final`.
fn measure(id: &str, model: &str, embed: &str, samples: &[f32]) -> (f64, usize, serde_json::Value) {
    let mut args = base_args(model);
    let n = args.iter().position(|a| *a == "--embeddings").unwrap();
    args[n + 1] = "true";
    args.extend(["--embed-model", embed]);
    let mut child = Command::new(bin()).args(&args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("spawn");
    let mut stdin = child.stdin.take().unwrap();
    let out = child.stdout.take().unwrap();
    let err = child.stderr.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for l in BufReader::new(out).lines().map_while(Result::ok) {
            if tx.send((Instant::now(), l)).is_err() {
                break;
            }
        }
    });
    let err_thread = std::thread::spawn(move || BufReader::new(err).lines().map_while(Result::ok).collect::<Vec<_>>());
    for chunk in samples.chunks(FRAME) {
        let mut bytes = (chunk.len() as u32).to_le_bytes().to_vec();
        bytes.extend(f32le(chunk));
        stdin.write_all(&bytes).expect("write frame");
        stdin.flush().unwrap();
        std::thread::sleep(Duration::from_millis(FRAME_INTERVAL_MS));
    }
    let closed = Instant::now();
    drop(stdin);
    let mut final_line = None;
    while let Ok((at, l)) = rx.recv_timeout(Duration::from_secs(120)) {
        let v: serde_json::Value = serde_json::from_str(&l).expect("JSON line");
        if v["type"] == "final" {
            final_line = Some((at, v));
            break;
        }
    }
    let (at, fin) = final_line.unwrap_or_else(|| panic!("{id}: no final line"));
    let secs = at.duration_since(closed).as_secs_f64();
    let _ = child.wait();
    let stderr = err_thread.join().unwrap();
    let line = stderr.iter().find(|l| l.contains("final pool vectors")).unwrap_or_else(|| panic!("{id}: no final diagnostic in {stderr:?}"));
    let recomputed: usize = line.split("recomputed=").nth(1).and_then(|s| s.trim().parse().ok()).expect("recomputed=<n>");
    (secs, recomputed, fin)
}

#[test]
fn final_arrives_within_two_seconds_with_the_reference_pool_vectors() {
    let (Some(model), Some(embed), Some(dir)) = (need("SH_MODEL"), need("SH_EMBED_MODEL"), need("SH_AMI_DIR")) else { return };
    let reference = ident_reference();
    let rows: Vec<serde_json::Value> = reference.as_ref().map(|r| r["rows"].as_array().unwrap().clone()).unwrap_or_default();
    for id in ["ES2004a", "EN2002a"] {
        let samples = read_wav(&dir.join(format!("{id}.wav")), None);
        let (secs, recomputed, fin) = measure(id, model.to_str().unwrap(), embed.to_str().unwrap(), &samples);
        println!("FINAL_LATENCY {id} secs={secs:.3} recomputed={recomputed}");
        assert!(secs < LIMIT_SECS, "{id}: final took {secs:.3} s");
        let vp = fin["voiceprints"].as_object().expect("final carries voiceprints");
        assert!(!vp.is_empty(), "{id}: no pool vectors");
        for (slot, item) in vp {
            let v = vector_of(item);
            let want = rows.iter().find(|r| {
                r["meeting"] == id && r["kind"] == "pool" && r["hyp"] == format!("speaker_{slot}") && (r["length"].as_f64().unwrap() - item["speech_secs"].as_f64().unwrap()).abs() < 2e-3
            });
            let r = want.unwrap_or_else(|| panic!("{id}: no reference pool row for slot {slot}"));
            let rv: Vec<f64> = r["vector"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let cos = cosine(&v, &rv);
            assert!(cos >= 0.999, "{id}: slot {slot} pool cosine {cos}");
        }
    }
}

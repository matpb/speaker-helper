mod common;
use common::*;
use serde_json::Value;
use std::collections::BTreeMap;

/// Metal numerics may differ from the Vulkan bake-off: SH_PARITY_TOL_PCT (set by scripts/check-macos.sh only)
/// replaces the 1 ms rule with a share of frames per slot.
fn tolerance_pct() -> Option<f64> {
    std::env::var("SH_PARITY_TOL_PCT").ok().and_then(|v| v.trim().parse().ok())
}

/// Worst per-slot share (percent) of 80 ms frames labelled differently, and the largest distance in seconds of a
/// turn of ours to the nearer boundary pair of an overlapping reference turn of the same slot.
fn frame_difference(got: &BTreeMap<u64, Vec<(f64, f64)>>, want: &BTreeMap<u64, Vec<(f64, f64)>>, secs: f64) -> (f64, f64) {
    let n = (secs / 0.08).ceil() as usize + 2;
    let mask = |t: &[(f64, f64)]| {
        let mut m = vec![false; n];
        for (a, b) in t {
            for f in (a / 0.08).round() as usize..((b / 0.08).round() as usize).min(n) {
                m[f] = true;
            }
        }
        m
    };
    let (mut share, mut boundary) = (0.0f64, 0.0f64);
    let slots: std::collections::BTreeSet<u64> = got.keys().chain(want.keys()).copied().collect();
    for slot in slots {
        let g = got.get(&slot).cloned().unwrap_or_default();
        let w = want.get(&slot).cloned().unwrap_or_default();
        let (mg, mw) = (mask(&g), mask(&w));
        let diff = mg.iter().zip(&mw).filter(|(a, b)| a != b).count();
        share = share.max(100.0 * diff as f64 / n as f64);
        for t in &g {
            // Boundaries of a turn that overlaps a reference turn of the same slot, against that turn's boundaries.
            for r in w.iter().filter(|r| r.0 < t.1 && t.0 < r.1) {
                boundary = boundary.max(((t.0 - r.0).abs()).min((t.1 - r.1).abs()));
            }
        }
    }
    (share, boundary)
}

#[test]
fn all_meetings_match_the_bakeoff_run() {
    let (Some(model), Some(dir), Some(refs)) = (need("SH_MODEL"), need("SH_AMI_DIR"), need("SH_REF_DIR")) else { return };
    let wavs = meetings(&dir);
    let mut worst = 0.0f64;
    let mut worst_share = 0.0f64;
    for wav in &wavs {
        let id = wav.file_stem().unwrap().to_str().unwrap().to_string();
        let samples = read_wav(wav, None);
        let frames = (samples.len() + FRAME - 1) / FRAME;
        let r = run(&base_args(model.to_str().unwrap()), encode_frames(&samples, FRAME));
        assert_eq!(r.code, Some(0), "{id}: stderr {}", r.stderr);
        let lines = r.json();
        assert_eq!(lines.len(), frames + 2, "{id}: hello + one step per frame + final");
        assert_eq!(lines[0]["type"], "hello");
        assert_eq!(lines.last().unwrap()["type"], "final");
        let mut pieces: Vec<Piece> = Vec::new();
        let mut last_end: BTreeMap<u64, f64> = BTreeMap::new();
        let mut consumed = 0usize;
        for (i, v) in lines.iter().enumerate().skip(1) {
            let is_final = i == lines.len() - 1;
            assert_eq!(v["type"], if is_final { "final" } else { "step" }, "{id} line {i}");
            if !is_final {
                consumed = (consumed + FRAME).min(samples.len());
            }
            let secs = v["received_secs"].as_f64().unwrap();
            assert!((secs - consumed as f64 / 16000.0).abs() < 1e-3, "{id} line {i}: received_secs {secs}");
            let mut prev_key = (-1.0f64, 0u64);
            for t in v["turns"].as_array().unwrap() {
                let (slot, start, end) = (t["slot"].as_u64().unwrap(), t["start"].as_f64().unwrap(), t["end"].as_f64().unwrap());
                assert!(end > start, "{id}: empty or reversed piece {t}");
                // The model labels the padded tail frame at finish, so a final piece may end one frame past the audio.
                let slack = if is_final { 0.08 } else { 1e-3 };
                assert!(end <= secs + slack, "{id}: piece {t} beyond received_secs {secs}");
                assert!((start, slot) >= prev_key, "{id}: pieces of one line not sorted by (start, slot)");
                prev_key = (start, slot);
                if let Some(prev) = last_end.get(&slot) {
                    assert!(start >= *prev - 1e-9, "{id}: slot {slot} piece {t} overlaps or repeats an earlier one");
                }
                last_end.insert(slot, end);
                pieces.push(Piece { slot, start, end });
            }
            assert!(v.get("voiceprints").is_none() && v.get("embeddings").is_none() || !matches!(v.get("voiceprints"), Some(Value::Object(_))));
        }
        let got = join_pieces(&pieces);
        let want = rttm_turns(&refs.join(format!("{id}.rttm")));
        if let Some(tol) = tolerance_pct() {
            let (share, boundary) = frame_difference(&got, &want, samples.len() as f64 / 16000.0);
            assert!(share <= tol, "{id}: {:.3}% of frames differ in the worst slot, limit {tol}%", share);
            let (turns_got, turns_want) = (got.values().map(Vec::len).sum::<usize>(), want.values().map(Vec::len).sum::<usize>());
            println!("PARITY {id} turns={turns_got} reference_turns={turns_want} worst_slot_frame_diff_pct={share:.3} max_overlap_boundary_ms={:.3} wall_s={:.1}", boundary * 1000.0, r.elapsed.as_secs_f64());
            worst = worst.max(boundary);
            worst_share = worst_share.max(share);
            continue;
        }
        let slots: std::collections::BTreeSet<u64> = got.keys().chain(want.keys()).copied().collect();
        let mut meeting_worst = 0.0f64;
        let mut total = 0usize;
        for slot in slots {
            let g = got.get(&slot).cloned().unwrap_or_default();
            let w = want.get(&slot).cloned().unwrap_or_default();
            assert_eq!(g.len(), w.len(), "{id} slot {slot}: {} turns, reference has {}", g.len(), w.len());
            total += g.len();
            for (a, b) in g.iter().zip(&w) {
                meeting_worst = meeting_worst.max((a.0 - b.0).abs()).max((a.1 - b.1).abs());
            }
        }
        assert!(meeting_worst <= 0.001 + 1e-9, "{id}: boundary differs by {:.3} ms", meeting_worst * 1000.0);
        println!("PARITY {id} turns={total} max_boundary_diff_ms={:.3} wall_s={:.1}", meeting_worst * 1000.0, r.elapsed.as_secs_f64());
        worst = worst.max(meeting_worst);
    }
    println!("PARITY_SUMMARY meetings={} max_overlap_boundary_ms={:.3} worst_slot_frame_diff_pct={worst_share:.3}", wavs.len(), worst * 1000.0);
}

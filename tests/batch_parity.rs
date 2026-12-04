mod common;
use common::*;
use serde_json::Value;
use std::collections::BTreeMap;

fn offline_args<'a>(model: &'a str, device: &'a str, input: Option<&'a str>) -> Vec<&'a str> {
    let mut a = vec!["--protocol", "1", "--diar-model", model, "--preset", "offline", "--device", device];
    if let Some(i) = input {
        a.extend(["--input", i]);
    }
    a
}

fn turns_of(result: &Value) -> BTreeMap<u64, Vec<(f64, f64)>> {
    let mut map: BTreeMap<u64, Vec<(f64, f64)>> = BTreeMap::new();
    for t in result["turns"].as_array().unwrap() {
        map.entry(t["slot"].as_u64().unwrap()).or_default().push((t["start"].as_f64().unwrap(), t["end"].as_f64().unwrap()));
    }
    map
}

fn check_result(id: &str, samples: usize, lines: &[Value], refs: &std::path::Path) -> f64 {
    assert_eq!(lines.len(), 2, "{id}: hello then result: {lines:?}");
    assert_eq!(lines[0]["type"], "hello");
    assert_eq!(lines[0]["preset"], "offline");
    assert_eq!(lines[1]["type"], "result");
    assert!(lines[1].get("voiceprints").is_none());
    let duration = lines[1]["duration"].as_f64().unwrap();
    assert!((duration - samples as f64 / 16000.0).abs() < 1e-3, "{id}: duration {duration}");
    let want = rttm_turns(&refs.join(format!("{id}.rttm")));
    let got = turns_of(&lines[1]);
    let (diff, total) = turn_diff(id, &got, &want);
    assert!(diff <= 0.001 + 1e-9, "{id}: boundary differs by {:.3} ms", diff * 1000.0);
    let speakers = lines[1]["speakers"].as_u64().unwrap() as usize;
    assert_eq!(speakers, got.values().filter(|v| !v.is_empty()).count(), "{id}: speakers");
    println!("BATCH {id} turns={total} speakers={speakers} max_boundary_diff_ms={:.3}", diff * 1000.0);
    diff
}

#[test]
fn all_meetings_match_the_bakeoff_offline_run() {
    let (Some(model), Some(dir), Some(refs)) = (need("SH_MODEL"), need("SH_AMI_DIR"), need("SH_OFFLINE_REF_DIR")) else { return };
    let model = model.to_str().unwrap().to_string();
    let wavs = wav_list(&dir);
    assert_eq!(wavs.len(), 16, "expected 16 meetings in SH_AMI_DIR");
    let tmp = std::env::temp_dir().join(format!("sh-batch-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut worst = 0.0f64;
    for wav in &wavs {
        let id = stem(wav);
        let samples = read_wav(wav, None);
        let raw = tmp.join(format!("{id}.f32"));
        std::fs::write(&raw, f32le(&samples)).unwrap();
        let r = run(&offline_args(&model, "auto", Some(raw.to_str().unwrap())), vec![]);
        assert_eq!(r.code, Some(0), "{id}: {} {:?}", r.stderr, r.lines.first());
        worst = worst.max(check_result(&id, samples.len(), &r.json(), &refs));
        let _ = std::fs::remove_file(&raw);
    }
    println!("BATCH_SUMMARY meetings={} max_boundary_diff_ms={:.3}", wavs.len(), worst * 1000.0);
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Frames (10 ms) where the two turn lists disagree about a slot, and the slot's frames in the reference.
fn frame_disagreement(got: &[(f64, f64)], want: &[(f64, f64)]) -> (usize, usize) {
    let n = want.iter().chain(got).map(|t| (t.1 * 100.0).round() as usize).max().unwrap_or(0) + 1;
    let mask = |v: &[(f64, f64)]| {
        let mut m = vec![false; n];
        for (s, e) in v {
            for f in (s * 100.0).round() as usize..(e * 100.0).round() as usize {
                m[f] = true;
            }
        }
        m
    };
    let (a, b) = (mask(got), mask(want));
    (a.iter().zip(&b).filter(|(x, y)| x != y).count(), b.iter().filter(|x| **x).count())
}

#[test]
fn one_meeting_on_cpu_through_stdin() {
    let (Some(model), Some(dir), Some(refs)) = (need("SH_MODEL"), need("SH_AMI_DIR"), need("SH_OFFLINE_REF_DIR")) else { return };
    let samples = read_wav(&dir.join("ES2004a.wav"), None);
    let r = run(&offline_args(model.to_str().unwrap(), "cpu", None), f32le(&samples));
    assert_eq!(r.code, Some(0), "{} {:?}", r.stderr, r.lines.first());
    let lines = r.json();
    assert_eq!(lines.len(), 2, "{:?}", lines);
    assert_eq!(lines[0]["device"], "cpu");
    assert_eq!(lines[0]["vram_mib"], 0);
    assert_eq!(lines[1]["type"], "result");
    // The CPU computes slightly different probabilities than the GPU the reference was made on:
    // same slots, and under 2 % of each slot's frames labelled differently.
    let want = rttm_turns(&refs.join("ES2004a.rttm"));
    let got = turns_of(&lines[1]);
    assert_eq!(got.keys().collect::<Vec<_>>(), want.keys().collect::<Vec<_>>());
    let mut worst = 0.0f64;
    for (slot, w) in &want {
        let (differ, total) = frame_disagreement(&got[slot], w);
        let pct = differ as f64 / total as f64 * 100.0;
        assert!(pct < 2.0, "slot {slot}: {pct:.2} % of frames differ from the GPU reference");
        worst = worst.max(pct);
    }
    println!("BATCH_CPU ES2004a worst_slot_frame_disagreement_pct={worst:.2} wall_s={:.1}", r.elapsed.as_secs_f64());
}

#[test]
fn batch_with_voiceprints_matches_embed() {
    let (Some(model), Some(embed), Some(dir)) = (need("SH_MODEL"), need("SH_EMBED_MODEL"), need("SH_AMI_DIR")) else { return };
    let samples = read_wav(&dir.join("ES2004a.wav"), Some(600));
    let mut args = offline_args(model.to_str().unwrap(), "auto", None);
    args.extend(["--embeddings", "true", "--embed-model", embed.to_str().unwrap()]);
    let r = run(&args, f32le(&samples));
    assert_eq!(r.code, Some(0), "{} {:?}", r.stderr, r.lines.first());
    let lines = r.json();
    assert_eq!(lines[0]["embeddings"], true);
    let vp = lines[1]["voiceprints"].as_object().expect("voiceprints");
    assert!(!vp.is_empty());
    for item in vp.values() {
        assert_eq!(vector_of(item).len(), 192);
    }
    println!("BATCH voiceprints slots={}", vp.len());
}

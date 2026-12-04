mod common;
use common::*;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug)]
struct Piece {
    slot: u64,
    start: f64,
    end: f64,
}

fn reference(path: &Path) -> BTreeMap<u64, Vec<(f64, f64)>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut map: BTreeMap<u64, Vec<(f64, f64)>> = BTreeMap::new();
    for line in text.lines().filter(|l| l.starts_with("SPEAKER")) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let start: f64 = f[3].parse().unwrap();
        let dur: f64 = f[4].parse().unwrap();
        let slot: u64 = f[7].trim_start_matches("speaker_").parse().unwrap();
        map.entry(slot).or_default().push((start, start + dur));
    }
    for v in map.values_mut() {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    map
}

fn join(pieces: &[Piece]) -> BTreeMap<u64, Vec<(f64, f64)>> {
    let mut map: BTreeMap<u64, Vec<(f64, f64)>> = BTreeMap::new();
    for p in pieces {
        let v = map.entry(p.slot).or_default();
        match v.last_mut() {
            Some(last) if (last.1 - p.start).abs() < 1e-9 => last.1 = p.end,
            _ => v.push((p.start, p.end)),
        }
    }
    map
}

#[test]
fn all_meetings_match_the_bakeoff_run() {
    let (Some(model), Some(dir), Some(refs)) = (need("SH_MODEL"), need("SH_AMI_DIR"), need("SH_REF_DIR")) else { return };
    let mut wavs: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().map_or(false, |e| e == "wav")).collect();
    wavs.sort();
    assert_eq!(wavs.len(), 16, "expected 16 meetings in SH_AMI_DIR");
    let mut worst = 0.0f64;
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
        let got = join(&pieces);
        let want = reference(&refs.join(format!("{id}.rttm")));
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
    println!("PARITY_SUMMARY meetings={} max_boundary_diff_ms={:.3}", wavs.len(), worst * 1000.0);
}

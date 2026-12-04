mod common;
use common::*;
use serde_json::Value;

fn embed_args<'a>(embed: &'a str, turns: &'a str, input: Option<&'a str>) -> Vec<&'a str> {
    let mut a = vec!["embed", "--protocol", "1", "--embed-model", embed, "--turns", turns];
    if let Some(i) = input {
        a.extend(["--input", i]);
    }
    a
}

fn check_meeting(id: &str, model: &str, embed: &str, wav: &std::path::Path, via_stdin: bool) {
    let samples = read_wav(wav, None);
    let mut args = base_args(model);
    let n = args.iter().position(|a| *a == "--embeddings").unwrap();
    args[n + 1] = "true";
    args.extend(["--embed-model", embed]);
    let r = run(&args, encode_frames(&samples, FRAME));
    assert_eq!(r.code, Some(0), "{id}: {}", r.stderr);
    let lines = r.json();
    let fin = lines.last().unwrap().clone();
    let joined = join_pieces(&pieces_of(&lines));
    let list: Vec<Value> = joined
        .iter()
        .flat_map(|(slot, v)| v.iter().map(move |(s, e)| serde_json::json!({"slot": slot, "start": s, "end": e})))
        .collect();

    let dir = std::env::temp_dir().join(format!("sh-embed-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let turns = dir.join("turns.json");
    let audio = dir.join("audio.f32");
    std::fs::write(&turns, serde_json::to_vec(&list).unwrap()).unwrap();
    std::fs::write(&audio, f32le(&samples)).unwrap();
    let (t, a) = (turns.to_str().unwrap(), audio.to_str().unwrap());
    let r = if via_stdin { run(&embed_args(embed, t, None), f32le(&samples)) } else { run(&embed_args(embed, t, Some(a)), vec![]) };
    assert_eq!(r.code, Some(0), "{id}: {} {:?}", r.stderr, r.lines);
    let out = r.json();
    assert_eq!(out.len(), 2, "{id}: hello then result: {:?}", r.lines);
    assert_eq!(out[0]["type"], "hello");
    assert_eq!(out[0]["preset"], "embed");
    assert_eq!(out[0]["protocol"], 1);
    assert_eq!(out[0]["embeddings"], true);
    assert_eq!(out[1]["type"], "result");
    let want = fin["voiceprints"].as_object().expect("final voiceprints");
    let got = out[1]["voiceprints"].as_object().expect("result voiceprints");
    assert_eq!(want.keys().collect::<Vec<_>>(), got.keys().collect::<Vec<_>>(), "{id}: slots differ");
    let mut min = 1.0f64;
    for (slot, item) in got {
        assert_eq!(vector_of(item).len(), 192);
        let cos = cosine(&vector_of(item), &vector_of(&want[slot]));
        assert!(cos >= 0.999, "{id} slot {slot}: cosine {cos}");
        assert!((item["speech_secs"].as_f64().unwrap() - want[slot]["speech_secs"].as_f64().unwrap()).abs() < 2e-3);
        min = min.min(cos);
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("EMBED_CMD {id} slots={} min_cosine={min:.6} via={}", got.len(), if via_stdin { "stdin" } else { "input" });
}

#[test]
fn embed_matches_the_final_vectors_of_the_streaming_run() {
    let (Some(model), Some(embed), Some(dir)) = (need("SH_MODEL"), need("SH_EMBED_MODEL"), need("SH_AMI_DIR")) else { return };
    let (model, embed) = (model.to_str().unwrap().to_string(), embed.to_str().unwrap().to_string());
    check_meeting("ES2004a", &model, &embed, &dir.join("ES2004a.wav"), false);
    check_meeting("EN2002a", &model, &embed, &dir.join("EN2002a.wav"), true);
}

#[test]
fn a_slot_without_single_talker_audio_is_absent() {
    let Some(embed) = need("SH_EMBED_MODEL") else { return };
    let dir = std::env::temp_dir().join(format!("sh-embed-absent-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let turns = dir.join("turns.json");
    // Slot 1 only ever overlaps slot 0; slot 0 has 3 s of its own speech.
    std::fs::write(&turns, br#"[{"slot":0,"start":0.0,"end":3.0},{"slot":1,"start":3.0,"end":3.2},{"slot":0,"start":3.0,"end":3.2}]"#).unwrap();
    let samples: Vec<f32> = (0..16000 * 4).map(|i| ((i as f32) * 0.05).sin() * 0.3).collect();
    let r = run(&embed_args(embed.to_str().unwrap(), turns.to_str().unwrap(), None), f32le(&samples));
    assert_eq!(r.code, Some(0), "{:?} {}", r.lines, r.stderr);
    let out = r.json();
    let vp = out[1]["voiceprints"].as_object().unwrap();
    assert!(vp.contains_key("0") && !vp.contains_key("1"), "{vp:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

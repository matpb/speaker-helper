mod common;
use common::*;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Mutex;

const POOL_LENGTH_SLACK_SECS: f64 = 3.0;
const REACH_SLACK_SECS: f64 = 1.0;
/// Live-run floor with SH_PARITY_TOL_PCT: Metal turns shift the audio a checkpoint is cut from; the embed stage
/// itself is held to 0.999 on the bake-off's turns by embed_stage_matches_the_bakeoff_pool_vectors_on_the_bakeoff_turns.
const LIVE_COSINE_FLOOR: f64 = 0.98;
const MISSING_ROWS_PCT: usize = 5;

fn tolerant() -> bool {
    std::env::var("SH_PARITY_TOL_PCT").is_ok()
}

struct Row {
    meeting: String,
    hyp: String,
    kind: String,
    length: f64,
    t_reached: f64,
    vector: Vec<f64>,
}

#[derive(Default)]
struct Stats {
    matched: usize,
    missing: Vec<String>,
    min_cos: BTreeMap<String, f64>,
    worst_norm: f64,
    worst_boundary: f64,
    both_runtimes: usize,
}

fn rows_of(reference: &Value) -> Vec<Row> {
    reference["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Row {
            meeting: r["meeting"].as_str().unwrap().to_string(),
            hyp: r["hyp"].as_str().unwrap().to_string(),
            kind: r["kind"].as_str().unwrap().to_string(),
            length: r["length"].as_f64().unwrap(),
            t_reached: r["t_reached"].as_f64().unwrap(),
            vector: r["vector"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect(),
        })
        .collect()
}

fn check_vector(id: &str, v: &Value, st: &mut Stats) -> Vec<f64> {
    let vec = vector_of(v);
    assert_eq!(vec.len(), 192, "{id}: vector is not 192 floats");
    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() <= 1e-4, "{id}: L2 norm {norm}");
    st.worst_norm = st.worst_norm.max((norm - 1.0).abs());
    vec
}

fn one_meeting(id: &str, samples: &[f32], model: &str, embed: &str, refs: &std::path::Path, rows: &[Row], total: &Mutex<Stats>) {
    let mut args = base_args(model);
    let n = args.iter().position(|a| *a == "--embeddings").unwrap();
    args[n + 1] = "true";
    args.extend(["--embed-model", embed]);
    let mut live = spawn_live(&args);
    let pid = live.child.id();
    let mut lines = vec![live.line()];
    assert_eq!(lines[0]["type"], "hello");
    assert_eq!(lines[0]["embeddings"], true);
    let mut both = false;
    let n_frames = samples.chunks(FRAME).count();
    for (i, chunk) in samples.chunks(FRAME).enumerate() {
        live.send_audio(chunk);
        lines.push(live.line());
        // A live host sends a frame every 10 s; here the last frames are paced so that vectors still being
        // computed reach a step line before `final` (the helper drops checkpoints it never got to send).
        if i + 8 >= n_frames {
            std::thread::sleep(std::time::Duration::from_millis(1500));
        }
        if !both {
            let maps = maps_of(pid);
            both = has_lib(&maps, "libonnxruntime") && has_lib(&maps, "libnemo_speech_asr_c");
        }
    }
    lines.extend(live.close());
    let mut st = Stats::default();
    assert!(both, "{id}: ONNX Runtime and NeMo-Speech.cpp were not both mapped");
    st.both_runtimes = 1;
    assert_eq!(lines.last().unwrap()["type"], "final", "{id}");

    // Exact turns are statement 2; with SH_PARITY_TOL_PCT (macOS only) the reference rows are matched with slack.
    let tol = tolerant();
    if !tol {
        let got = join_pieces(&pieces_of(&lines));
        let (diff, _) = turn_diff(id, &got, &rttm_turns(&refs.join(format!("{id}.rttm"))));
        assert!(diff <= 0.001 + 1e-9, "{id}: boundary differs by {:.3} ms", diff * 1000.0);
        st.worst_boundary = diff;
    }
    let (len_slack, reach_slack) = if tol { (POOL_LENGTH_SLACK_SECS, REACH_SLACK_SECS) } else { (2e-3, 1e-9) };

    let mine: Vec<&Row> = rows.iter().filter(|r| r.meeting == id).collect();
    let mut seen: Vec<(u64, f64)> = Vec::new();
    for v in lines.iter().skip(1) {
        let Some(vp) = v.get("voiceprints") else { continue };
        let received = v["received_secs"].as_f64().unwrap();
        let is_final = v["type"] == "final";
        for (slot, item) in vp.as_object().expect("voiceprints is an object") {
            let slot: u64 = slot.parse().expect("slot key is a number");
            let secs = item["speech_secs"].as_f64().unwrap();
            let vec = check_vector(id, item, &mut st);
            let kind = if is_final { "pool" } else { "first" };
            let hyp = format!("speaker_{slot}");
            let Some(r) = mine.iter().find(|r| r.kind == kind && r.hyp == hyp && (r.length - secs).abs() < if kind == "pool" { len_slack } else { 2e-3 }) else {
                panic!("{id}: no reference row for {kind} slot {slot} length {secs}")
            };
            let cos = cosine(&vec, &r.vector);
            if tol && cos < 0.999 {
                println!("VOICEPRINT_LOW {id} slot {slot} {kind} {secs} s cosine {cos:.6}");
                assert!(cos >= LIVE_COSINE_FLOOR, "{id}: slot {slot} {kind} {secs} s cosine {cos}");
            } else {
                assert!(cos >= 0.999, "{id}: slot {slot} {kind} {secs} s cosine {cos}");
            }
            let label = if is_final { "pool".to_string() } else { format!("{}", r.length) };
            let e = st.min_cos.entry(label).or_insert(1.0);
            *e = e.min(cos);
            st.matched += 1;
            if !is_final {
                assert!(received + reach_slack >= r.t_reached, "{id}: slot {slot} {secs} s vector in a step at {received} s, reached at {}", r.t_reached);
                assert!(!seen.contains(&(slot, r.length)), "{id}: slot {slot} {secs} s sent twice");
                seen.push((slot, r.length));
            }
        }
    }
    let fin = lines.last().unwrap();
    for r in &mine {
        let slot: u64 = r.hyp.trim_start_matches("speaker_").parse().unwrap();
        let found = if r.kind == "pool" {
            fin["voiceprints"][slot.to_string()]["speech_secs"].as_f64().map_or(false, |s| (s - r.length).abs() < len_slack)
        } else {
            seen.contains(&(slot, r.length))
        };
        if !found {
            st.missing.push(format!("{id} {} {} {}", r.hyp, r.kind, r.length));
        }
    }
    println!("VOICEPRINT {id} matched={} missing={}", st.matched, st.missing.len());
    let mut all = total.lock().unwrap();
    all.matched += st.matched;
    all.missing.extend(st.missing);
    for (k, v) in st.min_cos {
        let e = all.min_cos.entry(k).or_insert(1.0);
        *e = e.min(v);
    }
    all.worst_norm = all.worst_norm.max(st.worst_norm);
    all.worst_boundary = all.worst_boundary.max(st.worst_boundary);
    all.both_runtimes += st.both_runtimes;
}

#[test]
fn all_meetings_match_the_bakeoff_voiceprints() {
    let (Some(model), Some(embed), Some(dir), Some(refs)) = (need("SH_MODEL"), need("SH_EMBED_MODEL"), need("SH_AMI_DIR"), need("SH_REF_DIR")) else { return };
    let Some(reference) = ident_reference() else { return };
    let rows = rows_of(&reference);
    let wavs = meetings(&dir);
    let total = Mutex::new(Stats::default());
    let queue = Mutex::new(wavs.clone());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let Some(wav) = queue.lock().unwrap().pop() else { break };
                let id = stem(&wav);
                let samples = read_wav(&wav, None);
                one_meeting(&id, &samples, model.to_str().unwrap(), embed.to_str().unwrap(), &refs, &rows, &total);
            });
        }
    });
    let t = total.into_inner().unwrap();
    let wanted = rows.len();
    let min: Vec<String> = t.min_cos.iter().map(|(k, v)| format!("{k}={v:.9}")).collect();
    println!(
        "VOICEPRINT_SUMMARY meetings={} reference_rows={wanted} matched={} missing={} min_cosine[{}] max_norm_error={:.2e} max_boundary_diff_ms={:.3} runs_with_both_runtimes={}",
        wavs.len(),
        t.matched,
        t.missing.len(),
        min.join(" "),
        t.worst_norm,
        t.worst_boundary * 1000.0,
        t.both_runtimes
    );
    if tolerant() {
        for m in &t.missing {
            println!("VOICEPRINT_MISSING {m}");
        }
        assert!(t.missing.len() * 100 <= wanted * MISSING_ROWS_PCT, "reference rows with no helper vector: {:?}", t.missing);
    } else {
        assert!(t.missing.is_empty(), "reference rows with no helper vector: {:?}", t.missing);
        assert_eq!(t.matched, wanted, "every reference row matched exactly once");
    }
    assert_eq!(t.both_runtimes, wavs.len());
}

/// Isolates the voiceprint stage from the diarizer: the bake-off's own turns go through `embed`, and each
/// vector must match the bake-off's pool vector. Runs only with SH_PARITY_TOL_PCT, where the live run's turns may differ.
#[test]
fn embed_stage_matches_the_bakeoff_pool_vectors_on_the_bakeoff_turns() {
    if !tolerant() {
        return;
    }
    let (Some(embed), Some(dir), Some(refs)) = (need("SH_EMBED_MODEL"), need("SH_AMI_DIR"), need("SH_REF_DIR")) else { return };
    let Some(reference) = ident_reference() else { return };
    let rows = rows_of(&reference);
    let mut min = 1.0f64;
    let mut n = 0;
    for wav in meetings(&dir) {
        let id = stem(&wav);
        let samples = read_wav(&wav, None);
        let list: Vec<Value> = rttm_turns(&refs.join(format!("{id}.rttm")))
            .iter()
            .flat_map(|(slot, v)| v.iter().map(move |(s, e)| serde_json::json!({"slot": slot, "start": s, "end": e})))
            .collect();
        let turns = std::env::temp_dir().join(format!("sh-vp-turns-{}-{id}.json", std::process::id()));
        std::fs::write(&turns, serde_json::to_vec(&list).unwrap()).unwrap();
        let r = run(&["embed", "--protocol", "1", "--embed-model", embed.to_str().unwrap(), "--turns", turns.to_str().unwrap()], f32le(&samples));
        let _ = std::fs::remove_file(&turns);
        assert_eq!(r.code, Some(0), "{id}: {} {:?}", r.stderr, r.lines);
        let out = r.json();
        for (slot, item) in out[1]["voiceprints"].as_object().unwrap() {
            let hyp = format!("speaker_{slot}");
            let secs = item["speech_secs"].as_f64().unwrap();
            let row = rows.iter().find(|x| x.meeting == id && x.kind == "pool" && x.hyp == hyp).unwrap_or_else(|| panic!("{id}: no pool row for {hyp}"));
            assert!((row.length - secs).abs() < 2e-3, "{id} {hyp}: {secs} s of speech, reference {}", row.length);
            let cos = cosine(&vector_of(item), &row.vector);
            assert!(cos >= 0.999, "{id} {hyp}: cosine {cos}");
            min = min.min(cos);
            n += 1;
        }
    }
    println!("EMBED_STAGE vectors={n} min_cosine={min:.9}");
}

mod common;
use common::*;
use serde_json::Value;

const SECS: usize = 300;
const SWITCH_AFTER: usize = 15;
const PACE_MS: u64 = 400;

fn turns_only(lines: &[Value]) -> Vec<(String, f64, Vec<(u64, f64, f64)>)> {
    lines
        .iter()
        .filter(|v| v["type"] == "step" || v["type"] == "final")
        .map(|v| {
            let t = v["turns"].as_array().unwrap().iter().map(|t| (t["slot"].as_u64().unwrap(), t["start"].as_f64().unwrap(), t["end"].as_f64().unwrap())).collect();
            (v["type"].as_str().unwrap().to_string(), v["received_secs"].as_f64().unwrap(), t)
        })
        .collect()
}

fn vectors(lines: &[Value]) -> Vec<(usize, u64, f64, Vec<f64>)> {
    let mut out = Vec::new();
    for (i, v) in lines.iter().enumerate() {
        if let Some(vp) = v.get("voiceprints") {
            for (slot, item) in vp.as_object().unwrap() {
                out.push((i, slot.parse().unwrap(), item["speech_secs"].as_f64().unwrap(), vector_of(item)));
            }
        }
    }
    out
}

#[test]
fn no_voiceprint_before_the_switch_and_the_switch_works() {
    let (Some(model), Some(embed), Some(dir)) = (need("SH_MODEL"), need("SH_EMBED_MODEL"), need("SH_AMI_DIR")) else { return };
    let (model, embed) = (model.to_str().unwrap().to_string(), embed.to_str().unwrap().to_string());
    let samples = read_wav(&dir.join("ES2004a.wav"), Some(SECS));
    let frames: Vec<&[f32]> = samples.chunks(FRAME).collect();

    // Run A: embeddings off, never switched. Statement 10: no voiceprints, ONNX Runtime never mapped.
    let mut a_args = base_args(&model);
    a_args.extend(["--embed-model", &embed]);
    let mut live = spawn_live(&a_args);
    let pid = live.child.id();
    let mut a = vec![live.line()];
    assert_eq!(a[0]["embeddings"], false);
    for f in &frames {
        live.send_audio(f);
        a.push(live.line());
        assert!(!has_lib(&maps_of(pid), "libonnxruntime"), "ONNX Runtime mapped with embeddings off");
    }
    a.extend(live.close());
    assert!(a.iter().all(|v| v.get("voiceprints").is_none() && v.get("embeddings").is_none() || v["type"] == "hello"), "a line carries voiceprints");

    // Run C: embeddings on from the start, the reference for the vectors.
    let mut c_args = base_args(&model);
    let n = c_args.iter().position(|a| *a == "--embeddings").unwrap();
    c_args[n + 1] = "true";
    c_args.extend(["--embed-model", &embed]);
    let c = lockstep_paced(&c_args, &samples, PACE_MS);
    let c_vectors = vectors(&c);
    assert!(!c_vectors.is_empty());

    // Run B: switched on after SWITCH_AFTER frames, off again two frames before the end.
    let mut live = spawn_live(&a_args);
    let pid = live.child.id();
    let mut b = vec![live.line()];
    let mut switch_line = 0;
    for (i, f) in frames.iter().enumerate() {
        if i == SWITCH_AFTER {
            assert!(!has_lib(&maps_of(pid), "libonnxruntime"), "mapped before the switch");
            live.send_control("{\"embeddings\":true}");
            let reply = live.line();
            assert_eq!(reply["type"], "step");
            assert_eq!(reply["embeddings"], true, "{reply}");
            assert_eq!(reply["turns"].as_array().unwrap().len(), 0);
            assert!(has_lib(&maps_of(pid), "libonnxruntime"), "not mapped after the switch");
            switch_line = b.len();
            b.push(reply);
        }
        if i == frames.len() - 3 {
            live.send_control("{\"embeddings\":false}");
            let reply = live.line();
            assert_eq!(reply["embeddings"], false, "{reply}");
            assert!(reply.get("warning").is_none());
            b.push(reply);
        }
        live.send_audio(f);
        b.push(live.line());
        std::thread::sleep(std::time::Duration::from_millis(PACE_MS));
    }
    b.extend(live.close());

    // Turns of B equal A's, line by line, apart from the two control replies.
    let b_steps: Vec<Value> = b.iter().filter(|v| !(v["type"] == "step" && v.get("embeddings").is_some())).cloned().collect();
    assert_eq!(turns_only(&a), turns_only(&b_steps), "the switch changed the turns");

    // Vectors: none before the switch, none after the switch-off, first per slot is the largest reached.
    let bv = vectors(&b);
    assert!(!bv.is_empty(), "no vectors after the switch");
    let off_line = b.iter().position(|v| v["type"] == "step" && v["embeddings"] == false).unwrap();
    assert!(bv.iter().all(|(i, ..)| *i > switch_line && *i < off_line), "vector outside the on window");
    let switch_secs = b[switch_line]["received_secs"].as_f64().unwrap();
    let mut slots: Vec<u64> = bv.iter().map(|v| v.1).collect();
    slots.sort();
    slots.dedup();
    for slot in slots {
        let mine: Vec<&(usize, u64, f64, Vec<f64>)> = bv.iter().filter(|v| v.1 == slot).collect();
        let secs: Vec<f64> = mine.iter().map(|v| v.2).collect();
        assert!(secs.windows(2).all(|w| w[0] < w[1]), "slot {slot}: checkpoints not increasing {secs:?}");
        // C sent this slot's vector of that length in a step no later than the switch, so it was reached by then.
        let reached_by_switch = c_vectors.iter().filter(|(i, s, ..)| *s == slot && c[*i]["received_secs"].as_f64().unwrap() <= switch_secs).map(|v| v.2).fold(0.0, f64::max);
        assert!(mine[0].2 >= reached_by_switch, "slot {slot}: first vector {} s, expected at least {reached_by_switch}", mine[0].2);
        for v in &mine {
            let reference = c_vectors.iter().find(|r| r.1 == slot && (r.2 - v.2).abs() < 1e-6).unwrap_or_else(|| panic!("run C has no slot {slot} {} s vector", v.2));
            let cos = cosine(&v.3, &reference.3);
            assert!(cos >= 0.999, "slot {slot} {} s cosine {cos}", v.2);
        }
        println!("SWITCH slot {slot} first={} s vectors={:?}", mine[0].2, secs);
    }
    println!("SWITCH ok lines_a={} lines_b={} vectors_b={}", a.len(), b.len(), bv.len());
}

#[test]
fn control_frame_without_embed_model_warns_and_the_run_goes_on() {
    let (Some(model), Some(dir)) = (need("SH_MODEL"), need("SH_AMI_DIR")) else { return };
    let samples = read_wav(&dir.join("ES2004a.wav"), Some(20));
    let mut live = spawn_live(&base_args(model.to_str().unwrap()));
    let hello = live.line();
    assert_eq!(hello["embeddings"], false);
    live.send_audio(&samples[..FRAME]);
    assert_eq!(live.line()["type"], "step");
    live.send_control("{\"embeddings\":true}");
    let reply = live.line();
    assert_eq!(reply["warning"], "voiceprint_model_not_installed", "{reply}");
    assert_eq!(reply["embeddings"], false);
    live.send_audio(&samples[FRAME..]);
    assert_eq!(live.line()["type"], "step");
    let rest = live.close();
    assert_eq!(rest.last().unwrap()["type"], "final");
    println!("SWITCH warning case ok");
}

#[test]
fn unloadable_voiceprint_model_at_the_switch_warns_and_the_run_goes_on() {
    let (Some(model), Some(dir)) = (need("SH_MODEL"), need("SH_AMI_DIR")) else { return };
    let junk = std::env::temp_dir().join(format!("sh-switch-junk-{}.onnx", std::process::id()));
    std::fs::write(&junk, b"this is not an onnx file").unwrap();
    let samples = read_wav(&dir.join("ES2004a.wav"), Some(30));
    let mut args = base_args(model.to_str().unwrap());
    args.extend(["--embed-model", junk.to_str().unwrap()]);
    let mut live = spawn_live(&args);
    assert_eq!(live.line()["embeddings"], false);
    live.send_audio(&samples[..FRAME]);
    assert_eq!(live.line()["type"], "step");
    for _ in 0..2 {
        live.send_control("{\"embeddings\":true}");
        let reply = live.line();
        assert_eq!(reply["type"], "step", "{reply}");
        assert_eq!(reply["embeddings"], false);
        assert_eq!(reply["warning"], "voiceprint_model_unavailable");
        assert_eq!(reply["turns"].as_array().unwrap().len(), 0);
    }
    live.send_audio(&samples[FRAME..2 * FRAME]);
    let step = live.line();
    assert_eq!(step["type"], "step");
    assert!(step.get("warning").is_none() && step.get("voiceprints").is_none());
    let rest = live.close();
    assert_eq!(rest.last().unwrap()["type"], "final");
    assert_eq!(live.child.wait().unwrap().code(), Some(0));
    let _ = std::fs::remove_file(junk);
    println!("SWITCH junk model warning case ok");
}

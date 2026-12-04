mod common;
use common::*;

const NOMODEL: &str = "/nonexistent/model.gguf";

fn expect(args: &[&str], stdin: Vec<u8>, exit: i32, code: &str) -> Run {
    let r = run(args, stdin);
    assert_eq!(r.code, Some(exit), "args {args:?}: lines {:?} stderr {}", r.lines, r.stderr);
    assert_eq!(r.last_error_code().as_deref(), Some(code), "args {args:?}: lines {:?}", r.lines);
    r
}

fn has_gpu() -> bool {
    let r = run(&["--protocol", "1", "--diar-model", NOMODEL, "--device", "auto"], vec![]);
    r.last_error_code().as_deref() == Some("model_unavailable")
}

#[test]
fn unknown_protocol() {
    let r = expect(&["--protocol", "2", "--diar-model", NOMODEL], vec![], 2, "version_mismatch");
    assert_eq!(r.lines.len(), 1);
}

#[test]
fn protocol_is_required() {
    expect(&["--diar-model", NOMODEL], vec![], 2, "usage");
}

#[test]
fn unknown_flag() {
    let r = expect(&["--protocol", "1", "--diar-model", NOMODEL, "--frobnicate", "1"], vec![], 2, "usage");
    assert_eq!(r.lines.len(), 1);
}

#[test]
fn bad_flag_values() {
    expect(&["--protocol", "1", "--diar-model", NOMODEL, "--lease-secs", "soon"], vec![], 2, "usage");
    expect(&["--protocol", "1", "--diar-model", NOMODEL, "--reserve-mib"], vec![], 2, "usage");
    expect(&["--protocol", "1", "--diar-model", NOMODEL, "--preset", "turbo"], vec![], 2, "usage");
}

#[test]
fn device_that_matches_nothing() {
    let r = expect(&["--protocol", "1", "--diar-model", NOMODEL, "--device", "No Such Card"], vec![], 2, "device_not_found");
    assert_eq!(r.lines.len(), 1);
    expect(&["--protocol", "1", "--diar-model", NOMODEL, "--device", "pci:ffff:ff:ff.f"], vec![], 2, "device_not_found");
}

#[test]
fn not_supported_in_this_milestone() {
    expect(&["--protocol", "1", "--diar-model", NOMODEL, "--preset", "offline"], vec![], 2, "not_supported");
    expect(&["--protocol", "1", "--diar-model", NOMODEL, "--embeddings", "true"], vec![], 2, "not_supported");
    expect(&["--protocol", "1", "--diar-model", NOMODEL, "--embed-model", "x.onnx"], vec![], 2, "not_supported");
}

#[test]
fn streaming_on_cpu_is_refused() {
    let r = expect(&["--protocol", "1", "--diar-model", NOMODEL, "--device", "cpu"], vec![], 2, "not_supported");
    assert!(r.lines[0].contains("too slow for live"));
}

#[test]
fn admission_refused_exits_three() {
    if !has_gpu() {
        println!("skipped: no discrete GPU");
        return;
    }
    let r = expect(&["--protocol", "1", "--diar-model", NOMODEL, "--device", "auto", "--reserve-mib", "100000000"], vec![], 3, "no_capacity");
    assert_eq!(r.lines.len(), 1);
}

#[test]
fn missing_model_exits_four() {
    if !has_gpu() {
        println!("skipped: no discrete GPU");
        return;
    }
    let r = expect(&["--protocol", "1", "--diar-model", NOMODEL, "--device", "auto"], vec![], 4, "model_unavailable");
    assert_eq!(r.lines.len(), 1);
}

#[test]
fn unloadable_model_exits_four() {
    if !has_gpu() {
        println!("skipped: no discrete GPU");
        return;
    }
    let path = std::env::temp_dir().join(format!("sh-junk-{}.gguf", std::process::id()));
    std::fs::write(&path, b"this is not a gguf file").unwrap();
    let r = expect(&["--protocol", "1", "--diar-model", path.to_str().unwrap(), "--device", "auto"], vec![], 4, "model_unavailable");
    assert_eq!(r.lines.len(), 1);
    let _ = std::fs::remove_file(path);
}

fn after_hello(model: &str, stdin: Vec<u8>, message_part: &str) {
    let r = expect(&base_args(model), stdin, 2, "protocol");
    assert_eq!(r.json()[0]["type"], "hello", "{:?}", r.lines);
    assert!(r.lines.last().unwrap().contains(message_part), "{:?}", r.lines);
}

#[test]
fn zero_sample_count() {
    let Some(m) = need("SH_MODEL") else { return };
    after_hello(m.to_str().unwrap(), 0u32.to_le_bytes().to_vec(), "frame sample count 0");
}

#[test]
fn count_above_the_limit() {
    let Some(m) = need("SH_MODEL") else { return };
    after_hello(m.to_str().unwrap(), 160_001u32.to_le_bytes().to_vec(), "160001");
}

#[test]
fn frame_cut_short_by_eof() {
    let Some(m) = need("SH_MODEL") else { return };
    let mut b = 1000u32.to_le_bytes().to_vec();
    b.extend(vec![0u8; 1000]);
    after_hello(m.to_str().unwrap(), b, "ended inside a frame");
}

#[test]
fn bad_control_frame() {
    let Some(m) = need("SH_MODEL") else { return };
    let mut b = 0xFFFF_FFFFu32.to_le_bytes().to_vec();
    let body = br#"{"embeddings":true,"x":1}"#;
    b.extend((body.len() as u32).to_le_bytes());
    b.extend(body);
    after_hello(m.to_str().unwrap(), b, "bad control frame");
}

#[test]
fn control_frame_without_voiceprint_model_is_answered() {
    let Some(m) = need("SH_MODEL") else { return };
    let mut b = 0xFFFF_FFFFu32.to_le_bytes().to_vec();
    let body = br#"{"embeddings":true}"#;
    b.extend((body.len() as u32).to_le_bytes());
    b.extend(body);
    let r = run(&base_args(m.to_str().unwrap()), b);
    assert_eq!(r.code, Some(0), "{:?}", r.lines);
    let v = r.json();
    assert_eq!(v[1]["type"], "step");
    assert_eq!(v[1]["warning"], "voiceprint_model_not_installed");
    assert_eq!(v[1]["embeddings"], false);
    assert_eq!(v[2]["type"], "final");
}

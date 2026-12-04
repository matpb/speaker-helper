mod common;
use common::*;

#[test]
fn parser_port_accepts_documented_lines() {
    let hello = r#"{"type":"hello","protocol":1,"preset":"streaming","device":"gpu:X","device_id":"0000:01:00.0","load_secs":2.1,"vram_mib":959,"rss_mib":330,"embeddings":false}"#;
    assert!(matches!(parse_line(hello), Ok(Line::Hello { protocol: 1, .. })));
    let step = r#"{"type":"step","received_secs":10.0,"turns":[{"slot":0,"start":3.74,"end":6.85}]}"#;
    assert!(matches!(parse_line(step), Ok(Line::Step(t)) if t == vec![(0, 3740, 6850)]));
    assert!(matches!(parse_line(r#"{"type":"final","received_secs":2222.3,"turns":[]}"#), Ok(Line::Final(_))));
    assert!(matches!(parse_line(r#"{"type":"error","code":"protocol","message":"m"}"#), Ok(Line::Error { .. })));
    assert!(parse_line(r#"{"type":"hello","protocol":1}"#).is_err());
}

#[test]
fn sixty_seconds_in_ten_second_frames() {
    let (Some(model), Some(dir)) = (need("SH_MODEL"), need("SH_AMI_DIR")) else { return };
    let samples = read_wav(&dir.join("ES2004a.wav"), Some(60));
    assert_eq!(samples.len(), 960_000);
    let run = run(&base_args(model.to_str().unwrap()), encode_frames(&samples, FRAME));
    assert_eq!(run.code, Some(0), "stderr: {}", run.stderr);
    assert_eq!(run.lines.len(), 1 + 6 + 1, "hello, six steps, final: {:?}", run.lines);
    let parsed: Vec<Line> = run.lines.iter().map(|l| parse_line(l).unwrap_or_else(|e| panic!("{e}: {l}"))).collect();
    match &parsed[0] {
        Line::Hello { protocol, device, rss_mib, embeddings, load_secs, .. } => {
            assert_eq!(*protocol, 1);
            assert!(device.starts_with("gpu:"), "device {device}");
            assert!(*rss_mib > 0 && *load_secs > 0.0 && !embeddings);
        }
        _ => panic!("first line is not hello"),
    }
    for (i, p) in parsed[1..7].iter().enumerate() {
        assert!(matches!(p, Line::Step(_)), "line {} is not a step", i + 1);
    }
    assert!(matches!(parsed[7], Line::Final(_)));
    for (i, v) in run.json().iter().enumerate().skip(1) {
        assert!(v.get("voiceprints").is_none(), "voiceprints key on line {i}");
        let secs = v["received_secs"].as_f64().unwrap();
        let want = if i == 7 { 60.0 } else { 10.0 * i as f64 };
        assert!((secs - want).abs() < 1e-9, "received_secs {secs} on line {i}");
        for t in v["turns"].as_array().unwrap() {
            assert!(t["end"].as_f64().unwrap() <= secs + 1e-9, "piece beyond received time: {v}");
        }
    }
    println!("PROTOCOL lines={} ok", run.lines.len());
}

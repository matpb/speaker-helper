mod common;
use common::*;

#[test]
fn long_meeting_runs_faster_than_half_real_time() {
    let (Some(model), Some(dir)) = (need("SH_MODEL"), need("SH_AMI_DIR")) else { return };
    let samples = read_wav(&dir.join("ES2004d.wav"), None);
    let audio_secs = samples.len() as f64 / 16_000.0;
    let stdin = encode_frames(&samples, FRAME);
    let r = run(&base_args(model.to_str().unwrap()), stdin);
    assert_eq!(r.code, Some(0), "stderr {}", r.stderr);
    let rtf = r.elapsed.as_secs_f64() / audio_secs;
    println!("RTF ES2004d audio_secs={audio_secs:.1} wall_secs={:.1} rtf={rtf:.4}", r.elapsed.as_secs_f64());
    assert!(rtf < 0.5, "real-time factor {rtf:.3} is not under 0.5");
}

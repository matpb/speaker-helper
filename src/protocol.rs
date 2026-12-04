//! Wire format of protocol 1: binary frames on stdin, JSON lines on stdout.
use crate::turns::Turn;
use std::io::{ErrorKind, Read};

pub const MAX_SAMPLES: u32 = 160_000;
pub const CONTROL: u32 = 0xFFFF_FFFF;
pub const MAX_CONTROL_BYTES: u32 = 4096;

#[derive(Debug)]
pub enum Frame {
    Audio(Vec<f32>),
    Control(serde_json::Value),
    Eof,
}

#[derive(Debug, PartialEq)]
pub enum ProtoError {
    ZeroCount,
    TooLarge(u32),
    Truncated,
    ControlTooLarge(u32),
    ControlBad(String),
}

impl ProtoError {
    pub fn message(&self) -> String {
        match self {
            ProtoError::ZeroCount => "frame sample count 0 is not allowed".to_string(),
            ProtoError::TooLarge(n) => {
                format!("frame sample count {n} is above the maximum of {MAX_SAMPLES}")
            }
            ProtoError::Truncated => "input ended inside a frame".to_string(),
            ProtoError::ControlTooLarge(n) => {
                format!("control frame length {n} is above the maximum of {MAX_CONTROL_BYTES}")
            }
            ProtoError::ControlBad(why) => format!("bad control frame: {why}"),
        }
    }
}

enum Fill {
    Done,
    CleanEof,
    Short,
}

fn fill(r: &mut impl Read, buf: &mut [u8]) -> Fill {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => return if got == 0 { Fill::CleanEof } else { Fill::Short },
            Ok(n) => got += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(_) => return Fill::Short,
        }
    }
    Fill::Done
}

fn read_u32(r: &mut impl Read) -> Result<Option<u32>, ProtoError> {
    let mut b = [0u8; 4];
    match fill(r, &mut b) {
        Fill::Done => Ok(Some(u32::from_le_bytes(b))),
        Fill::CleanEof => Ok(None),
        Fill::Short => Err(ProtoError::Truncated),
    }
}

pub fn read_frame(r: &mut impl Read) -> Result<Frame, ProtoError> {
    let Some(count) = read_u32(r)? else { return Ok(Frame::Eof) };
    if count == 0 {
        return Err(ProtoError::ZeroCount);
    }
    if count == CONTROL {
        return read_control(r);
    }
    if count > MAX_SAMPLES {
        return Err(ProtoError::TooLarge(count));
    }
    let mut bytes = vec![0u8; count as usize * 4];
    match fill(r, &mut bytes) {
        Fill::Done => {}
        _ => return Err(ProtoError::Truncated),
    }
    let samples = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(Frame::Audio(samples))
}

fn read_control(r: &mut impl Read) -> Result<Frame, ProtoError> {
    let Some(len) = read_u32(r)? else { return Err(ProtoError::Truncated) };
    if len > MAX_CONTROL_BYTES {
        return Err(ProtoError::ControlTooLarge(len));
    }
    let mut bytes = vec![0u8; len as usize];
    if len > 0 && !matches!(fill(r, &mut bytes), Fill::Done) {
        return Err(ProtoError::Truncated);
    }
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| ProtoError::ControlBad(e.to_string()))?;
    let obj = value
        .as_object()
        .ok_or_else(|| ProtoError::ControlBad("not a JSON object".to_string()))?;
    if obj.len() != 1 {
        return Err(ProtoError::ControlBad("expected exactly one key, \"embeddings\"".to_string()));
    }
    match obj.get("embeddings") {
        Some(serde_json::Value::Bool(_)) => Ok(Frame::Control(value)),
        Some(_) => Err(ProtoError::ControlBad("\"embeddings\" is not a boolean".to_string())),
        None => Err(ProtoError::ControlBad("unknown key, expected \"embeddings\"".to_string())),
    }
}

/// Seconds rounded to three decimals, always printed with a decimal point.
pub fn secs(x: f64) -> String {
    let r = (x * 1000.0).round() / 1000.0;
    format!("{:?}", if r == 0.0 { 0.0 } else { r })
}

fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

pub struct Hello<'a> {
    pub preset: &'a str,
    pub device: &'a str,
    pub device_id: Option<&'a str>,
    pub load_secs: f64,
    pub vram_mib: u64,
    pub rss_mib: u64,
    pub embeddings: bool,
}

pub fn hello_line(h: &Hello) -> String {
    let id = match h.device_id {
        Some(id) => format!("\"device_id\":{},", json_str(id)),
        None => String::new(),
    };
    format!(
        "{{\"type\":\"hello\",\"protocol\":1,\"preset\":{},\"device\":{},{}\"load_secs\":{},\"vram_mib\":{},\"rss_mib\":{},\"embeddings\":{}}}",
        json_str(h.preset),
        json_str(h.device),
        id,
        secs(h.load_secs),
        h.vram_mib,
        h.rss_mib,
        h.embeddings
    )
}

fn turns_json(turns: &[Turn]) -> String {
    let items: Vec<String> = turns
        .iter()
        .map(|t| format!("{{\"slot\":{},\"start\":{},\"end\":{}}}", t.slot, secs(t.start), secs(t.end)))
        .collect();
    format!("[{}]", items.join(","))
}

/// kind is "step" or "final"; extra is appended verbatim after turns (already valid JSON members).
pub fn turns_line(kind: &str, received_secs: f64, turns: &[Turn], extra: &str) -> String {
    format!(
        "{{\"type\":\"{kind}\",\"received_secs\":{},\"turns\":{}{extra}}}",
        secs(received_secs),
        turns_json(turns)
    )
}

/// One voiceprint: slot, seconds of audio the vector used, 192 floats.
#[derive(Clone)]
pub struct Voiceprint {
    pub slot: usize,
    pub speech_secs: f64,
    pub vector: Vec<f32>,
}

/// The `,"voiceprints":{...}` member (slot as string key), or an empty string for no entries.
pub fn voiceprints_member(items: &[Voiceprint]) -> String {
    if items.is_empty() {
        return String::new();
    }
    let body: Vec<String> = items
        .iter()
        .map(|v| {
            let nums: Vec<String> = v.vector.iter().map(|x| format!("{x:e}")).collect();
            format!("\"{}\":{{\"speech_secs\":{},\"vector\":[{}]}}", v.slot, secs(v.speech_secs), nums.join(","))
        })
        .collect();
    format!(",\"voiceprints\":{{{}}}", body.join(","))
}

/// The answer to a control frame when a voiceprint model is installed.
pub fn control_state_line(received_secs: f64, embeddings: bool) -> String {
    turns_line("step", received_secs, &[], &format!(",\"embeddings\":{embeddings}"))
}

/// Batch and embed result. `turns` is None for the embed command; `extra` is appended verbatim.
pub fn result_line(duration: Option<f64>, speakers: Option<usize>, turns: Option<&[Turn]>, extra: &str) -> String {
    let mut s = String::from("{\"type\":\"result\"");
    if let Some(d) = duration {
        s.push_str(&format!(",\"duration\":{}", secs(d)));
    }
    if let Some(n) = speakers {
        s.push_str(&format!(",\"speakers\":{n}"));
    }
    if let Some(t) = turns {
        s.push_str(&format!(",\"turns\":{}", turns_json(t)));
    }
    s.push_str(extra);
    s.push('}');
    s
}

pub fn control_reply_line(received_secs: f64) -> String {
    turns_line(
        "step",
        received_secs,
        &[],
        ",\"embeddings\":false,\"warning\":\"voiceprint_model_not_installed\"",
    )
}

pub fn error_line(code: &str, message: &str) -> String {
    format!("{{\"type\":\"error\",\"code\":{},\"message\":{}}}", json_str(code), json_str(message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn frame(samples: &[f32]) -> Vec<u8> {
        let mut v = (samples.len() as u32).to_le_bytes().to_vec();
        for s in samples {
            v.extend_from_slice(&s.to_le_bytes());
        }
        v
    }

    #[test]
    fn reads_audio_then_eof() {
        let mut bytes = frame(&[0.5, -0.25]);
        bytes.extend(frame(&[1.0]));
        let mut c = Cursor::new(bytes);
        assert!(matches!(read_frame(&mut c), Ok(Frame::Audio(v)) if v == vec![0.5, -0.25]));
        assert!(matches!(read_frame(&mut c), Ok(Frame::Audio(v)) if v == vec![1.0]));
        assert!(matches!(read_frame(&mut c), Ok(Frame::Eof)));
    }

    #[test]
    fn zero_and_large_counts() {
        assert_eq!(read_frame(&mut Cursor::new(0u32.to_le_bytes().to_vec())).unwrap_err(), ProtoError::ZeroCount);
        let n = MAX_SAMPLES + 1;
        assert_eq!(read_frame(&mut Cursor::new(n.to_le_bytes().to_vec())).unwrap_err(), ProtoError::TooLarge(n));
        let ok = frame(&vec![0.0; MAX_SAMPLES as usize]);
        assert!(matches!(read_frame(&mut Cursor::new(ok)), Ok(Frame::Audio(v)) if v.len() == 160_000));
    }

    #[test]
    fn truncation() {
        assert_eq!(read_frame(&mut Cursor::new(vec![1u8, 0])).unwrap_err(), ProtoError::Truncated);
        let mut b = frame(&[1.0, 2.0]);
        b.truncate(b.len() - 1);
        assert_eq!(read_frame(&mut Cursor::new(b)).unwrap_err(), ProtoError::Truncated);
        assert_eq!(read_frame(&mut Cursor::new(CONTROL.to_le_bytes().to_vec())).unwrap_err(), ProtoError::Truncated);
    }

    fn control(json: &str) -> Vec<u8> {
        let mut v = CONTROL.to_le_bytes().to_vec();
        v.extend((json.len() as u32).to_le_bytes());
        v.extend(json.as_bytes());
        v
    }

    #[test]
    fn control_frames() {
        assert!(matches!(read_frame(&mut Cursor::new(control("{\"embeddings\":true}"))), Ok(Frame::Control(_))));
        assert!(matches!(read_frame(&mut Cursor::new(control("{\"embeddings\":1}"))), Err(ProtoError::ControlBad(_))));
        assert!(matches!(read_frame(&mut Cursor::new(control("{\"embeddings\":true,\"x\":1}"))), Err(ProtoError::ControlBad(_))));
        assert!(matches!(read_frame(&mut Cursor::new(control("{\"other\":true}"))), Err(ProtoError::ControlBad(_))));
        assert!(matches!(read_frame(&mut Cursor::new(control("nope"))), Err(ProtoError::ControlBad(_))));
        assert!(matches!(read_frame(&mut Cursor::new(control("[]"))), Err(ProtoError::ControlBad(_))));
        let mut big = CONTROL.to_le_bytes().to_vec();
        big.extend(4097u32.to_le_bytes());
        assert_eq!(read_frame(&mut Cursor::new(big)).unwrap_err(), ProtoError::ControlTooLarge(4097));
    }

    #[test]
    fn line_shapes() {
        let h = Hello { preset: "streaming", device: "gpu:X Y", device_id: Some("0000:01:00.0"), load_secs: 2.1, vram_mib: 959, rss_mib: 330, embeddings: false };
        assert_eq!(
            hello_line(&h),
            "{\"type\":\"hello\",\"protocol\":1,\"preset\":\"streaming\",\"device\":\"gpu:X Y\",\"device_id\":\"0000:01:00.0\",\"load_secs\":2.1,\"vram_mib\":959,\"rss_mib\":330,\"embeddings\":false}"
        );
        let h2 = Hello { device_id: None, device: "cpu", ..h };
        assert!(!hello_line(&h2).contains("device_id"));
        let t = [Turn { slot: 0, start: 3.74, end: 6.8500001 }];
        assert_eq!(
            turns_line("step", 10.0, &t, ""),
            "{\"type\":\"step\",\"received_secs\":10.0,\"turns\":[{\"slot\":0,\"start\":3.74,\"end\":6.85}]}"
        );
        assert_eq!(turns_line("final", 2222.3, &[], ""), "{\"type\":\"final\",\"received_secs\":2222.3,\"turns\":[]}");
        assert_eq!(
            error_line("protocol", "frame sample count 0 is not allowed"),
            "{\"type\":\"error\",\"code\":\"protocol\",\"message\":\"frame sample count 0 is not allowed\"}"
        );
        let vp = [Voiceprint { slot: 2, speech_secs: 10.0, vector: vec![0.5, -1.5e-3] }];
        assert_eq!(voiceprints_member(&vp), ",\"voiceprints\":{\"2\":{\"speech_secs\":10.0,\"vector\":[5e-1,-1.5e-3]}}");
        assert_eq!(voiceprints_member(&[]), "");
        assert_eq!(control_state_line(1.0, true), "{\"type\":\"step\",\"received_secs\":1.0,\"turns\":[],\"embeddings\":true}");
        assert_eq!(
            result_line(Some(2.5), Some(1), Some(&t), ""),
            "{\"type\":\"result\",\"duration\":2.5,\"speakers\":1,\"turns\":[{\"slot\":0,\"start\":3.74,\"end\":6.85}]}"
        );
        assert!(control_reply_line(1.0).contains("\"warning\":\"voiceprint_model_not_installed\""));
        for l in [control_reply_line(1.0), error_line("a", "q\"uote")] {
            serde_json::from_str::<serde_json::Value>(&l).unwrap();
        }
    }
}

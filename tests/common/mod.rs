#![allow(dead_code)]
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const BIN: &str = env!("CARGO_BIN_EXE_speaker-helper");
pub const FRAME: usize = 160_000;

pub fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from).filter(|p| !p.as_os_str().is_empty())
}

/// Prints the skip notice and returns None when the variable is unset.
pub fn need(name: &str) -> Option<PathBuf> {
    let v = env_path(name);
    if v.is_none() {
        println!("skipped: {name} unset");
    }
    v
}

pub fn read_wav(path: &Path, max_secs: Option<usize>) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).expect("open wav");
    let spec = r.spec();
    assert_eq!(spec.channels, 1, "mono expected");
    assert_eq!(spec.sample_rate, 16_000, "16 kHz expected");
    assert_eq!(spec.bits_per_sample, 16, "PCM16 expected");
    let take = max_secs.map(|s| s * 16_000).unwrap_or(usize::MAX);
    r.samples::<i16>().take(take).map(|s| s.unwrap() as f32 / 32768.0).collect()
}

pub fn encode_frames(samples: &[f32], frame: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 4 + 4 * (samples.len() / frame + 1));
    for chunk in samples.chunks(frame) {
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        for s in chunk {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    out
}

pub struct Run {
    pub lines: Vec<String>,
    pub code: Option<i32>,
    pub stderr: String,
    pub elapsed: Duration,
}

impl Run {
    pub fn json(&self) -> Vec<Value> {
        self.lines.iter().map(|l| serde_json::from_str(l).expect("line is JSON")).collect()
    }
    pub fn last_error_code(&self) -> Option<String> {
        let last = self.json().into_iter().last()?;
        if last["type"] == "error" {
            last["code"].as_str().map(String::from)
        } else {
            None
        }
    }
}

/// Runs the binary to completion with `stdin` bytes, then EOF.
pub fn run(args: &[&str], stdin: Vec<u8>) -> Run {
    let t0 = Instant::now();
    let mut child = Command::new(BIN)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut sin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || {
        let _ = sin.write_all(&stdin);
    });
    let stderr = child.stderr.take().unwrap();
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = std::io::Read::read_to_string(&mut BufReader::new(stderr), &mut s);
        s
    });
    let out = BufReader::new(child.stdout.take().unwrap());
    let lines: Vec<String> = out.lines().map(|l| l.unwrap()).collect();
    let status = child.wait().unwrap();
    let _ = writer.join();
    Run { lines, code: status.code(), stderr: err_thread.join().unwrap(), elapsed: t0.elapsed() }
}

pub fn base_args<'a>(model: &'a str) -> Vec<&'a str> {
    vec!["--protocol", "1", "--diar-model", model, "--preset", "streaming", "--device", "auto", "--lease-secs", "0", "--embeddings", "false"]
}

/// A spawned helper whose stdout lines arrive on a channel with their arrival time.
pub struct Live {
    pub child: Child,
    pub stdin: Option<std::process::ChildStdin>,
    pub rx: mpsc::Receiver<(Instant, String)>,
}

pub fn spawn_live(args: &[&str]) -> Live {
    let mut child = Command::new(BIN)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    let stdin = child.stdin.take();
    let out = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for l in BufReader::new(out).lines() {
            match l {
                Ok(l) => {
                    if tx.send((Instant::now(), l)).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    Live { child, stdin, rx }
}

// ---- Port of MidMeeting's parse_line rules (hello, step, final, error). ----

pub enum Line {
    Hello { protocol: u64, device: String, device_id: Option<String>, load_secs: f64, vram_mib: u64, rss_mib: u64, embeddings: bool },
    Step(Vec<(u8, i64, i64)>),
    Final(Vec<(u8, i64, i64)>),
    Error { code: String, message: String },
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, String> {
    v.get(key).ok_or_else(|| format!("line has no \"{key}\""))
}
fn text(v: &Value, key: &str) -> Result<String, String> {
    field(v, key)?.as_str().map(str::to_owned).ok_or_else(|| format!("\"{key}\" is not text"))
}
fn uint(v: &Value, key: &str) -> Result<u64, String> {
    field(v, key)?.as_u64().ok_or_else(|| format!("\"{key}\" is not an unsigned integer"))
}
fn num(v: &Value, key: &str) -> Result<f64, String> {
    field(v, key)?.as_f64().ok_or_else(|| format!("\"{key}\" is not a number"))
}
fn ms(secs: f64) -> Result<i64, String> {
    if !secs.is_finite() || secs < 0.0 {
        return Err(format!("time {secs} is negative or not finite"));
    }
    Ok((secs * 1000.0).round() as i64)
}
fn turns(v: &Value) -> Result<Vec<(u8, i64, i64)>, String> {
    match v.get("turns") {
        None => Ok(vec![]),
        Some(Value::Array(items)) => items
            .iter()
            .map(|t| {
                let slot = uint(t, "slot")?;
                Ok((u8::try_from(slot).map_err(|_| "slot above 255".to_string())?, ms(num(t, "start")?)?, ms(num(t, "end")?)?))
            })
            .collect(),
        Some(_) => Err("\"turns\" is not a list".into()),
    }
}

pub fn parse_line(line: &str) -> Result<Line, String> {
    let v: Value = serde_json::from_str(line).map_err(|e| format!("not JSON: {e}"))?;
    match text(&v, "type")?.as_str() {
        "hello" => Ok(Line::Hello {
            protocol: uint(&v, "protocol")?,
            device: text(&v, "device")?,
            device_id: match v.get("device_id") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => return Err("\"device_id\" is not text".into()),
            },
            load_secs: num(&v, "load_secs")?,
            vram_mib: uint(&v, "vram_mib")?,
            rss_mib: uint(&v, "rss_mib")?,
            embeddings: field(&v, "embeddings")?.as_bool().ok_or("\"embeddings\" is not a boolean")?,
        }),
        "step" => turns(&v).map(Line::Step),
        "final" => turns(&v).map(Line::Final),
        "error" => Ok(Line::Error { code: text(&v, "code")?, message: text(&v, "message")? }),
        other => Err(format!("unknown line type \"{other}\"")),
    }
}

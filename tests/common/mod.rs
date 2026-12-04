#![allow(dead_code)]
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const BIN: &str = env!("CARGO_BIN_EXE_speaker-helper");
pub const FRAME: usize = 160_000;

/// The helper under test: `SH_BIN` when set (a binary built elsewhere, run on another machine), else this build's.
pub fn bin() -> String {
    std::env::var("SH_BIN").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| BIN.to_string())
}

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
    let mut child = Command::new(bin())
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
    let mut child = Command::new(bin())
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

pub fn f32le(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// The meeting WAV files of a directory, sorted by name.
pub fn wav_list(dir: &Path) -> Vec<PathBuf> {
    let mut wavs: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map_or(false, |e| e == "wav"))
        .collect();
    wavs.sort();
    wavs
}

pub fn stem(p: &Path) -> String {
    p.file_stem().unwrap().to_str().unwrap().to_string()
}

#[derive(Clone, Debug)]
pub struct Piece {
    pub slot: u64,
    pub start: f64,
    pub end: f64,
}

/// Turns of a reference RTTM, per slot, sorted by start.
pub fn rttm_turns(path: &Path) -> std::collections::BTreeMap<u64, Vec<(f64, f64)>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut map: std::collections::BTreeMap<u64, Vec<(f64, f64)>> = Default::default();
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

/// Joins adjacent pieces of each slot into whole turns.
pub fn join_pieces(pieces: &[Piece]) -> std::collections::BTreeMap<u64, Vec<(f64, f64)>> {
    let mut map: std::collections::BTreeMap<u64, Vec<(f64, f64)>> = Default::default();
    for p in pieces {
        let v = map.entry(p.slot).or_default();
        match v.last_mut() {
            Some(last) if (last.1 - p.start).abs() < 1e-9 => last.1 = p.end,
            _ => v.push((p.start, p.end)),
        }
    }
    map
}

/// Largest boundary difference in seconds; panics when a slot's turn count differs.
pub fn turn_diff(id: &str, got: &std::collections::BTreeMap<u64, Vec<(f64, f64)>>, want: &std::collections::BTreeMap<u64, Vec<(f64, f64)>>) -> (f64, usize) {
    let slots: std::collections::BTreeSet<u64> = got.keys().chain(want.keys()).copied().collect();
    let (mut worst, mut total) = (0.0f64, 0usize);
    for slot in slots {
        let g = got.get(&slot).cloned().unwrap_or_default();
        let w = want.get(&slot).cloned().unwrap_or_default();
        assert_eq!(g.len(), w.len(), "{id} slot {slot}: {} turns, reference has {}", g.len(), w.len());
        total += g.len();
        for (a, b) in g.iter().zip(&w) {
            worst = worst.max((a.0 - b.0).abs()).max((a.1 - b.1).abs());
        }
    }
    (worst, total)
}

pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / (na * nb)
}

pub fn vector_of(v: &Value) -> Vec<f64> {
    v["vector"].as_array().expect("vector is a list").iter().map(|x| x.as_f64().expect("float")).collect()
}

/// The pieces of every step and final line, as (line index, received_secs, piece).
pub fn pieces_of(lines: &[Value]) -> Vec<Piece> {
    let mut out = Vec::new();
    for v in lines {
        if let Some(turns) = v["turns"].as_array() {
            for t in turns {
                out.push(Piece { slot: t["slot"].as_u64().unwrap(), start: t["start"].as_f64().unwrap(), end: t["end"].as_f64().unwrap() });
            }
        }
    }
    out
}

/// Libraries mapped into a running process: /proc/<pid>/maps on Linux, `lsof -p` on macOS.
#[cfg(target_os = "linux")]
pub fn maps_of(pid: u32) -> String {
    std::fs::read_to_string(format!("/proc/{pid}/maps")).unwrap_or_default()
}

#[cfg(target_os = "macos")]
pub fn maps_of(pid: u32) -> String {
    let out = Command::new("lsof").args(["-n", "-P", "-p", &pid.to_string()]).output().expect("run lsof");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The meeting WAV files of SH_AMI_DIR, narrowed to the ids of SH_MEETINGS (comma separated) when set;
/// the full set must hold 16 meetings.
pub fn meetings(dir: &Path) -> Vec<PathBuf> {
    let all = wav_list(dir);
    match std::env::var("SH_MEETINGS").ok().filter(|v| !v.trim().is_empty()) {
        None => {
            assert_eq!(all.len(), 16, "expected 16 meetings in SH_AMI_DIR");
            all
        }
        Some(list) => {
            let ids: Vec<&str> = list.split(',').map(str::trim).collect();
            let picked: Vec<PathBuf> = all.into_iter().filter(|p| ids.contains(&stem(p).as_str())).collect();
            assert_eq!(picked.len(), ids.len(), "SH_MEETINGS names {ids:?}, found {} in SH_AMI_DIR", picked.len());
            picked
        }
    }
}

pub fn has_lib(maps: &str, name: &str) -> bool {
    maps.lines().any(|l| l.contains(name))
}

impl Live {
    pub fn send_audio(&mut self, samples: &[f32]) {
        let mut bytes = (samples.len() as u32).to_le_bytes().to_vec();
        bytes.extend(f32le(samples));
        let sin = self.stdin.as_mut().expect("stdin open");
        sin.write_all(&bytes).expect("write frame");
        sin.flush().unwrap();
    }

    pub fn send_control(&mut self, json: &str) {
        let mut bytes = 0xFFFF_FFFFu32.to_le_bytes().to_vec();
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend(json.as_bytes());
        let sin = self.stdin.as_mut().expect("stdin open");
        sin.write_all(&bytes).expect("write control");
        sin.flush().unwrap();
    }

    pub fn line(&mut self) -> Value {
        let (_, l) = self.rx.recv_timeout(Duration::from_secs(120)).expect("a line within 120 s");
        serde_json::from_str(&l).unwrap_or_else(|e| panic!("not JSON ({e}): {l}"))
    }

    /// Closes stdin and returns every remaining line, the last being `final`.
    pub fn close(&mut self) -> Vec<Value> {
        self.stdin = None;
        let mut out = Vec::new();
        while let Ok((_, l)) = self.rx.recv_timeout(Duration::from_secs(120)) {
            out.push(serde_json::from_str(&l).expect("JSON line"));
        }
        let _ = self.child.wait();
        out
    }
}

/// Feeds `samples` in 10 s frames, waiting for each step before sending the next frame, like a host that
/// answers each POST with the line of its frame. Returns every line, hello and final included.
pub fn lockstep(args: &[&str], samples: &[f32]) -> Vec<Value> {
    lockstep_paced(args, samples, 0)
}

/// Like `lockstep`, sleeping `pace_ms` after each step so the embedding thread can keep up.
pub fn lockstep_paced(args: &[&str], samples: &[f32], pace_ms: u64) -> Vec<Value> {
    let mut live = spawn_live(args);
    let hello = live.line();
    assert_eq!(hello["type"], "hello", "{hello}");
    let mut lines = vec![hello];
    for chunk in samples.chunks(FRAME) {
        live.send_audio(chunk);
        lines.push(live.line());
        std::thread::sleep(Duration::from_millis(pace_ms));
    }
    lines.extend(live.close());
    lines
}

/// Reference voiceprints as JSON, exported by scripts/export_reference.py when not there yet.
pub fn ident_reference() -> Option<Value> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let json = env_path("SH_IDENT_JSON").unwrap_or_else(|| root.join("target/ref/ident.json"));
    if !json.is_file() {
        let (npz, py) = (need("SH_IDENT_NPZ")?, need("SH_REF_PYTHON")?);
        let st = Command::new(py).arg(root.join("scripts/export_reference.py")).arg(npz).arg(&json).status().expect("run export_reference.py");
        assert!(st.success(), "export_reference.py failed");
    }
    Some(serde_json::from_slice(&std::fs::read(&json).unwrap()).unwrap())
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

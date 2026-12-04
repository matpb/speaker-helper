//! speaker-helper: streaming speaker diarization over stdin/stdout, protocol 1.
mod ffi;

use speaker_helper::device::{self, Dev, Kind};
use speaker_helper::protocol::{self, Frame, Hello, ProtoError};
use speaker_helper::turns::{Pieces, Turn};
use std::ffi::{CStr, CString};
use std::io::Write;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const NEED_STREAMING_MIB: u64 = 959;
const HEADROOM_MIB: u64 = 512;
const ONSET: f32 = 0.5;
const OFFSET: f32 = 0.5;
const SAMPLE_RATE: i32 = 16_000;
const PRESET_LIB: &str = "v3-streaming";

fn emit(line: &str) {
    let out = std::io::stdout();
    let mut lock = out.lock();
    if writeln!(lock, "{line}").and_then(|_| lock.flush()).is_err() {
        std::process::exit(0);
    }
}

fn fail(code: &str, message: &str, exit: i32) -> ! {
    emit(&protocol::error_line(code, message));
    eprintln!("speaker-helper: {code}: {message}");
    std::process::exit(exit);
}

struct Args {
    protocol: Option<String>,
    diar_model: Option<String>,
    preset: String,
    device: String,
    reserve_mib: u64,
    embeddings: bool,
    embed_model: Option<String>,
    lease_secs: u64,
}

fn parse_args() -> Args {
    let mut a = Args {
        protocol: None,
        diar_model: None,
        preset: "streaming".into(),
        device: "auto".into(),
        reserve_mib: 0,
        embeddings: false,
        embed_model: None,
        lease_secs: 30,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |name: &str| -> String {
            it.next().unwrap_or_else(|| fail("usage", &format!("{name} needs a value"), 2))
        };
        let num = |name: &str, v: String| -> u64 {
            v.parse::<u64>()
                .unwrap_or_else(|_| fail("usage", &format!("{name} expects a whole number, got \"{v}\""), 2))
        };
        match flag.as_str() {
            "--protocol" => a.protocol = Some(value("--protocol")),
            "--diar-model" => a.diar_model = Some(value("--diar-model")),
            "--preset" => a.preset = value("--preset"),
            "--device" => a.device = value("--device"),
            "--reserve-mib" => {
                let v = value("--reserve-mib");
                a.reserve_mib = num("--reserve-mib", v)
            }
            "--lease-secs" => {
                let v = value("--lease-secs");
                a.lease_secs = num("--lease-secs", v)
            }
            "--embeddings" => match value("--embeddings").as_str() {
                "true" => a.embeddings = true,
                "false" => a.embeddings = false,
                v => fail("usage", &format!("--embeddings expects true or false, got \"{v}\""), 2),
            },
            "--embed-model" => a.embed_model = Some(value("--embed-model")),
            other => fail("usage", &format!("unknown flag {other}"), 2),
        }
    }
    a
}

fn set_up_process() {
    unsafe {
        let ppid = libc::getppid();
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0);
        if libc::getppid() != ppid {
            std::process::exit(0);
        }
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let param = libc::sched_param { sched_priority: 0 };
        libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
    }
}

fn cstr(p: *const std::os::raw::c_char) -> Option<String> {
    if p.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }
}

/// ggml's devices in enumeration order, with the handle of each.
fn list_devices() -> Vec<(Dev, ffi::BackendDev)> {
    let mut out = Vec::new();
    let mut gpu_index = 0;
    for i in 0..unsafe { ffi::ggml_backend_dev_count() } {
        let handle = unsafe { ffi::ggml_backend_dev_get(i) };
        let mut props: ffi::DevProps = unsafe { std::mem::zeroed() };
        unsafe { ffi::ggml_backend_dev_get_props(handle, &mut props) };
        let kind = match props.type_ {
            ffi::DEV_TYPE_GPU => Kind::Gpu,
            ffi::DEV_TYPE_IGPU => Kind::IntegratedGpu,
            ffi::DEV_TYPE_CPU => Kind::Cpu,
            _ => Kind::Other,
        };
        let reg = unsafe { ffi::ggml_backend_dev_backend_reg(handle) };
        let backend = if reg.is_null() { String::new() } else { cstr(unsafe { ffi::ggml_backend_reg_name(reg) }).unwrap_or_default() };
        let index_in_backend = if matches!(kind, Kind::Gpu | Kind::IntegratedGpu) {
            gpu_index += 1;
            gpu_index - 1
        } else {
            -1
        };
        out.push((
            Dev {
                index_in_backend,
                backend,
                description: cstr(props.description).unwrap_or_default(),
                device_id: cstr(props.device_id),
                kind,
            },
            handle,
        ));
    }
    out
}

fn free_mib(dev: ffi::BackendDev) -> u64 {
    let (mut free, mut total) = (0usize, 0usize);
    unsafe { ffi::ggml_backend_dev_memory(dev, &mut free, &mut total) };
    (free / (1024 * 1024)) as u64
}

fn rss_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

fn last_error() -> String {
    cstr(unsafe { ffi::nemo_speech_asr_last_error() }).unwrap_or_else(|| "unknown error".into())
}

struct Engine {
    model: *mut ffi::DiarModel,
    stream: *mut ffi::DiarStream,
    n_spk: usize,
    stored: i64,
    buf: Vec<f32>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                ffi::nemo_speech_diar_stream_close(self.stream);
            }
            if !self.model.is_null() {
                ffi::nemo_speech_diar_destroy(self.model);
            }
        }
    }
}

impl Engine {
    fn runtime_fail(&self, what: &str) -> ! {
        let msg = format!("{what}: {}", last_error());
        fail("runtime", &msg, 1)
    }

    fn push(&mut self, samples: &[f32]) {
        let st = unsafe { ffi::nemo_speech_diar_stream_push_f32(self.stream, samples.as_ptr(), samples.len(), SAMPLE_RATE) };
        if st != ffi::STATUS_OK {
            self.runtime_fail("push failed");
        }
    }

    fn finish(&mut self) {
        if unsafe { ffi::nemo_speech_diar_stream_finish(self.stream) } != ffi::STATUS_OK {
            self.runtime_fail("finish failed");
        }
    }

    /// Copies the frames not seen yet; returns (first frame, frame-major probabilities).
    fn collect(&mut self) -> (i64, Vec<f32>) {
        let count = unsafe { ffi::nemo_speech_diar_frame_count(self.stream) };
        let start = unsafe { ffi::nemo_speech_diar_frame_probs_start(self.stream) };
        if start > self.stored {
            fail("runtime", &format!("frames [{}, {start}) were compacted before they were read", self.stored), 1);
        }
        if count < self.stored {
            fail("runtime", &format!("frame count fell from {} to {count}", self.stored), 1);
        }
        if count == self.stored {
            return (self.stored, Vec::new());
        }
        let n = self.n_spk;
        self.buf.resize(((count - start) as usize) * n, 0.0);
        if unsafe { ffi::nemo_speech_diar_frame_probs(self.stream, self.buf.as_mut_ptr(), self.buf.len()) } != ffi::STATUS_OK {
            self.runtime_fail("frame_probs failed");
        }
        let first = self.stored;
        let rows = self.buf[((self.stored - start) as usize) * n..].to_vec();
        self.stored = count;
        (first, rows)
    }
}

fn main() {
    set_up_process();
    let args = parse_args();

    match args.protocol.as_deref() {
        None => fail("usage", "--protocol is required", 2),
        Some("1") => {}
        Some(v) => fail("version_mismatch", &format!("protocol \"{v}\" is not supported, this helper speaks protocol 1"), 2),
    }
    let Some(model_path) = args.diar_model.clone() else { fail("usage", "--diar-model is required", 2) };
    match args.preset.as_str() {
        "streaming" => {}
        "offline" => fail("not_supported", "the offline preset is not supported in this build", 2),
        other => fail("usage", &format!("--preset expects streaming or offline, got \"{other}\""), 2),
    }
    if args.embeddings || args.embed_model.is_some() {
        fail("not_supported", "voiceprints are not supported in this build", 2);
    }

    let devices = list_devices();
    let want = device::parse_want(&args.device);
    let just_devs: Vec<Dev> = devices.iter().map(|(d, _)| d.clone()).collect();
    let chosen = match device::choose(&just_devs, &want) {
        Ok(c) => c,
        Err(msg) => fail("device_not_found", &msg, 2),
    };
    let Some(dev) = chosen else {
        fail("not_supported", "streaming on CPU is too slow for live", 2)
    };
    let handle = devices
        .iter()
        .find(|(d, _)| d.index_in_backend == dev.index_in_backend)
        .map(|(_, h)| *h)
        .expect("chosen device is in the list");
    let label = device::label(&want, Some(dev));

    let free_before = free_mib(handle);
    let need = NEED_STREAMING_MIB + args.reserve_mib + HEADROOM_MIB;
    if free_before < need {
        fail(
            "no_capacity",
            &format!(
                "{} has {free_before} MiB free, needs {need} MiB ({NEED_STREAMING_MIB} for the model, {} reserved, {HEADROOM_MIB} headroom)",
                dev.description.trim(),
                args.reserve_mib
            ),
            3,
        );
    }
    if !std::path::Path::new(&model_path).is_file() {
        fail("model_unavailable", &format!("model file {model_path} does not exist"), 4);
    }

    let t0 = Instant::now();
    let c_path = CString::new(model_path.clone()).unwrap_or_else(|_| fail("usage", "--diar-model contains a NUL byte", 2));
    let c_preset = CString::new(PRESET_LIB).unwrap();
    let cfg = ffi::ModelConfig {
        size: std::mem::size_of::<ffi::ModelConfig>(),
        model_path: c_path.as_ptr(),
        gpu: dev.index_in_backend,
        preset: c_preset.as_ptr(),
        chunk_frames: 0,
        right_context_frames: 0,
        left_context_frames: -1,
        fifo_frames: 0,
        spkcache_frames: 0,
        update_period_frames: 0,
    };
    let mut model: *mut ffi::DiarModel = std::ptr::null_mut();
    if unsafe { ffi::nemo_speech_diar_create(&cfg, &mut model) } != ffi::STATUS_OK || model.is_null() {
        fail("model_unavailable", &format!("cannot load the diarization model: {}", last_error()), 4);
    }
    let n_spk = unsafe { ffi::nemo_speech_diar_num_speakers(model) }.max(0) as usize;
    let spf = unsafe { ffi::nemo_speech_diar_seconds_per_frame(model) };
    let mut engine = Engine { model, stream: std::ptr::null_mut(), n_spk, stored: 0, buf: Vec::new() };
    let mut stream: *mut ffi::DiarStream = std::ptr::null_mut();
    if unsafe { ffi::nemo_speech_diar_stream_open(model, &mut stream) } != ffi::STATUS_OK || stream.is_null() {
        fail("runtime", &format!("cannot open a stream: {}", last_error()), 1);
    }
    engine.stream = stream;
    let load_secs = t0.elapsed().as_secs_f64();
    let vram = free_before.saturating_sub(free_mib(handle));
    emit(&protocol::hello_line(&Hello {
        preset: "streaming",
        device: &label,
        device_id: dev.device_id.as_deref(),
        load_secs,
        vram_mib: vram,
        rss_mib: rss_mib(),
        embeddings: false,
    }));

    let (tx, rx) = mpsc::sync_channel::<Result<Frame, ProtoError>>(4);
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut lock = stdin.lock();
        loop {
            let r = protocol::read_frame(&mut lock);
            let stop = !matches!(r, Ok(Frame::Audio(_)) | Ok(Frame::Control(_)));
            if tx.send(r).is_err() || stop {
                break;
            }
        }
    });

    let mut pieces = Pieces::new(n_spk, ONSET, OFFSET, spf);
    let mut total_samples: u64 = 0;
    let received = |n: u64| n as f64 / SAMPLE_RATE as f64;
    loop {
        let next = if args.lease_secs == 0 {
            rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        } else {
            rx.recv_timeout(Duration::from_secs(args.lease_secs))
        };
        match next {
            Ok(Ok(Frame::Audio(samples))) => {
                engine.push(&samples);
                total_samples += samples.len() as u64;
                let (first, probs) = engine.collect();
                let turns: Vec<Turn> = pieces.push(first, &probs);
                emit(&protocol::turns_line("step", received(total_samples), &turns, ""));
            }
            Ok(Ok(Frame::Control(_))) => emit(&protocol::control_reply_line(received(total_samples))),
            Ok(Err(e)) => {
                drop(engine);
                fail("protocol", &e.message(), 2)
            }
            Ok(Ok(Frame::Eof)) | Err(_) => break,
        }
    }
    engine.finish();
    let (first, probs) = engine.collect();
    let mut turns = pieces.push(first, &probs);
    turns.extend(pieces.finish(engine.stored));
    turns.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal).then(a.slot.cmp(&b.slot)));
    emit(&protocol::turns_line("final", received(total_samples), &turns, ""));
    drop(engine);
    std::process::exit(0);
}

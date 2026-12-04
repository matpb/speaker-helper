//! speaker-helper: speaker diarization and voiceprints over stdin/stdout, protocol 1.
mod ffi;

use speaker_helper::device::{self, Dev, Kind};
use speaker_helper::embed::{self, Embedder};
use speaker_helper::protocol::{self, Frame, Hello, ProtoError, Voiceprint};
use speaker_helper::sherpa::Extractor;
use speaker_helper::single::{Reached, Single, FRAME_SAMPLES, SAMPLE_RATE as SR};
use speaker_helper::turns::{self, Pieces, Turn};
use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::io::{Read, Write};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const NEED_STREAMING_MIB: u64 = 959;
const NEED_BATCH_MIB: u64 = 600;
const HEADROOM_MIB: u64 = 512;
const ONSET: f32 = 0.5;
const OFFSET: f32 = 0.5;
const SAMPLE_RATE: i32 = 16_000;
const BLOCK_SAMPLES: usize = 160_000;
const MAX_SLOTS: usize = 32;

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
    hard_exit(exit)
}

/// Leaves without static destructors: ggml's Metal device asserts at exit while a model is still loaded.
#[cfg(unix)]
fn hard_exit(code: i32) -> ! {
    unsafe { libc::_exit(code) }
}

/// TerminateProcess on self skips DLL detach handlers, which ExitProcess would run. Output is already flushed.
#[cfg(windows)]
fn hard_exit(code: i32) -> ! {
    unsafe {
        win::TerminateProcess(win::GetCurrentProcess(), code as u32);
    }
    std::process::exit(code)
}

/// vulkan-1.dll is delay loaded. Without it (no GPU driver installed) the first Vulkan call lands on a stub that answers
/// VK_ERROR_INCOMPATIBLE_DRIVER, so ggml reports no Vulkan device and the CPU path still runs.
#[cfg(windows)]
mod vulkan_fallback {
    use std::ffi::{c_void, CStr};
    use std::os::raw::c_char;

    #[repr(C)]
    pub struct DelayLoadInfo {
        cb: u32,
        pidd: *const c_void,
        ppfn: *mut *const c_void,
        sz_dll: *const c_char,
        by_name: i32,
        sz_proc_name: *const c_char,
    }

    const DLI_FAIL_LOAD_LIB: u32 = 3;
    const DLI_FAIL_GET_PROC: u32 = 4;
    const VK_ERROR_INCOMPATIBLE_DRIVER: i32 = -9;

    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }

    extern "system" fn incompatible_driver() -> i32 {
        VK_ERROR_INCOMPATIBLE_DRIVER
    }

    /// Stands for vkGetInstanceProcAddr and vkGetDeviceProcAddr: every function it hands out is the stub above.
    extern "system" fn proc_addr(_handle: *mut c_void, _name: *const c_char) -> *const c_void {
        incompatible_driver as usize as *const c_void
    }

    unsafe extern "system" fn hook(event: u32, info: *const DelayLoadInfo) -> isize {
        let is_vulkan = !info.is_null() && CStr::from_ptr((*info).sz_dll).to_bytes().eq_ignore_ascii_case(b"vulkan-1.dll");
        match event {
            // Any valid module lets the helper go on to look the functions up, which then fail into the stub.
            DLI_FAIL_LOAD_LIB if is_vulkan => GetModuleHandleW(std::ptr::null()) as isize,
            DLI_FAIL_GET_PROC if is_vulkan => {
                let name = if (*info).by_name != 0 && !(*info).sz_proc_name.is_null() { CStr::from_ptr((*info).sz_proc_name).to_bytes() } else { b"" };
                if name.ends_with(b"ProcAddr") {
                    proc_addr as usize as isize
                } else {
                    incompatible_driver as usize as isize
                }
            }
            _ => 0,
        }
    }

    type Hook = unsafe extern "system" fn(u32, *const DelayLoadInfo) -> isize;

    #[no_mangle]
    #[used]
    pub static __pfnDliFailureHook2: Hook = hook;
}

#[cfg(windows)]
mod win {
    use std::os::raw::c_void;
    pub const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;

    #[repr(C)]
    pub struct ProcessMemoryCounters {
        pub cb: u32,
        pub page_fault_count: u32,
        pub peak_working_set_size: usize,
        pub working_set_size: usize,
        pub quota_peak_paged_pool_usage: usize,
        pub quota_paged_pool_usage: usize,
        pub quota_peak_non_paged_pool_usage: usize,
        pub quota_non_paged_pool_usage: usize,
        pub pagefile_usage: usize,
        pub peak_pagefile_usage: usize,
    }

    extern "system" {
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn TerminateProcess(process: *mut c_void, code: u32) -> i32;
        pub fn SetPriorityClass(process: *mut c_void, class: u32) -> i32;
        #[link_name = "K32GetProcessMemoryInfo"]
        pub fn GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
    }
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
    input: Option<String>,
    turns: Option<String>,
}

fn parse_args(argv: Vec<String>, embed_cmd: bool) -> Args {
    let mut a = Args {
        protocol: None,
        diar_model: None,
        preset: "streaming".into(),
        device: "auto".into(),
        reserve_mib: 0,
        embeddings: false,
        embed_model: None,
        lease_secs: 30,
        input: None,
        turns: None,
    };
    let mut it = argv.into_iter();
    while let Some(flag) = it.next() {
        let mut value = |name: &str| -> String {
            it.next().unwrap_or_else(|| fail("usage", &format!("{name} needs a value"), 2))
        };
        let num = |name: &str, v: String| -> u64 {
            v.parse::<u64>()
                .unwrap_or_else(|_| fail("usage", &format!("{name} expects a whole number, got \"{v}\""), 2))
        };
        let only_diarize = |name: &str| {
            if embed_cmd {
                fail("usage", &format!("unknown flag {name} for the embed command"), 2)
            }
        };
        match flag.as_str() {
            "--protocol" => a.protocol = Some(value("--protocol")),
            "--embed-model" => a.embed_model = Some(value("--embed-model")),
            "--input" => a.input = Some(value("--input")),
            "--turns" => {
                if !embed_cmd {
                    fail("usage", "unknown flag --turns", 2)
                }
                a.turns = Some(value("--turns"))
            }
            "--diar-model" => {
                only_diarize("--diar-model");
                a.diar_model = Some(value("--diar-model"))
            }
            "--preset" => {
                only_diarize("--preset");
                a.preset = value("--preset")
            }
            "--device" => {
                only_diarize("--device");
                a.device = value("--device")
            }
            "--reserve-mib" => {
                only_diarize("--reserve-mib");
                let v = value("--reserve-mib");
                a.reserve_mib = num("--reserve-mib", v)
            }
            "--lease-secs" => {
                only_diarize("--lease-secs");
                let v = value("--lease-secs");
                a.lease_secs = num("--lease-secs", v)
            }
            "--embeddings" => {
                only_diarize("--embeddings");
                match value("--embeddings").as_str() {
                    "true" => a.embeddings = true,
                    "false" => a.embeddings = false,
                    v => fail("usage", &format!("--embeddings expects true or false, got \"{v}\""), 2),
                }
            }
            other => fail("usage", &format!("unknown flag {other}"), 2),
        }
    }
    a
}

/// Windows: below-normal priority class; stdin EOF ends the helper.
#[cfg(windows)]
fn set_up_process() {
    unsafe {
        win::SetPriorityClass(win::GetCurrentProcess(), win::BELOW_NORMAL_PRIORITY_CLASS);
    }
}

/// Linux: die with the parent (PR_SET_PDEATHSIG), nice 19, SCHED_BATCH. Elsewhere only nice 19; stdin EOF ends the helper.
#[cfg(unix)]
fn set_up_process() {
    unsafe {
        #[cfg(target_os = "linux")]
        {
            let ppid = libc::getppid();
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0);
            if libc::getppid() != ppid {
                std::process::exit(0);
            }
        }
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        #[cfg(target_os = "linux")]
        {
            let param = libc::sched_param { sched_priority: 0 };
            libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
        }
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

#[cfg(target_os = "linux")]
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

/// Working set size of this process.
#[cfg(windows)]
fn rss_mib() -> u64 {
    unsafe {
        let mut c: win::ProcessMemoryCounters = std::mem::zeroed();
        c.cb = std::mem::size_of::<win::ProcessMemoryCounters>() as u32;
        if win::GetProcessMemoryInfo(win::GetCurrentProcess(), &mut c, c.cb) != 0 {
            (c.working_set_size / (1024 * 1024)) as u64
        } else {
            0
        }
    }
}

/// Resident size from the Mach task info.
#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn rss_mib() -> u64 {
    unsafe {
        let mut info: libc::mach_task_basic_info = std::mem::zeroed();
        let mut count = (std::mem::size_of::<libc::mach_task_basic_info>() / std::mem::size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
        let kr = libc::task_info(libc::mach_task_self(), libc::MACH_TASK_BASIC_INFO as libc::task_flavor_t, &mut info as *mut _ as libc::task_info_t, &mut count);
        if kr == 0 {
            info.resident_size / (1024 * 1024)
        } else {
            0
        }
    }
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

fn load_extractor(path: &str) -> Extractor {
    Extractor::load(path).unwrap_or_else(|e| fail("embed_model_unavailable", &e, 4))
}

fn check_embed_model(path: &str) {
    if !std::path::Path::new(path).is_file() {
        fail("embed_model_unavailable", &format!("voiceprint model file {path} does not exist"), 4);
    }
}

/// Voiceprint state of a diarization run: the extractor thread, the switch and the vectors waiting for a line.
struct Voices {
    model: Option<String>,
    embedder: Option<Embedder>,
    on: bool,
    pending: Vec<VecDeque<Voiceprint>>,
    pools: Vec<PoolState>,
}

/// Background pool vector bookkeeping of one slot.
#[derive(Default)]
struct PoolState {
    /// Pool version and received samples of the last queued job.
    queued: Option<(u64, u64)>,
    /// Latest finished pool vector with the version of its audio.
    kept: Option<(u64, Voiceprint)>,
}

/// Received audio between two background pool jobs of one slot.
const POOL_INTERVAL_SAMPLES: u64 = 30 * SAMPLE_RATE as u64;
/// Pool length that justifies the first background job of a slot.
const POOL_FIRST_SECS: f64 = 5.0;
/// Extractors at most, shared by background pool jobs and the recomputation at final.
const FINAL_THREADS: usize = 4;
/// ONNX Runtime threads of each extractor; one thread per extractor does not meet the final deadline.
const ONNX_THREADS: i32 = 4;
/// Queued pool jobs that make the embedder add a worker.
const POOL_BACKLOG: usize = 2;

impl Voices {
    fn new(model: Option<String>, n_slots: usize) -> Self {
        Voices {
            model,
            embedder: None,
            on: false,
            pending: (0..n_slots).map(|_| VecDeque::new()).collect(),
            pools: (0..n_slots).map(|_| PoolState::default()).collect(),
        }
    }

    fn try_load(&mut self) -> Result<(), String> {
        if self.embedder.is_none() {
            let path = self.model.clone().expect("embed model is set");
            self.embedder = Some(Embedder::start(Extractor::load_with_threads(&path, ONNX_THREADS)?));
        }
        Ok(())
    }

    fn ensure_loaded(&mut self) {
        if let Err(e) = self.try_load() {
            fail("embed_model_unavailable", &e, 4)
        }
    }

    fn submit(&mut self, single: &Single, slot: usize, secs: usize) {
        if let Some(e) = self.embedder.as_mut() {
            e.submit(embed::Job { slot, kind: embed::Kind::Checkpoint(secs), audio: single.checkpoint_audio(slot, secs).to_vec() });
        }
    }

    fn on_reached(&mut self, single: &Single, reached: &[Reached]) {
        if self.on {
            for r in reached {
                self.submit(single, r.slot, r.secs);
            }
        }
    }

    /// A load failure leaves embeddings off and is returned for a warning; a later switch tries again.
    fn switch_on(&mut self, single: &Single) -> Result<(), String> {
        self.try_load()?;
        if self.on {
            return Ok(());
        }
        self.on = true;
        self.pools.iter_mut().for_each(|p| *p = PoolState::default());
        if let Some(e) = self.embedder.as_mut() {
            e.new_epoch();
        }
        for slot in 0..single.n_slots() {
            if let Some((secs, _)) = single.largest_checkpoint(slot) {
                self.submit(single, slot, secs);
            }
        }
        Ok(())
    }

    fn switch_off(&mut self) {
        self.on = false;
        if let Some(e) = self.embedder.as_mut() {
            e.new_epoch();
        }
        self.pending.iter_mut().for_each(VecDeque::clear);
        self.pools.iter_mut().for_each(|p| *p = PoolState::default());
    }

    /// Moves finished vectors to the per-slot queues, then takes at most one per slot for the next line.
    fn next_line(&mut self) -> Vec<Voiceprint> {
        if let Some(e) = self.embedder.as_mut() {
            for d in e.drain() {
                if !self.on {
                    continue;
                }
                let Some(vector) = d.vector else { continue };
                let vp = Voiceprint { slot: d.slot, speech_secs: d.speech_secs, vector };
                match d.kind {
                    embed::Kind::Checkpoint(_) => self.pending[d.slot].push_back(vp),
                    embed::Kind::Pool(version) => self.keep_pool(version, vp),
                }
            }
        }
        self.pending.iter_mut().filter_map(VecDeque::pop_front).collect()
    }

    fn keep_pool(&mut self, version: u64, vp: Voiceprint) {
        let st = &mut self.pools[vp.slot];
        if st.kept.as_ref().map_or(true, |(v, _)| *v <= version) {
            st.kept = Some((version, vp));
        }
    }

    /// Queues a background pool job for each slot whose pool changed, at most once per 30 s of received audio.
    fn queue_pools(&mut self, single: &Single, received: u64) {
        if !self.on {
            return;
        }
        let Some(e) = self.embedder.as_mut() else { return };
        for slot in 0..single.n_slots() {
            let version = single.pool_version(slot);
            let st = &mut self.pools[slot];
            let due = match st.queued {
                None => single.pool_secs(slot) >= POOL_FIRST_SECS,
                Some((v, at)) => v != version && received.saturating_sub(at) >= POOL_INTERVAL_SAMPLES,
            };
            if due {
                if let Some(audio) = single.pool(slot) {
                    st.queued = Some((version, received));
                    e.submit(embed::Job { slot, kind: embed::Kind::Pool(version), audio });
                }
            }
        }
        if e.queued_pools() >= POOL_BACKLOG && e.workers() < FINAL_THREADS {
            e.add_worker(self.model.clone().expect("embed model is set"), ONNX_THREADS);
        }
    }

    /// Final pool vectors: kept ones whose version is current, the rest computed on up to 4 extractors.
    /// Queued jobs are dropped; a running pool job of the current version is waited for.
    fn final_pool_vectors(&mut self, single: &Single) -> Vec<Voiceprint> {
        if !self.on {
            return Vec::new();
        }
        let model = self.model.clone().expect("embed model is set");
        let Some(e) = self.embedder.as_mut() else { return Vec::new() };
        let running = e.cancel_queued();
        for d in e.drain_all() {
            if let (Some(vector), embed::Kind::Pool(v)) = (d.vector, d.kind) {
                let vp = Voiceprint { slot: d.slot, speech_secs: d.speech_secs, vector };
                let st = &mut self.pools[d.slot];
                if st.kept.as_ref().map_or(true, |(kv, _)| *kv <= v) {
                    st.kept = Some((v, vp));
                }
            }
        }
        let mut out: Vec<Voiceprint> = Vec::new();
        let mut want: Vec<(usize, u64)> = Vec::new();
        let mut todo = 0usize;
        for slot in 0..single.n_slots() {
            let version = single.pool_version(slot);
            let Some(audio) = single.pool(slot) else { continue };
            match &self.pools[slot].kept {
                Some((v, vp)) if *v == version => out.push(vp.clone()),
                _ if running.contains(&(slot, embed::Kind::Pool(version))) => want.push((slot, version)),
                _ => {
                    e.submit(embed::Job { slot, kind: embed::Kind::Pool(version), audio });
                    want.push((slot, version));
                    todo += 1;
                }
            }
        }
        let reused = out.len();
        let idle = e.workers().saturating_sub(running.len());
        for _ in 0..todo.saturating_sub(idle).min(FINAL_THREADS.saturating_sub(e.workers())) {
            e.add_worker(model.clone(), ONNX_THREADS);
        }
        while !want.is_empty() {
            let Some(d) = e.recv_one() else { break };
            if let embed::Kind::Pool(v) = d.kind {
                if let Some(i) = want.iter().position(|&(s, wv)| s == d.slot && wv == v) {
                    want.swap_remove(i);
                    if let Some(vector) = d.vector {
                        out.push(Voiceprint { slot: d.slot, speech_secs: d.speech_secs, vector });
                    }
                }
            }
        }
        out.sort_by_key(|v| v.slot);
        eprintln!("speaker-helper: final pool vectors reused={reused} recomputed={todo}");
        out
    }

    /// One pool vector per slot, waiting for the embedding thread. Checkpoints still pending are dropped.
    fn pool_vectors(&mut self, single: &Single) -> Vec<Voiceprint> {
        if !self.on {
            return Vec::new();
        }
        let Some(e) = self.embedder.as_mut() else { return Vec::new() };
        e.new_epoch();
        for slot in 0..single.n_slots() {
            if let Some(audio) = single.pool(slot) {
                e.submit(embed::Job { slot, kind: embed::Kind::Pool(0), audio });
            }
        }
        let mut out: Vec<Voiceprint> = e
            .wait_all()
            .into_iter()
            .filter_map(|d| d.vector.map(|vector| Voiceprint { slot: d.slot, speech_secs: d.speech_secs, vector }))
            .collect();
        out.sort_by_key(|v| v.slot);
        out
    }
}

/// Reads raw f32le from `input` in blocks of 160,000 samples; calls `each` for every block.
fn read_blocks(input: &mut dyn Read, mut each: impl FnMut(&[f32])) {
    let mut bytes = vec![0u8; BLOCK_SAMPLES * 4];
    loop {
        let mut got = 0;
        while got < bytes.len() {
            match input.read(&mut bytes[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => fail("protocol", &format!("cannot read the audio: {e}"), 2),
            }
        }
        if got == 0 {
            return;
        }
        if got % 4 != 0 {
            fail("protocol", "the audio is not a whole number of f32 samples", 2);
        }
        let samples: Vec<f32> = bytes[..got].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        each(&samples);
        if got < bytes.len() {
            return;
        }
    }
}

fn open_input(path: &Option<String>) -> Box<dyn Read> {
    match path {
        Some(p) => match std::fs::File::open(p) {
            Ok(f) => Box::new(f),
            Err(e) => fail("usage", &format!("cannot open --input {p}: {e}"), 2),
        },
        None => Box::new(std::io::stdin()),
    }
}

/// Seconds-per-frame check: the single-talker rules count 10 ms frames.
fn check_frame_rate(spf: f64) {
    if (spf - FRAME_SAMPLES as f64 / SR as f64).abs() > 1e-9 {
        fail("runtime", &format!("the model reports {spf} s per frame, the voiceprint rules need 0.01"), 1);
    }
}

fn parse_turns_file(path: &str) -> Vec<(u64, f64, f64)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail("usage", &format!("cannot read --turns {path}: {e}"), 2));
    let value: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| fail("usage", &format!("--turns is not JSON: {e}"), 2));
    let Some(list) = value.as_array() else { fail("usage", "--turns must be a JSON list of {slot,start,end}", 2) };
    list.iter()
        .enumerate()
        .map(|(i, t)| {
            let bad = || fail("usage", &format!("--turns item {i} is not {{slot,start,end}} with a whole slot and times in seconds"), 2);
            let Some(obj) = t.as_object() else { bad() };
            let slot = obj.get("slot").and_then(|v| v.as_u64()).unwrap_or_else(|| bad());
            let start = obj.get("start").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v >= 0.0).unwrap_or_else(|| bad());
            let end = obj.get("end").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v >= start).unwrap_or_else(|| bad());
            (slot, start, end)
        })
        .collect()
}

/// `speaker-helper embed`: voiceprints for turns that are already known.
fn run_embed(args: Args) -> ! {
    let Some(turns_path) = args.turns.clone() else { fail("usage", "--turns is required", 2) };
    let Some(model) = args.embed_model.clone() else { fail("usage", "--embed-model is required", 2) };
    let list = parse_turns_file(&turns_path);
    check_embed_model(&model);
    let t0 = Instant::now();
    let extractor = load_extractor(&model);
    let load_secs = t0.elapsed().as_secs_f64();
    emit(&protocol::hello_line(&Hello {
        preset: "embed",
        device: "cpu",
        device_id: None,
        load_secs,
        vram_mib: 0,
        rss_mib: rss_mib(),
        embeddings: true,
    }));

    let mut slots: Vec<u64> = list.iter().map(|t| t.0).collect();
    slots.sort_unstable();
    slots.dedup();
    if slots.len() > MAX_SLOTS {
        fail("usage", &format!("--turns names {} slots, at most {MAX_SLOTS} are supported", slots.len()), 2);
    }
    let mut x: Vec<f32> = Vec::new();
    read_blocks(&mut open_input(&args.input), |b| x.extend_from_slice(b));
    let n_frames = x.len().div_ceil(FRAME_SAMPLES);
    let mut counts: Vec<Vec<i32>> = vec![vec![0; n_frames + 1]; slots.len()];
    for &(slot, start, end) in &list {
        let k = slots.binary_search(&slot).expect("slot is listed");
        let frame = |t: f64| ((t / 0.01).round_ties_even().max(0.0) as usize).min(n_frames);
        let (i0, i1) = (frame(start), frame(end));
        if i1 > i0 {
            counts[k][i0] += 1;
            counts[k][i1] -= 1;
        }
    }
    let mut masks = vec![0u32; n_frames];
    for (k, diff) in counts.iter().enumerate() {
        let mut run = 0;
        for (f, d) in diff.iter().take(n_frames).enumerate() {
            run += d;
            if run > 0 {
                masks[f] |= 1 << k;
            }
        }
    }
    let mut single = Single::new(slots.len());
    single.feed_audio(&x);
    single.feed_frames(0, &masks);
    single.finish();
    let mut items = Vec::new();
    for (k, slot) in slots.iter().enumerate() {
        if let Some(audio) = single.pool(k) {
            if let Some(vector) = extractor.embed(&audio) {
                items.push(Voiceprint { slot: *slot as usize, speech_secs: audio.len() as f64 / SR as f64, vector });
            }
        }
    }
    emit(&protocol::result_line(None, None, None, &protocol::voiceprints_member(&items)));
    std::process::exit(0);
}

struct Opened {
    engine: Engine,
    n_spk: usize,
    spf: f64,
}

fn open_engine(model_path: &str, gpu: i32, preset: &str) -> Opened {
    if !std::path::Path::new(model_path).is_file() {
        fail("model_unavailable", &format!("model file {model_path} does not exist"), 4);
    }
    let c_path = CString::new(model_path).unwrap_or_else(|_| fail("usage", "--diar-model contains a NUL byte", 2));
    let c_preset = CString::new(preset).unwrap();
    let cfg = ffi::ModelConfig {
        size: std::mem::size_of::<ffi::ModelConfig>(),
        model_path: c_path.as_ptr(),
        gpu,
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
    Opened { engine, n_spk, spf }
}

fn sort_turns(turns: &mut [Turn]) {
    turns.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal).then(a.slot.cmp(&b.slot)));
}

fn main() {
    set_up_process();
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    let embed_cmd = argv.first().map(String::as_str) == Some("embed");
    if embed_cmd {
        argv.remove(0);
    }
    let args = parse_args(argv, embed_cmd);

    match args.protocol.as_deref() {
        None => fail("usage", "--protocol is required", 2),
        Some("1") => {}
        Some(v) => fail("version_mismatch", &format!("protocol \"{v}\" is not supported, this helper speaks protocol 1"), 2),
    }
    if embed_cmd {
        run_embed(args);
    }
    let Some(model_path) = args.diar_model.clone() else { fail("usage", "--diar-model is required", 2) };
    let batch = match args.preset.as_str() {
        "streaming" => false,
        "offline" => true,
        other => fail("usage", &format!("--preset expects streaming or offline, got \"{other}\""), 2),
    };
    if args.embeddings && args.embed_model.is_none() {
        fail("usage", "--embeddings true needs --embed-model", 2);
    }
    if !batch && args.input.is_some() {
        fail("usage", "--input is only for --preset offline", 2);
    }
    if let Some(m) = &args.embed_model {
        check_embed_model(m);
    }

    let devices = list_devices();
    let want = device::parse_want(&args.device);
    let just_devs: Vec<Dev> = devices.iter().map(|(d, _)| d.clone()).collect();
    let chosen = match device::choose(&just_devs, &want) {
        Ok(c) => c,
        Err(msg) => fail("device_not_found", &msg, 2),
    };
    if chosen.is_none() && !batch {
        fail("not_supported", "streaming on CPU is too slow for live", 2)
    }
    let handle = chosen.and_then(|dev| devices.iter().find(|(d, _)| d.index_in_backend == dev.index_in_backend).map(|(_, h)| *h));
    let label = device::label(&want, chosen);

    let need_model = if batch { NEED_BATCH_MIB } else { NEED_STREAMING_MIB };
    let free_before = handle.map(free_mib).unwrap_or(0);
    if let (Some(dev), Some(_)) = (chosen, handle) {
        let need = need_model + args.reserve_mib + HEADROOM_MIB;
        if free_before < need {
            fail(
                "no_capacity",
                &format!(
                    "{} has {free_before} MiB free, needs {need} MiB ({need_model} for the model, {} reserved, {HEADROOM_MIB} headroom)",
                    dev.description.trim(),
                    args.reserve_mib
                ),
                3,
            );
        }
    }

    let t0 = Instant::now();
    let gpu = chosen.map(|d| d.index_in_backend).unwrap_or(-1);
    let Opened { mut engine, n_spk, spf } = open_engine(&model_path, gpu, if batch { "v3-offline" } else { "v3-streaming" });
    if args.embed_model.is_some() {
        check_frame_rate(spf);
        if n_spk > MAX_SLOTS {
            fail("runtime", &format!("the model has {n_spk} speaker slots, at most {MAX_SLOTS} are supported with voiceprints"), 1);
        }
    }
    let mut voices = Voices::new(args.embed_model.clone(), n_spk);
    if args.embeddings {
        voices.ensure_loaded();
        voices.on = true;
    }
    let load_secs = t0.elapsed().as_secs_f64();
    let vram = handle.map(|h| free_before.saturating_sub(free_mib(h))).unwrap_or(0);
    emit(&protocol::hello_line(&Hello {
        preset: if batch { "offline" } else { "streaming" },
        device: &label,
        device_id: chosen.and_then(|d| d.device_id.as_deref()),
        load_secs,
        vram_mib: vram,
        rss_mib: rss_mib(),
        embeddings: args.embeddings,
    }));
    let mut single = args.embed_model.as_ref().map(|_| Single::new(n_spk));
    let mut pieces = Pieces::new(n_spk, ONSET, OFFSET, spf);

    if batch {
        run_batch(&args, engine, &mut pieces, &mut single, &mut voices);
    }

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
                let (turns, masks) = pieces.push_masks(first, &probs);
                if let Some(s) = single.as_mut() {
                    s.feed_audio(&samples);
                    let reached = s.feed_frames(first, &masks);
                    voices.on_reached(s, &reached);
                    voices.queue_pools(s, total_samples);
                }
                let extra = protocol::voiceprints_member(&voices.next_line());
                emit(&protocol::turns_line("step", received(total_samples), &turns, &extra));
            }
            Ok(Ok(Frame::Control(v))) => {
                let want_on = v.get("embeddings").and_then(|b| b.as_bool()).unwrap_or(false);
                match single.as_ref() {
                    None => emit(&protocol::control_reply_line(received(total_samples))),
                    Some(s) => {
                        let mut state = want_on;
                        let mut warning = false;
                        if want_on {
                            if let Err(e) = voices.switch_on(s) {
                                eprintln!("speaker-helper: voiceprint model unavailable: {e}");
                                state = false;
                                warning = true;
                            }
                        } else {
                            voices.switch_off();
                        }
                        let mut line = protocol::control_state_line(received(total_samples), state);
                        if warning {
                            line.pop();
                            line.push_str(",\"warning\":\"voiceprint_model_unavailable\"}");
                        }
                        emit(&line);
                    }
                }
            }
            Ok(Err(e)) => {
                drop(engine);
                fail("protocol", &e.message(), 2)
            }
            Ok(Ok(Frame::Eof)) | Err(_) => break,
        }
    }
    engine.finish();
    let (first, probs) = engine.collect();
    let (mut turns, masks) = pieces.push_masks(first, &probs);
    turns.extend(pieces.finish(engine.stored));
    sort_turns(&mut turns);
    let mut extra = String::new();
    if let Some(s) = single.as_mut() {
        s.feed_frames(first, &masks);
        s.finish();
        extra = protocol::voiceprints_member(&voices.final_pool_vectors(s));
    }
    emit(&protocol::turns_line("final", received(total_samples), &turns, &extra));
    drop(engine);
    std::process::exit(0);
}

/// Offline preset: all audio, then one `result` line. Never returns.
fn run_batch(args: &Args, mut engine: Engine, pieces: &mut Pieces, single: &mut Option<Single>, voices: &mut Voices) -> ! {
    let mut all: Vec<Turn> = Vec::new();
    let mut total: u64 = 0;
    let keep_audio = args.embeddings;
    read_blocks(&mut open_input(&args.input), |samples| {
        engine.push(samples);
        total += samples.len() as u64;
        let (first, probs) = engine.collect();
        let (t, masks) = pieces.push_masks(first, &probs);
        all.extend(t);
        if keep_audio {
            if let Some(s) = single.as_mut() {
                s.feed_audio(samples);
                s.feed_frames(first, &masks);
            }
        }
    });
    if total > 0 {
        engine.finish();
        let (first, probs) = engine.collect();
        let (t, masks) = pieces.push_masks(first, &probs);
        all.extend(t);
        all.extend(pieces.finish(engine.stored));
        if keep_audio {
            if let Some(s) = single.as_mut() {
                s.feed_frames(first, &masks);
                s.finish();
            }
        }
    }
    let joined = turns::join(&all);
    let speakers = joined.iter().map(|t| t.slot).collect::<std::collections::BTreeSet<_>>().len();
    let extra = match single.as_ref() {
        Some(s) if keep_audio => protocol::voiceprints_member(&voices.pool_vectors(s)),
        _ => String::new(),
    };
    emit(&protocol::result_line(Some(total as f64 / SAMPLE_RATE as f64), Some(speakers), Some(&joined), &extra));
    drop(engine);
    std::process::exit(0);
}

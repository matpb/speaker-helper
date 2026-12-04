//! sherpa-onnx's speaker embedding extractor through its C API, loaded with dlopen on first use.
//! Nothing here links ONNX Runtime at build time, so a run without voiceprints never maps it.
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::PathBuf;

const SAMPLE_RATE: c_int = 16_000;

#[repr(C)]
struct ExtractorConfig {
    model: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
}

type CreateFn = unsafe extern "C" fn(*const ExtractorConfig) -> *const c_void;
type DestroyFn = unsafe extern "C" fn(*const c_void);
type DimFn = unsafe extern "C" fn(*const c_void) -> i32;
type StreamFn = unsafe extern "C" fn(*const c_void) -> *const c_void;
type AcceptFn = unsafe extern "C" fn(*const c_void, i32, *const f32, i32);
type FinishedFn = unsafe extern "C" fn(*const c_void);
type ComputeFn = unsafe extern "C" fn(*const c_void, *const c_void) -> *const f32;
type FreeEmbFn = unsafe extern "C" fn(*const f32);

struct Api {
    destroy: DestroyFn,
    dim: DimFn,
    create_stream: StreamFn,
    accept: AcceptFn,
    finished: FinishedFn,
    compute: ComputeFn,
    free_embedding: FreeEmbFn,
    destroy_stream: DestroyFn,
}

/// One loaded extractor. Used from one thread at a time; moving it to another thread is fine.
pub struct Extractor {
    api: Api,
    ptr: *const c_void,
    dim: usize,
}

unsafe impl Send for Extractor {}

#[cfg(target_os = "macos")]
const DYLIB_EXT: &str = "dylib";
#[cfg(not(target_os = "macos"))]
const DYLIB_EXT: &str = "so";

fn dl_error() -> String {
    let e = unsafe { libc::dlerror() };
    if e.is_null() {
        "unknown dlopen error".into()
    } else {
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

fn open(path: &str) -> Result<*mut c_void, String> {
    let c = CString::new(path).map_err(|_| "library path holds a NUL byte".to_string())?;
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() {
        Err(format!("cannot load {path}: {}", dl_error()))
    } else {
        Ok(h)
    }
}

fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        return Err(format!("symbol {name} not found: {}", dl_error()));
    }
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

/// The directory holding the shared libraries: `lib/` next to the executable.
fn lib_dir() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find the executable: {e}"))?;
    Ok(exe.parent().map(|p| p.join("lib")).unwrap_or_else(|| PathBuf::from("lib")))
}

impl Extractor {
    /// Loads ONNX Runtime and sherpa-onnx, then the TitaNet model, on CPU with one thread.
    pub fn load(model_path: &str) -> Result<Extractor, String> {
        Self::load_with_threads(model_path, 1)
    }

    /// Like `load`, with `threads` ONNX Runtime intra-op threads.
    pub fn load_with_threads(model_path: &str, threads: i32) -> Result<Extractor, String> {
        let dir = lib_dir()?;
        open(&dir.join(format!("libonnxruntime.{DYLIB_EXT}")).to_string_lossy())?;
        let lib = open(&dir.join(format!("libsherpa-onnx-c-api.{DYLIB_EXT}")).to_string_lossy())?;
        let create: CreateFn = sym(lib, "SherpaOnnxCreateSpeakerEmbeddingExtractor")?;
        let api = Api {
            destroy: sym(lib, "SherpaOnnxDestroySpeakerEmbeddingExtractor")?,
            dim: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorDim")?,
            create_stream: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorCreateStream")?,
            accept: sym(lib, "SherpaOnnxOnlineStreamAcceptWaveform")?,
            finished: sym(lib, "SherpaOnnxOnlineStreamInputFinished")?,
            compute: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding")?,
            free_embedding: sym(lib, "SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding")?,
            destroy_stream: sym(lib, "SherpaOnnxDestroyOnlineStream")?,
        };
        let model = CString::new(model_path).map_err(|_| "model path holds a NUL byte".to_string())?;
        let provider = CString::new("cpu").unwrap();
        let cfg = ExtractorConfig { model: model.as_ptr(), num_threads: threads.max(1), debug: 0, provider: provider.as_ptr() };
        let ptr = unsafe { create(&cfg) };
        if ptr.is_null() {
            return Err(format!("cannot load the voiceprint model {model_path}"));
        }
        let dim = unsafe { (api.dim)(ptr) }.max(0) as usize;
        Ok(Extractor { api, ptr, dim })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// L2-normalised embedding of 16 kHz mono audio, or None when the model returns a zero vector.
    pub fn embed(&self, audio: &[f32]) -> Option<Vec<f32>> {
        unsafe {
            let stream = (self.api.create_stream)(self.ptr);
            if stream.is_null() {
                return None;
            }
            (self.api.accept)(stream, SAMPLE_RATE, audio.as_ptr(), audio.len() as i32);
            (self.api.finished)(stream);
            let raw = (self.api.compute)(self.ptr, stream);
            let out = if raw.is_null() { None } else { Some(std::slice::from_raw_parts(raw, self.dim).to_vec()) };
            if !raw.is_null() {
                (self.api.free_embedding)(raw);
            }
            (self.api.destroy_stream)(stream);
            let mut v = out?;
            let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            if norm == 0.0 || !norm.is_finite() {
                return None;
            }
            for x in v.iter_mut() {
                *x = (*x as f64 / norm) as f32;
            }
            Some(v)
        }
    }
}

impl Drop for Extractor {
    fn drop(&mut self) {
        unsafe { (self.api.destroy)(self.ptr) }
    }
}
